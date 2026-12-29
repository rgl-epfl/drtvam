import drtvam
import mitsuba as mi
import drjit as dr
import numpy as np
import os
import tqdm
from tqdm import trange
import json
import argparse
import warnings
from concurrent.futures import ThreadPoolExecutor

from drtvam.checks import check_aliasing, check_config, check_memory, check_width, default_depth, default_spp_ref
from drtvam.config import complete_config, target_transform
from drtvam.messages import colored, show_warning, warn
from drtvam.geometry import geometries, occlusion_name
from drtvam.utils import save_img, save_npz, save_vol, save_histogram, discretize, pattern_efficiencies, iou_thresholds, bhattacharyya_distance_coefficient
from drtvam.utils import wasserstein_distance_volumes, calculate_absorbed_dose
from drtvam.loss import losses
from drtvam.lbfgs import LBFGS, LinearLBFGS
from drtvam.integrators import fast

from drtvam.physical_models import assemble_physical_forward_model




import copy

def load_scene(config):
    """Create the dictionary of the scene. Everything which is missing in `config` is filled in, see `complete_config`."""
    config = complete_config(config)

    if config['vial']['type'] not in geometries.keys():
        raise ValueError(f"Unknown vial geometry: '{config['vial']['type']}'")
    vial = geometries[config['vial']['type']](config['vial'])

    target_to_world, _, mesh_type = target_transform(config['target'])

    def get_sensor_transform(sensor_dict):
        sensor_scalex = sensor_dict.pop('scalex', 1.)
        sensor_scaley = sensor_dict.pop('scaley', 1.)
        sensor_scalez = sensor_dict.pop('scalez', 1.)
        return mi.ScalarTransform4f().scale(mi.ScalarPoint3f(sensor_scalex, sensor_scaley, sensor_scalez))

    sensor_to_world = get_sensor_transform(config['sensor'])

    # Create Mitsuba scene
    scene_dict = {
        'type': 'scene',
        'projector': config['projector'],
        'sensor': config['sensor'] | {'to_world': sensor_to_world},
        'target': {
            'type': mesh_type,
            'filename': config['target']['filename'],
            'to_world': target_to_world,
            'bsdf': {
                'type': 'null'
            }
        },
    } | vial.to_dict()

    if 'final_sensor' in config.keys():
        final_sensor_to_world = get_sensor_transform(config['final_sensor'])
        scene_dict['final_sensor'] = config['final_sensor'] | {'to_world': final_sensor_to_world}

    return scene_dict



def _with_filenames(config, scene, issues):
    """Use the files of the occlusions instead of the names of the shapes. Mitsuba merges meshes with the same material to one without a name."""
    names = {occlusion_name(occlusion): occlusion['filename'] for occlusion in config['vial'].get('occlusions', [])}
    merged = [filename for name, filename in names.items() if name not in {shape.id() for shape in scene.shapes()}]
    names = {f"'{name}'": f"'{filename}'" for name, filename in names.items()} | \
        {"''": ' and '.join(f"'{filename}'" for filename in merged) or 'merged meshes'}
    for name, filename in names.items():
        issues = [issue.replace(name, filename) for issue in issues]
    return issues


def fast_mode_reasons(config, scene):
    """Returns the reasons why the fast mode is not used, if `fast_mode` is not specified. The list is empty if it is used."""
    # The user wants something which is not possible with the fast mode
    reasons = [f"'{key}' = {config[key]}" for key in ('spp', 'spp_ref', 'spp_grad') if config.get(key, 1) != 1]
    if 'psf_analysis' in config:
        reasons.append("'psf_analysis', because the light of the whole area of a pixel is simulated")

    integrator = mi.load_dict({
        'type': 'volumeintegrator',
        'transmission_only': config.get('transmission_only', True),
        'regular_sampling': config.get('regular_sampling', True)
    })
    for sensor in scene.sensors():
        reasons += [issue for issue in _with_filenames(config, scene, fast.fast_mode_issues(scene, sensor, integrator)) if issue not in reasons]
    if not reasons and check_aliasing(config | {'fast_mode': True}, scene) is not None:
        reasons.append("different sizes of the pixels and the voxels")
    return reasons


def is_deterministic(integrator, scene, sensor):
    """Whether two simulations of the same patterns always have the same result, because no random numbers are used"""
    # The modules are reloaded if the variant changes
    from drtvam.integrators.volume import VolumeIntegrator
    from drtvam.projector import CollimatedProjector
    from drtvam.sensor import DDAVolumetricSensor

    if isinstance(integrator, fast.FastVolumeIntegrator):
        return True
    medium, _ = integrator.parse_scene(scene)
    scatters = not medium.is_homogeneous() or dr.any(medium.get_scattering_coefficients(mi.MediumInteraction3f())[0] != 0, axis=None)
    rough = any(mi.has_flag(shape.bsdf().flags(), flag) for shape in scene.shapes()
                for flag in (mi.BSDFFlags.GlossyTransmission, mi.BSDFFlags.DiffuseTransmission))
    # Weak rays are stopped randomly after `rr_depth`
    return bool(type(integrator) is VolumeIntegrator and integrator.regular_sampling and integrator.transmission_only
                and not integrator.sample_time and integrator.max_depth <= integrator.rr_depth + 1 and not scatters and not rough
                and type(sensor) is DDAVolumetricSensor and type(scene.emitters()[0]) is CollimatedProjector)


class _KnownDose(dr.CustomOp):
    """Same as `mi.render`, but the dose of the current patterns is already known. So only its derivative has to be simulated."""
    def eval(self, volume, _, params, *args):
        self.params, self.args = params, args
        return mi.TensorXf(volume)

    def backward(self):
        scene, integrator, sensor, spp, seed = self.args
        integrator.render_backward(scene, self.params, self.grad_out(), sensor=sensor, seed=seed, spp=spp)

    def name(self):
        return "KnownDose"


def _nonzero(array):
    indices = dr.compress(array > 0)
    # Hack to get the result of compress to only use its actual size
    return indices + dr.opaque(mi.UInt32, 0) if dr.width(indices) > 0 else indices


def psf_pixels(entries, projector):
    """Indices and intensities of the pixels in the option `psf_analysis`"""
    if not isinstance(entries, (list, tuple)) or len(entries) == 0:
        raise ValueError("'psf_analysis' has to be a list with at least one pixel, for example [{'x': 200, 'y': 200, 'index_pattern': 0, 'intensity': 1}].")
    limits = {'x': projector.res.x, 'y': projector.res.y, 'index_pattern': projector.n_patterns}
    for i, entry in enumerate(entries):
        missing = [key for key in (*limits, 'intensity') if key not in entry]
        if missing:
            raise ValueError(f"'psf_analysis[{i}]' is not complete. Please add {' and '.join(repr(key) for key in missing)}.")
        for key, limit in limits.items():
            if entry[key] != int(entry[key]) or not 0 <= entry[key] < limit:
                raise ValueError(f"'psf_analysis[{i}].{key}' = {entry[key]} is not possible. It has to be an integer from 0 to {limit - 1}.")

    index = np.ravel_multi_index([[int(entry[key]) for entry in entries] for key in ('index_pattern', 'y', 'x')],
                                 (projector.n_patterns, projector.res.y, projector.res.x))
    # The same pixel can be in the list more than once
    pixels, inverse = np.unique(index, return_inverse=True)
    return pixels.astype(np.uint32), np.bincount(inverse, [entry['intensity'] for entry in entries]).astype(np.float32)


def optimize(config, patterns_fwd=None):
    """

    Optimize the patterns for the TVAM.
    Args:
        config (dict): Configuration dictionary containing the scene and optimization parameters. Everything which is not specified
            is filled in, if there is a reasonable default. The dictionary is not modified.
        patterns_fwd (np.ndarray, optional): if provided, the actual optimization is skipped
    """
    config = complete_config(config)
    # The options of the loss and the optimizer are removed below
    config_copy = copy.deepcopy(config)

    scene_dict = load_scene(config)
    scene = mi.load_dict(scene_dict)
    params = mi.traverse(scene)

    output = config['output']
    os.makedirs(os.path.join(output, "patterns"), exist_ok=True)

    # Rendering parameters
    fast_mode = config.get('fast_mode')
    if fast_mode not in (True, False, None) or isinstance(fast_mode, int) and not isinstance(fast_mode, bool):
        raise ValueError(f"Invalid value for 'fast_mode': {fast_mode!r}. It must be either true or false.")
    if fast_mode is None:
        reasons = fast_mode_reasons(config, scene)
        fast_mode = not reasons
        if fast_mode:
            print(colored("Using the fast mode.", 'green'))
        else:
            print(colored("The fast mode is not used because of\n  - " + "\n  - ".join(reasons), 'yellow'))
        # The checks have to know the mode
        config['fast_mode'] = config_copy['fast_mode'] = fast_mode
    if fast_mode:
        for key in ('spp', 'spp_ref', 'spp_grad'):
            if config.get(key, 1) != 1:
                print(f"'fast_mode' uses '{key}' = 1 instead of {config[key]}.")
            config[key] = 1
    spp = config.get('spp', 4)
    spp_grad = config.get('spp_grad', spp)
    # A bit more accurate than the optimization, such that the result does not look worse than it is
    spp_ref = config.get('spp_ref', 1 if fast_mode else default_spp_ref(config, spp))
    max_depth = config.get('max_depth', default_depth(config, scene, 6))
    max_depth_ref = config.get('max_depth_ref', default_depth(config, scene, 16))
    rr_depth = config.get('rr_depth', 6) # i.e. disabled by default
    time = config.get('time', 1.) # Print duration in seconds
    progressive = config.get('progressive', False)
    transmission_only = config.get('transmission_only', True)
    regular_sampling = config.get('regular_sampling', fast_mode)
    ray_order = config.get('ray_order', 'auto')
    sensor = None
    final_sensor = None
    for s in scene.sensors():
        if s.id() == 'sensor':
            sensor = s
        elif s.id() == 'final_sensor':
            final_sensor = s
    projector = scene.emitters()[0]

    if final_sensor is None:
        final_sensor = sensor
    if final_sensor.film().surface_aware:
        raise ValueError("The final sensor is used to generate visualizations and metrics of the final simulated print. Therefore, it must not be surface-aware. If you are using the surface-aware discretization for optimization, please specify another sensor called 'final_sensor' in the configuration file.")

    surface_aware = sensor.film().surface_aware
    # Disable the pixels which do not see the target. This is fast in the fast mode, so it is the default there. But it would remove a part of the
    # light of existing patterns
    filter_radon = config.get('filter_radon')
    if filter_radon is None:
        filter_radon = fast_mode and patterns_fwd is None and 'patterns' not in config['projector'] and 'psf_analysis' not in config

    integrator, integrator_final = [mi.load_dict({
        'type': 'fastvolumeintegrator' if fast_mode else 'volumeintegrator',
        'max_depth': depth,
        'rr_depth': rr,
        'print_time': time,
        'transmission_only': transmission_only,
        'regular_sampling': regular_sampling
    } | ({'split_rows': True} if fast_mode else {'ray_order': ray_order})) for depth, rr in [(3 if progressive else max_depth, rr_depth),
                         (max_depth_ref, config.get('rr_depth_ref', 8))]]

    if fast_mode:
        issues = _with_filenames(config, scene, fast.fast_mode_issues(scene, sensor, integrator))
        if final_sensor is not sensor:
            # Most of them would be the same
            issues += [f"{issue} ('final_sensor')" for issue in _with_filenames(config, scene, fast.fast_mode_issues(scene, final_sensor, integrator_final))
                       if issue not in issues]
        if issues:
            raise ValueError("'fast_mode' = true is not compatible with\n  - " + "\n  - ".join(issues) +
                             "\nPlease change these options, or remove 'fast_mode'.")

    for message in check_config(config_copy, scene):
        warn(message)
    aliasing = check_aliasing(config_copy, scene)

    def print_aliasing():
        if aliasing is not None:
            print(colored(f"\n{'!' * 118}\n{aliasing}\n{'!' * 118}\n", 'red'))

    print_aliasing()

    # Compress and write all files in the background
    pool = ThreadPoolExecutor(8)
    saving = []

    def save(function, filename, *args, **kwargs):
        saving.append(pool.submit(function, os.path.join(output, filename), *args, **kwargs))

    def save_volume(name, vol):
        vol = vol.numpy()
        save(np.save, f"{name}.npy", vol)
        save(lambda path: save_vol(vol, path), f"{name}.exr")

    def save_patterns(patterns):
        save(save_npz, "patterns.npz", patterns=patterns)
        for i, pattern in enumerate(patterns):
            save(lambda path, pattern=pattern: save_img(pattern, path), os.path.join("patterns", f"{i:04d}.exr"))

    def wait_for_files():
        print("Saving files...")
        for task in tqdm.tqdm(saving):
            # Wait until the file is written, and raise an error if this failed
            task.result()
        pool.shutdown()
        # Again at the end, because the first message is easily missed
        print_aliasing()
        print(f"All files have been written to {os.path.abspath(output)}")

    # Computing reference
    if surface_aware:
        target = sensor.compute_volume(scene)
        target_np = target.numpy()
        save(np.save, "target.npy", target_np)
        save(lambda path: save_vol(target_np[..., 0, None], path), "target_in.exr")
        save(lambda path: save_vol(target_np[..., 1, None], path), "target_out.exr")
    else:
        target = discretize(scene, sensor=sensor)
        save_volume("target", target)

    if 'psf_analysis' not in config and not dr.any((target[..., 0] if surface_aware else target).array > 0)[0]:
        raise ValueError("The target does not contain the center of a single voxel of the sensor. Either it is smaller than a voxel, or it is outside of the "
                         "sensor. Check 'target.size' and its position, and 'projector.pixel_size' or the 'sensor'. All lengths have to use the same unit.")

    patterns_key = 'projector.active_data'
    pixels_key = 'projector.active_pixels'

    # Which pixels see the target? They are also needed for the efficiency of the patterns
    visible = None
    if filter_radon or 'psf_analysis' not in config:
        print("Searching the pixels which see the target ...", flush=True)
        if fast_mode:
            if filter_radon:
                # The patterns are not needed here, so do not keep them in the memory
                params[patterns_key] = dr.zeros(mi.Float, dr.width(params[pixels_key]))
                params.update()
            active_pixels = integrator.find_pixels(scene, sensor, target)
        else:
            radon_integrator = mi.load_dict({
                'type': 'radon',
                'max_depth': max_depth,
                'rr_depth': rr_depth,
                'print_time': time,
                'transmission_only': transmission_only
            })
            # `mi.render` returns the content of the film, but this is not a volume
            radon = radon_integrator.render(scene, spp=config.get('spp_filter_radon', 4))

            active_pixels = _nonzero(radon.array)
            dr.eval(active_pixels)
            del radon, radon_integrator

        visible = active_pixels.numpy()
        if len(visible) == 0 and patterns_fwd is None:
            raise ValueError("No pixel of the projector sees the target. Check the position of the target, and whether the light can reach it: all lengths, "
                             "and the extinction, have to use the same unit.")
        total = projector.n_patterns * projector.res.x * projector.res.y
        print(f"{len(visible) / 1e6:.3g} of {total / 1e6:.3g} million pixels see the target ({len(visible) / total:.0%})."
              f"{' All others are disabled (filter_radon).' if filter_radon else ''}")
        width = check_width(config_copy, scene, visible)
        if width is not None:
            warn(width)

        if filter_radon:
            # Deactivate all other pixels
            params[pixels_key] = active_pixels
            params[patterns_key] = dr.zeros(mi.Float, dr.width(active_pixels))
            params.update()
        del active_pixels

        dr.flush_malloc_cache()
        dr.sync_thread()


    if 'filter_corner' in config and patterns_fwd is None:
        corner_integrator = mi.load_dict({
            'type': 'corner',
            'regular_sampling': True,
        } | config['filter_corner'])
        corner = corner_integrator.render(scene, spp=1)

        active_pixels = _nonzero(corner.array)
        dr.eval(active_pixels)

        if len(active_pixels) == 0:
            raise ValueError("'filter_corner' disables all pixels of the projector. Use a smaller 'filter_corner.radius'.")

        params[pixels_key] = active_pixels
        params[patterns_key] = dr.zeros(mi.Float, dr.width(active_pixels))
        params.update()

        del corner, corner_integrator
        dr.flush_malloc_cache()
        dr.sync_thread()


    physical_forward_model = assemble_physical_forward_model(config_copy)


    # If not using the surface-aware discretization, we don't need the target shape anymore, so we just move it far away
    if not surface_aware:
        params['target.positions'] += 1e5
        params.update()

    loss_type = config['loss'].pop('type')
    if loss_type not in losses.keys():
        raise ValueError(f"Unknown loss type: '{loss_type}'. Available losses are: {list(losses.keys())}")

    loss_fn = losses[loss_type](config['loss'])

    def render_fn(vars):
        params[patterns_key] = vars[patterns_key]
        params.update()
        vol = mi.render(scene, params, integrator=integrator, sensor=sensor, spp=spp, spp_grad=spp_grad, seed=i)
        return vol

    optim_type = config['optimizer'].pop('type')
    # Not needed for a single simulation
    if patterns_fwd is None and 'psf_analysis' not in config:
        memory = check_memory(dr.width(params[pixels_key]), dr.prod(sensor.resolution()), config_copy['optimizer'], filter_radon)
        if memory is not None:
            warn(memory)

    if optim_type == 'adam':
        opt = mi.ad.Adam(**config['optimizer'])
    elif optim_type == 'sgd':
        opt = mi.ad.SGD(**config['optimizer'])
    elif optim_type == 'lbfgs':
        def line_search_fn(vars):
            fwd_outputs = physical_forward_model(render_fn(vars))
            return loss_fn(fwd_outputs[0], target, vars[patterns_key], *fwd_outputs[1:])

        opt = LBFGS(line_search_fn=line_search_fn, **config['optimizer'])
    elif optim_type == 'linear_lbfgs':
        def loss_fn2(y, patterns, *args):
            return loss_fn(y, target, patterns, *args)

        opt = LinearLBFGS(loss_fn=loss_fn2, render_fn=render_fn, **config['optimizer'])
    else:
        raise ValueError(f"Unknown optimizer type: '{optim_type}'. Available optimizers are: ['adam', 'sgd', 'lbfgs', 'linear_lbfgs']")

    # Pass patterns to optimizer
    opt[patterns_key] = params[patterns_key]
    n_steps = config['n_steps']

    loss_hist = np.zeros(n_steps)
    timing_hist = np.zeros((n_steps, 2))

    if patterns_fwd is not None:
        print("Using provided patterns for forward mode.")
        active_pixels = params[pixels_key]
        params[patterns_key] = patterns_fwd.flatten()[active_pixels]
        params.update()

    elif "psf_analysis" in config:
        print("\nPSF analysis enabled.")
        print("Exporting ray tracing...")
        pixels, intensities = psf_pixels(config['psf_analysis'], projector)
        print("Number of traced pixels:", len(pixels))
        params[pixels_key], params[patterns_key] = mi.UInt32(pixels), mi.Float(intensities)
        params.update()
        print("Rendering final state...")
        vol_final = mi.render(scene, params, spp=spp_ref, integrator=integrator_final, sensor=final_sensor)

        save_volume("final", vol_final)

        np.save(os.path.join(output, "loss.npy"), loss_hist)
        np.save(os.path.join(output, "timing.npy"), timing_hist)

        imgs_final = projector.patterns()
        dr.eval(imgs_final)

        save_patterns(imgs_final.numpy())
        wait_for_files()

        return vol_final
    else:
        print("Optimizing patterns...")
        # The optimizer already simulates the new patterns at the end of each step. This is only useful without random rays, because
        # otherwise the optimizer would fit their noise
        reuse_dose = optim_type == 'linear_lbfgs' and is_deterministic(integrator, scene, sensor)
        execution_time = lambda history: sum(kernel.execution_time for kernel in history if kernel.type == dr.KernelType.JIT)

        pbar = trange(n_steps)
        for i in pbar:
            if progressive and i == 5:
                integrator.max_depth = max_depth
                reuse_dose = reuse_dose and is_deterministic(integrator, scene, sensor)
                # Since max depth changes, it means that the forward model changes as well,
                # which invalidates the gradient and parameter history for LBFGS optimizer, so we reset it.
                if optim_type == 'lbfgs' or optim_type == 'linear_lbfgs':
                    opt.reset()

            params.update(opt)

            with dr.kernel_history() as history:
                if reuse_dose and opt.volume is not None:
                    vol = dr.custom(_KnownDose, opt.volume, dict(params), params, scene, integrator, sensor, spp_grad, i)
                else:
                    vol = mi.render(scene, params, integrator=integrator, sensor=sensor, spp=spp, spp_grad=spp_grad, seed=i)

                # output might be just the vol or something more complicated
                # with inhibitors
                fwd_outputs = physical_forward_model(vol)

                mi.Log(mi.LogLevel.Debug, "[drtvam] Calling loss from optimize loop")
                loss = loss_fn(fwd_outputs[0], target, params[patterns_key], *fwd_outputs[1:])
                dr.eval(loss)
                loss_hist[i] = loss.numpy().item()

            pbar.set_postfix(loss=loss_hist[i])
            # Primal timing
            timing_hist[i, 0] = execution_time(history)

            if loss_hist[i] == 0:
                print("Converged")
                break

            with dr.kernel_history() as history:
                dr.backward(loss)

                if optim_type == 'lbfgs':
                    converged = not opt.step(loss)
                elif optim_type == 'linear_lbfgs':
                    converged = not opt.step(vol, loss, physical_forward_model, projector.max_pattern_value if reuse_dose else None)
                else:
                    opt.step()
                    converged = False

                if not converged:
                    # Clip patterns
                    opt[patterns_key] = dr.clip(dr.detach(opt[patterns_key]), 0, projector.max_pattern_value)

            if converged:
                print("Converged")
                break
            # Adjoint timing
            timing_hist[i, 1] = execution_time(history)
        params.update(opt)
        if isinstance(integrator, fast.FastVolumeIntegrator):
            integrator.clear_cache()


    print("Rendering final state...")
    vol_final = mi.render(scene, params, spp=spp_ref, integrator=integrator_final, sensor=final_sensor)
    fwd_outputs = physical_forward_model(vol_final)
    polymerization = fwd_outputs[0]


    imgs_final = projector.patterns()
    dr.eval(imgs_final)

    # save also the compressed version normalized to [0, 255]
    # Step 1: Normalize the array to [0, 1]
    array = imgs_final.numpy()
    # Existing patterns can also be black
    max_intensity_pattern = np.max(array) or 1.
    normalized_array = array / max_intensity_pattern
    pattern_efficiency, total_efficiency = pattern_efficiencies(array, visible)
    # Step 2: Scale to [0, 255]
    scaled_array = normalized_array * 255
    # Step 3: Convert to np.uint8
    final_array = scaled_array.astype(np.uint8)
    # The compression is slow for large patterns, so start with it
    save(save_npz, "patterns_normalized_uint8.npz", patterns=final_array)
    save_patterns(array)


    # fix this in future for nicer export
    # each forward model should have their own export features
    if "physical_model" in config:
        for outs in zip(fwd_outputs, ["polymerization", "inhibitor"]):
            save_volume(f"final_{outs[1]}", outs[0])
            # test a range from 0 to 1.3
            print("Finding threshold for best IoU ...")
            thresholds = np.linspace(0, 1.3, 100)
            ious = iou_thresholds(polymerization, target, thresholds)
            iou = max(ious)
            best_threshold = np.argmax(np.array(ious))
            best_threshold_normalized = thresholds[best_threshold] / max_intensity_pattern

            absorbed_dose = calculate_absorbed_dose(config_copy, total_efficiency, target, polymerization, imgs_final)

            save_histogram(outs[0], target, os.path.join(output, "histogram_{}.png".format(outs[1])),
                           pattern_efficiency, total_efficiency, iou, thresholds, best_threshold, best_threshold_normalized, absorbed_dose)


    save_volume("final", vol_final)

    np.save(os.path.join(output, "loss.npy"), loss_hist)
    np.save(os.path.join(output, "timing.npy"), timing_hist)


    # save a high resolution in case of surface aware since the resolution
    # might be low of target.exr/npy
    if surface_aware:
        target = discretize(scene, sensor=final_sensor)
        save_volume("target_binary", target)

    print(f"Pattern efficiency ρ: {pattern_efficiency:.2%} (only the pixels which see the target)")
    print(f"Total efficiency η:   {total_efficiency:.2%} (all pixels of the DMD)")


    # test a range from 0 to 1.3
    print("Finding threshold for best IoU ...")
    thresholds = np.linspace(0, 1.3, 100)
    ious = iou_thresholds(polymerization, target, thresholds)
    iou = max(ious)
    best_threshold = np.argmax(np.array(ious))

    print("Best IoU: {:.4f}".format(iou))
    print("Best threshold: {:4f}".format(thresholds[best_threshold]))

    # depending on the loss function the maximum pixel might be different
    # With a DMD in practice, this means the real printing time is different
    # with the best_threshold_normalized we know the absolute scaling
    # meaning, if the best_threshold_normalized is a factor of 2 larger to
    # another optimization with different parameters, this means we need a
    # factor of 2 less energy dose in practice.
    best_threshold_normalized = thresholds[best_threshold] / max_intensity_pattern


    absorbed_dose = calculate_absorbed_dose(config_copy, total_efficiency, target, vol_final, imgs_final)

    # convert all to float
    export_data = {
        "pattern_efficiency": float(pattern_efficiency),
        "total_efficiency": float(total_efficiency),
        # The old name of the total efficiency. All of them are fractions, not percent
        "efficiency": float(total_efficiency),
        "iou": float(iou),
        "best_threshold": float(thresholds[best_threshold]),
        "best_threshold_normalized": float(best_threshold_normalized),
        "max_intensity_pattern": float(max_intensity_pattern),
        "relative_time": float(1 / best_threshold_normalized),
        "numerical_absorbed_dose_per_cubicmeter": float(absorbed_dose)
    }

    # this can be slow because scipy is calculating it on the CPU
    if 'export_wasserstein_distance' in config and config['export_wasserstein_distance']:
        wd = wasserstein_distance_volumes(target, vol_final)
        export_data["wasserstein_distance"] = float(wd)


    with open(os.path.join(output, "output_metrics.json"), 'w') as f:
        json.dump(export_data, f, indent=4)


    save_histogram(vol_final, target, os.path.join(output, "histogram.png"),
                   pattern_efficiency, total_efficiency, iou, thresholds, best_threshold, best_threshold_normalized, absorbed_dose)

    wait_for_files()

    return vol_final




class OverrideAction(argparse.Action):
    def __init__(self, option_strings, dest, nargs=None, **kwargs):
        super().__init__(option_strings, dest, **kwargs)
        self.overrides = {}

    def __call__(self, parser, namespace, values, option_string=None):
        try:
            key, value = values.split('=')
        except ValueError:
            raise ValueError("Invalid parameter override. Use the format '-D key=value'")

        # Try to convert the value to a boolean or a number if possible
        try:
            value = {'true': True, 'false': False}[value.lower()] if value.lower() in ('true', 'false') else int(value)
        except ValueError:
            try:
                value = float(value)
            except ValueError:
                pass # Keep the value as a string

        self.overrides[key] = value
        setattr(namespace, self.dest, self.overrides)

def main():
    parser = argparse.ArgumentParser("Optimize patterns for TVAM.")
    parser.add_argument("config", type=str, help="Path to the configuration file")
    parser.add_argument("-D", dest="overrides", metavar="key=value", action=OverrideAction, help="Override/Add a parameter in the configuration dictionary. Nested keys are separated by dots.")
    parser.add_argument("--backend", type=str, default="cuda", choices=["cuda", "llvm", "metal"], help="Select the backend for the optimization.")
    parser.add_argument("--forward_mode", action="store_true", help="Just project the patterns without optimization.\
                        Patterns need to be specified by --patterns (a .npz file).")
    parser.add_argument("--patterns", type=str, help="Path to the patterns file (a .npz file). This is only used in forward mode.")

    args = parser.parse_args()
    warnings.showwarning = show_warning

    mi.set_variant(f"{args.backend}_ad_mono")

    # Load the configuration file
    with open(args.config, 'r') as f:
        config = json.load(f)

    # Apply overrides
    if args.overrides is not None:
        for key, value in args.overrides.items():
            key = key.split('.')
            tmp = config
            for k in key[:-1]:
                tmp = tmp.setdefault(k, {})
            tmp[key[-1]] = value

    # Add the directory of the configuration file to the file resolver for relative paths
    mi.file_resolver().append(os.path.dirname(os.path.abspath(args.config)))

    if 'output' not in config:
        config['output'] = os.path.dirname(os.path.abspath(args.config))

    # Save the configuration file in the output directory, including the defaults
    config = complete_config(config)
    os.makedirs(os.path.join(config['output'], "patterns"), exist_ok=True)
    with open(os.path.join(config['output'], "opt_config.json"), 'w') as f:
        json.dump(config, f, indent=4)

    if args.forward_mode:
        # Forward mode: just project the patterns
        if args.patterns is None:
            raise ValueError("In forward mode, you must specify the patterns file.")
        patterns = np.load(args.patterns)['patterns']
        optimize(config, patterns_fwd=patterns)
    else:
        # Run the optimization
        optimize(config)


if __name__ == "__main__":
    main()

