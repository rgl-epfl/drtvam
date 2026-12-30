import numpy as np
import drjit as dr
import mitsuba as mi

from drtvam.config import diffusion_distance


def check_config(config, scene):
    """
    Look for common mistakes in a configuration, which are allowed but can lead to bad results.

    `config` is the content of the configuration file, and `scene` the corresponding scene. The target has to be at its original
    position. Returns a list of messages.
    """
    shapes = {shape.id(): shape for shape in scene.shapes()}
    sensor = _sensor(scene)
    projector = scene.emitters()[0]
    vertices = _vertices(shapes['target']) if 'target' in shapes else None

    known = _is_known(projector)
    messages = _check_voxels(config, sensor, projector) if known else []
    if known and vertices is not None and len(vertices) > 0:
        messages += _check_target(config['vial'], shapes, sensor, projector, vertices)
    if vertices is not None and len(vertices) > 0:
        messages += _check_absorption(config, vertices)
        messages += _check_diffusion(config, shapes, sensor, vertices)
    messages += _check_sampling(config)
    messages += _check_depth(config, scene)

    if config['vial'].get('occlusions'):
        messages.append("The vial contains occlusions. Check that the target does not intersect them, and that it is not in their "
                        "shadow for too many angles.")
    if config['vial']['type'] == 'index_matched':
        messages.append("The vial is 'index_matched', but a real vial is never perfectly index matched. For a higher accuracy, use "
                        "'cylindrical' with the refractive index of the bath as 'ior_surrounding'.")
    return messages


def _sensor(scene):
    return next(s for s in scene.sensors() if s.id() != 'final_sensor')


def _is_known(projector):
    # They do not have to exist for custom projectors
    return hasattr(projector, 'pixel_size') and hasattr(projector, 'crop')


def _to_numpy(vector):
    return np.array(vector, dtype=np.float64).ravel()


def _vertices(shape):
    if not shape.is_mesh():
        return None
    params = mi.traverse(shape)
    return params['positions'].numpy().reshape(-1, 3).astype(np.float64)


def _pixel_size(projector):
    size = _to_numpy(projector.pixel_size)
    return np.array([size[0], size[-1]])


def _voxel_text(sensor):
    return " x ".join(f"{size:.4g}" for size in _to_numpy(sensor.voxel_size))


def _pixels_fit(sensor, projector):
    """Is a voxel 1, 2, 3, ... times as large as a pixel?"""
    voxel, pixel = _to_numpy(sensor.voxel_size), _pixel_size(projector)
    ratio = voxel[2] / pixel[1]
    # Rounding errors should not matter for the whole height
    return round(ratio) >= 1 and abs(ratio / round(ratio) - 1) * sensor.resolution().z < 0.1 and pixel[0] <= 1.001 * voxel[:2].min()


def _rows_between_slices(sensor, projector):
    """Are the centers of some rows of pixels exactly between two slices?"""
    height = _pixel_size(projector)[1]
    # The rows start at the top
    row = _to_numpy(projector.crop_offset)[1] + np.arange(projector.crop.y) + 0.5 - projector.res.y / 2
    z = (-row * height - _to_numpy(sensor.bbox.min)[2]) / _to_numpy(sensor.voxel_size)[2]
    inside = (z > 0.5) & (z < sensor.resolution().z - 0.5)
    return bool(np.any(np.abs(z - np.round(z))[inside] < 1e-3))


def check_aliasing(config, scene):
    """Returns a message if there is exactly one ray per pixel, and the pixels do not fit to the voxels. Otherwise returns `None`."""
    sensor, projector = _sensor(scene), scene.emitters()[0]
    if not _is_known(projector) or not _is_regular(config):
        return None
    if _pixels_fit(sensor, projector):
        # The fast mode distributes the light of these rows to both slices
        if config.get('fast_mode', False) or not _rows_between_slices(sensor, projector):
            return None
        return f"""ALIASING: the rows of pixels are exactly between two slices of the sensor!
  Rows of the projector: {projector.res.y}
  Slices of the sensor:  {sensor.resolution().z}
'regular_sampling' uses exactly one ray per pixel. Rounding errors decide which slice gets its light, so some slices can
get no light at all. The final dose and the IoU do NOT show this problem correctly, because they use the same rays.
Please use an even number of rows and slices (or an odd number for both), or use 'fast_mode'."""
    mode = 'fast_mode' if config.get('fast_mode', False) else 'regular_sampling'
    return f"""ALIASING: the pixels and the voxels do not have the same size!
  Pixels of the projector: {_pixel_size(projector)[0]:.4g}
  Voxels of the sensor:    {_voxel_text(sensor)}
'{mode}' uses exactly one ray per pixel. Some voxels can get too much or too little light, and the patterns can have
stripes. The final dose and the IoU do NOT show this problem, because they are calculated with the same rays.
Please use the same size for both, or voxels which are 2, 3, ... times larger."""


_SMALLER_ARRAYS = ("The size of each array is rounded up to a power of two, so slightly less than 67, 134 or 268 million pixels or voxels need only "
                   "half of the memory of slightly more.")


def check_memory(n_pixels, n_voxels, optimizer=None, filter_radon=False, limit=8.):
    """
    Returns a message if the optimization needs a lot of memory (in GB), otherwise `None`.

    `n_pixels` is the number of active pixels of all patterns. This is only a rough estimate.
    """
    optimizer = optimizer or {}
    # The history of L-BFGS consists of two copies of the patterns for each step
    history = 2 * optimizer.get('m', 5) if 'lbfgs' in optimizer.get('type', 'linear_lbfgs') else 2
    # Dr.Jit rounds the size of each array up to a power of two
    size = lambda n: 2**np.ceil(np.log2(4 * max(int(n), 1))) / 1e9
    memory = size(n_pixels) * (history + 6) + size(n_voxels) * 6
    if memory <= limit:
        return None
    return (f"The optimization needs roughly {memory:.0f} GB of memory, for {n_pixels / 1e6:.0f} million active pixels and "
            f"{n_voxels / 1e6:.0f} million voxels. If this is too much, use {'' if filter_radon else repr('filter_radon') + ' = true, '}fewer patterns, a "
            f"smaller 'm' of the optimizer, or larger pixels and voxels. {_SMALLER_ARRAYS}")


def check_width(config, scene, visible):
    """
    Returns a message if a part of the target is outside of the image of the projector for some patterns, otherwise `None`.

    `visible` are the indices of all pixels which see the target. The target has to be at its original position.
    """
    projector = scene.emitters()[0]
    if not _is_known(projector) or len(visible) == 0:
        return None
    width, height = projector.res.x, projector.res.y
    first, last = projector.crop_offset.x, projector.crop_offset.x + projector.crop.x - 1
    column = visible % width
    # If a pixel at the edge sees the target, there is usually another part of it outside of the image
    patterns = np.unique(visible[(column == first) | (column == last)] // (width * height))
    if len(patterns) == 0:
        return None

    pixel = _pixel_size(projector)[0]
    left, right = (first - width / 2) * pixel, (last + 1 - width / 2) * pixel
    vertices = next((_vertices(shape) for shape in scene.shapes() if shape.id() == 'target'), None)
    message = (f"The projector is not wide enough. The target is cut off at the left or right edge in {len(patterns) / projector.n_patterns:.0%} of the "
               f"patterns, so its outer parts only get light from the other angles. For simple targets this can be sufficient, so check the final dose. The projector covers x from {left:.4g} to {right:.4g}")
    if vertices is not None and len(vertices) > 0:
        message += (f", and the target reaches up to {np.hypot(vertices[:, 0], vertices[:, 1]).max():.4g} from the axis of rotation. Because of "
                    "refraction, it can appear larger")
    if projector.crop.x < width:
        advice = (f"Remove 'cropx' and 'crop_offset_x' to use all {width} pixels. The crop is usually not needed, because 'filter_radon' disables all "
                  "pixels which do not see the target")
        if abs(left + right) > pixel:
            advice += f". The crop is also not centered at the axis of rotation"
    else:
        advice = "Increase 'resx'"
    return f"{message}. {advice}."


def _check_voxels(config, sensor, projector):
    messages = []
    voxel, text = _to_numpy(sensor.voxel_size), _voxel_text(sensor)
    if voxel.max() > 1.001 * voxel.min():
        messages.append(f"The voxels of the sensor are not cubes ({text}). Check that this is intended.")
    # There is a separate warning for a single ray per pixel
    if not _pixels_fit(sensor, projector) and not _is_regular(config):
        messages.append(f"The pixels of the projector ({_pixel_size(projector)[0]:.4g}) do not fit to the voxels of the sensor ({text}). "
                        "It is recommended that they have the same size, or that a voxel is 2, 3, ... times larger.")
    return messages


def _check_target(vial, shapes, sensor, projector, vertices):
    messages = []
    lower, upper = vertices.min(axis=0), vertices.max(axis=0)
    # Do not complain about rounding errors
    tol = 1e-3 * (upper - lower).max()

    outside = [axis for axis, a, b, c, d in zip("xyz", lower, upper, _to_numpy(sensor.bbox.min), _to_numpy(sensor.bbox.max))
               if a < c - tol or b > d + tol]
    if outside:
        messages.append(f"The target is larger than the sensor in {' and '.join(outside)}, so a part of it is ignored.")

    # Distance of the target to the axis of rotation
    radius = np.hypot(vertices[:, 0], vertices[:, 1]).max()
    kind = vial['type']
    n = vial.get('medium', {}).get('ior', 1.) / vial.get('ior_surrounding', 1.)
    r_int = {'index_matched': 'r', 'cylindrical': 'r_int', 'double_cylindrical': 'r_int_outer'}.get(kind)
    r_ext = {'cylindrical': 'r_ext', 'double_cylindrical': 'r_ext_outer'}.get(kind)

    interior = next((shape for shape in shapes.values() if shape.interior_medium() is not None), None)
    if r_int is not None:
        inside = radius <= vial[r_int] + tol
    else:
        # At least, the bounding boxes can be compared
        box = interior.bbox()
        inside = np.all(lower[:2] >= _to_numpy(box.min)[:2] - tol) and np.all(upper[:2] <= _to_numpy(box.max)[:2] + tol)
    if interior is not None:
        box = interior.bbox()
        inside &= lower[2] >= _to_numpy(box.min)[2] - tol and upper[2] <= _to_numpy(box.max)[2] + tol
    if kind == 'double_cylindrical':
        # The target can also be around the inner cylinder, but this is only a rough check
        inside &= np.hypot(vertices[:, 0], vertices[:, 1]).min() >= vial['r_ext_inner'] - tol
    if not inside:
        messages.append("The target is not completely within the resin of the vial.")

    if r_ext is not None and n > 1:
        # Refraction bends the outermost ray, such that this is its smallest distance to the axis
        limit = vial[r_ext] / n
        if limit < vial[r_int] and radius > limit + tol:
            messages.append(f"The target has a radius of {radius:.4g}. Due to refraction, the light does not reach the outer part of "
                            f"the resin from all angles. The limit is r_ext / n = {limit:.4g} for this vial, and the dose is lower "
                            "outside of it. An index matching bath ('ior_surrounding') increases it.")

    # Is the target visible? The width is checked later, see `check_width`
    height = _pixel_size(projector)[1]
    # The rows start at the top
    first = _to_numpy(projector.crop_offset)[1] - projector.res.y / 2
    top, bottom = -first * height, -(first + projector.crop.y) * height
    if upper[2] > top + height or lower[2] < bottom - height:
        messages.append(f"The projector is not high enough to illuminate the whole target. It covers z from {bottom:.4g} to {top:.4g}, and the "
                        f"target is from {lower[2]:.4g} to {upper[2]:.4g}. Increase 'resy'"
                        f"{', or change the crop' if projector.crop.y < projector.res.y else ''}.")
    return messages


def _check_absorption(config, vertices):
    medium = config['vial'].get('medium', {})
    radius = np.hypot(vertices[:, 0], vertices[:, 1]).max()
    transmitted = np.exp(-radius * medium.get('extinction', 0.) * (1 - medium.get('albedo', 0.)))
    # The quality is still good with 15%, but bad with 8%
    if transmitted > 0.1:
        return []
    return [f"The resin absorbs too much light. Only {100 * transmitted:.2g}% of it gets from the outer part of the target to its center. "
            "Check 'vial.medium.extinction' and its unit. If they are correct, use a smaller target or less photoinitiator."]


def _check_diffusion(config, shapes, sensor, vertices):
    distance = diffusion_distance(config)
    if distance == 0:
        return []
    interior = next((shape for shape in shapes.values() if shape.interior_medium() is not None), None)
    messages = []
    voxel = _to_numpy(sensor.voxel_size)
    # Is there enough resin around the target? It is also fine if the sensor ends at the wall of the vial
    required = [vertices.min(axis=0) - distance, vertices.max(axis=0) + distance]
    if interior is not None:
        box = interior.bbox()
        required = [np.maximum(required[0], _to_numpy(box.min)), np.minimum(required[1], _to_numpy(box.max))]
    small = (_to_numpy(sensor.bbox.min) > required[0] + voxel) | (_to_numpy(sensor.bbox.max) < required[1] - voxel)
    if small.any():
        axes = ' and '.join(axis for axis, value in zip('xyz', small) if value)
        messages.append(f"The sensor is too small in {axes} for the diffusion of the inhibitor. It diffuses up to {distance:.2g} during the print, "
                        "but the resin outside of the sensor is not simulated: nothing diffuses through its edges, as if they were made of "
                        f"glass. Leave a distance of {distance:.2g} between the target and the edges, or remove the 'sensor' to choose it "
                        "automatically.")
    return messages


def _is_regular(config):
    return config.get('regular_sampling', config.get('fast_mode', False))


def scattering_events(config, scene):
    """Average number of scattering events of a ray which crosses the whole resin."""
    medium = config['vial'].get('medium', {})
    interior = next((shape for shape in scene.shapes() if shape.interior_medium() is not None), None)
    if interior is None:
        return 0.
    size = _to_numpy(interior.bbox().extents())[:2].max()
    return float(size * medium.get('extinction', 0.) * medium.get('albedo', 0.))


def default_depth(config, scene, default):
    """
    The value of `max_depth` if it is not specified. With scattering, each scattering event counts, and some rays need many more
    than the average. A limit does not make it faster, because the Russian roulette stops the weak rays anyway. The value is only
    finite such that there cannot be an endless loop.
    """
    return default if scattering_events(config, scene) == 0 else 10000


def _check_depth(config, scene):
    events = scattering_events(config, scene)
    # With this value, a few percent of the dose are missing. The path is longer if the light changes its direction often
    phase = config['vial'].get('medium', {}).get('phase', {})
    g = phase.get('g', 0.) if phase.get('type') in ('hg', 'isotropic', 'rayleigh') else 1.
    required = 5 + int(np.ceil(1.5 * events * (1 + events * (1 - g) / 10)))
    # With 'progressive', only the first iterations use a lower value
    small = [f"'{key}' = {config[key]}" for key in ('max_depth', 'max_depth_ref') if 0 <= config.get(key, required) < required]
    if events == 0 or not small:
        return []
    return [f"{' and '.join(small)} {'is' if len(small) == 1 else 'are'} too small for this resin. Light which crosses the vial is scattered "
            f"{events:.0f} times on average, and it disappears after 'max_depth' events. So the dose is too low, mostly at the side far from the "
            f"projector. Use at least {required}, or remove the option to choose it automatically."]


def default_spp_ref(config, spp):
    # There are only a few pixels in the PSF analysis, so many rays are still fast
    return max(10_000, 2 * spp) if 'psf_analysis' in config else 2 * spp


def _check_sampling(config):
    messages = []
    regular = _is_regular(config)
    if regular and not config.get('fast_mode', False):
        ignored = [f"'{key}' = {config[key]}" for key in ('spp', 'spp_ref', 'spp_grad') if config.get(key, 1) > 1]
        if ignored:
            messages.append(f"'regular_sampling' always uses one ray per pixel, so {' and '.join(ignored)} "
                            f"{'is' if len(ignored) == 1 else 'are'} ignored. Disable 'regular_sampling' to use more rays.")

    spp = 1 if regular else config.get('spp', 4)
    if 'psf_analysis' in config and not regular:
        # This is the only simulation
        spp = config.get('spp_ref', default_spp_ref(config, spp))
    advice = "Consider 'regular_sampling' = false and an 'spp' of at least 10" if regular else "Consider at least 10"
    if not config.get('transmission_only', True) and spp < 10:
        messages.append(f"'transmission_only' = false with a low 'spp' = {spp}. {advice} to sample both the reflected and the "
                        "transmitted light.")
    projector = config['projector']
    if projector['type'] in ('lens', 'telecentric') and projector.get('aperture_radius', 0) > 0 and spp < 10:
        messages.append(f"The projector is of the type '{projector['type']}' with a low 'spp' = {spp}. {advice} to sample the "
                        "aperture.")
    return messages
