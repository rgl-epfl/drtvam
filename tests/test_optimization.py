"""
Optimizations of complete configurations.

The configurations in `tests/files` are used with a lower resolution, such that each of them only needs a few seconds.
"""
import json
import os

import numpy as np
import pytest

import drtvam
import drjit as dr
import mitsuba as mi
from drtvam import optimize as optimize_module
from drtvam.lbfgs import LBFGS, LinearLBFGS
from drtvam.optimize import is_deterministic, load_scene, optimize

# None = default optimizer (LinearLBFGS)
OPTIMIZERS = [None, {'type': 'lbfgs', 'wolfe': False}, {'type': 'lbfgs', 'wolfe': True}]
FILES = 'tests/files/'


def load(name, output, voxels=40, n_patterns=72, **options):
    """Load a configuration, and use larger pixels and voxels"""
    with open(f'{FILES}{name}.json') as f:
        config = json.load(f)
    projector, film = config['projector'], config['sensor']['film']
    factor = film['resx'] / voxels
    projector.update({'n_patterns': n_patterns, 'resx': round(projector['resx'] / factor), 'resy': round(projector['resy'] / factor),
                      'pixel_size': projector['pixel_size'] * factor})
    film.update({key: max(1, round(film[key] / factor)) for key in ('resx', 'resy', 'resz')})
    return config | {'output': str(output)} | options


def box_with_hole(config, occlusion=False):
    """
    The voxels which are completely inside and completely outside of the target. The occlusion is not a part of the target.

    This does not use the mesh, so it also checks the orientation.
    """
    sensor = config['sensor']
    x, y, z = ((np.arange(sensor['film'][f'res{axis}']) + .5) / sensor['film'][f'res{axis}'] * sensor[f'scale{axis}'] - sensor[f'scale{axis}'] / 2
               for axis in 'xyz')
    z, y, x = np.meshgrid(z, y, x, indexing='ij')
    results = []
    for sign in (1, -1):
        m, mz = sign * sensor['scalex'] / sensor['film']['resx'] / 2, sign * sensor['scalez'] / sensor['film']['resz'] / 2
        target = (np.abs(x) < 2 - m) & (np.abs(y) < 2 - m) & (np.abs(z) < .5 - mz) & (np.hypot(x + 1, y) > 1 + 1.4 * m)
        if occlusion:
            target &= ~((np.abs(x) < 1 + m) & (np.abs(y) < .5 + m) & (np.abs(z) < .25 + mz))
        results.append(target)
    return results[0], ~results[1]


def correct_voxels(volume, config, **options):
    """Fraction of correct voxels in the target and in the resin around it"""
    threshold = (config['loss']['tl'] + config['loss']['tu']) / 2
    inside, outside = box_with_hole(config, **options)
    printed = volume.numpy()[..., 0] > threshold
    return np.mean(printed[inside]), np.mean(~printed[outside])


@pytest.mark.parametrize("variant, optimizer", [("cuda_ad_mono", optimizer) for optimizer in OPTIMIZERS] + [("llvm_ad_mono", None)])
@pytest.mark.parametrize("name, limit", [('scattering', .98), ('cylindrical', .96), ('square', .94), ('square_different_thresholds', .98),
                                         ('index_matched', .9), ('custom_cuvette', .9)])
def test_box_with_hole(name, limit, variant, optimizer, tmp_path):
    mi.set_variant(variant)
    config = load(f'box_hole_{name}', tmp_path, n_steps=20)
    if optimizer is not None:
        config['optimizer'] = dict(optimizer)
    assert min(correct_voxels(optimize(config), config)) > limit


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
@pytest.mark.parametrize("filter_radon", [False, True])
def test_occlusion(filter_radon, optimizer, tmp_path):
    mi.set_variant('cuda_ad_mono')
    config = load('box_hole_occlusion', tmp_path, filter_radon=filter_radon, n_steps=20)
    if optimizer is not None:
        config['optimizer'] = dict(optimizer)
    # Some voxels next to the occlusion are in its shadow for too many angles
    inside, outside = correct_voxels(optimize(config), config, occlusion=True)
    assert inside > .7 and outside > .995


@pytest.mark.parametrize("name", ['square', 'scattering'])
def test_surface_aware(name, tmp_path):
    """The final sensor also has other voxels here"""
    mi.set_variant('cuda_ad_mono')
    config = load(f'box_hole_{name}', tmp_path, n_steps=20, filter_radon=True)
    final = load(f'box_hole_{name}', tmp_path, voxels=50)
    config['final_sensor'] = final['sensor']
    config['sensor']['film'] |= {'surface_aware': True, 'resx': 24, 'resy': 24, 'resz': 8}
    assert min(correct_voxels(optimize(config), final)) > .9

    with pytest.raises(ValueError, match="must not be surface-aware"):
        optimize(config | {'final_sensor': config['sensor']})


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_double_cylindrical(optimizer, tmp_path):
    mi.set_variant('cuda_ad_mono')
    config = load('double_cylindrical', tmp_path, voxels=50, n_steps=20)
    if optimizer is not None:
        config['optimizer'] = dict(optimizer)
    volume = optimize(config)
    assert np.mean((volume.numpy() > 0.6) == np.load(f'{FILES}target_hollow_gear.npy')) > .99


@pytest.mark.parametrize("max_pattern_value", [0.25, 0.5])
@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_max_pattern_value(max_pattern_value, optimizer, tmp_path):
    mi.set_variant('cuda_ad_mono')
    config = load('box_hole_square', tmp_path, voxels=20, n_steps=8)
    config['projector']['max_pattern_value'] = max_pattern_value
    if optimizer is not None:
        config['optimizer'] = dict(optimizer)
    optimize(config)
    patterns = np.load(tmp_path / 'patterns.npz')['patterns']
    # The limit is reached, because these values are too low for this target
    assert patterns.min() >= 0 and patterns.max() == pytest.approx(max_pattern_value)


# These setups can reach negative or zero curvature, but the L-BFGS optimizers expect it to be positive.
# In this case, the optimization stops early, such that the patterns do not become NaN.
@pytest.mark.parametrize("name, options", [
    ('early_stopping', {}),
    ('box_hole_square', {'optimizer': {'type': 'lbfgs', 'wolfe': True, 'init_alpha': 1.0}, 'n_steps': 300}),
])
def test_early_stopping(name, options, tmp_path, capsys):
    mi.set_variant('cuda_ad_mono')
    config = load(name, tmp_path, voxels=50 if name == 'early_stopping' else 20, n_patterns=100, **options)
    volume = optimize(config).numpy()
    # It stops before the last step
    assert 'Converged' in capsys.readouterr().out and np.load(tmp_path / 'loss.npy')[-1] == 0
    assert not np.isnan(np.load(tmp_path / 'patterns.npz')['patterns']).any()
    threshold = (config['loss']['tl'] + config['loss']['tu']) / 2
    assert np.mean((np.load(tmp_path / 'target.npy') > .5) == (volume > threshold)) > .97


@pytest.mark.parametrize("optimizer", [{'type': 'adam', 'lr': .05}, {'type': 'sgd', 'lr': 5e-3, 'momentum': .5}])
def test_first_order_optimizers(optimizer, tmp_path):
    mi.set_variant('cuda_ad_mono')
    config = load('box_hole_cylindrical', tmp_path, voxels=20, n_steps=40, optimizer=optimizer)
    optimize(config)
    loss = np.load(tmp_path / 'loss.npy')
    assert loss[-1] < .15 * loss[0]


GENERAL = {'fast_mode': False, 'regular_sampling': True, 'filter_radon': True}
FAST = {'fast_mode': True}


@pytest.mark.parametrize("variant, options", [(variant, options) for variant in ('cuda_ad_mono', 'llvm_ad_mono') for options in (FAST, GENERAL)] + [
    ('cuda_ad_mono', options) for options in (
        FAST | {'max_pattern_value': 0.25},
        FAST | {'loss': {'type': 'threshold', 'tl': 0.8, 'tu': 0.95, 'weight_sparsity': 1e-3}},
        GENERAL | {'progressive': True},
        FAST | {'physical_model': {'type': 'inhibitor'}, 'loss': {'type': 'threshold_inhibitor', 'tl': 0.8, 'tu': 0.95}},
    )])
def test_reused_dose(variant, options, tmp_path, monkeypatch, capsys):
    """Without random rays, the optimizer already knows the dose of the new patterns. It has to be the same as in another simulation."""
    mi.set_variant(variant)
    config = load('box_hole_square', tmp_path, voxels=20, n_steps=12) | options
    config.pop('spp', None), config.pop('spp_ref', None)
    if 'max_pattern_value' in options:
        config['projector']['max_pattern_value'] = config.pop('max_pattern_value')

    count, original = {'known': 0, 'simulated': 0}, optimize_module._KnownDose.eval
    def compare(self, volume, *args):
        params, scene, integrator, sensor = args[1:5]
        count['known'] += 1
        expected = integrator.render(scene, sensor, spp=1).numpy()
        assert np.allclose(np.array(volume), expected, atol=1e-5 * expected.max(), rtol=1e-4)
        assert dr.all(params['projector.active_data'] >= 0)
        return original(self, volume, *args)
    monkeypatch.setattr(optimize_module._KnownDose, 'eval', compare)
    optimize(config)
    loss = np.load(tmp_path / 'loss.npy')
    assert count['known'] >= 10

    # Another simulation in each step has nearly the same result
    monkeypatch.setattr(optimize_module, 'is_deterministic', lambda *args: False)
    count['known'] = 0
    optimize(config | {'output': str(tmp_path / 'old')})
    assert count['known'] == 0
    expected = np.load(tmp_path / 'old' / 'loss.npy')
    assert loss[0] == pytest.approx(expected[0], rel=1e-4) and loss.min() < 1.2 * expected.min() + 1e-3 * expected[0]


@pytest.mark.parametrize("variant", ['cuda_ad_mono', 'llvm_ad_mono'])
@pytest.mark.parametrize("optimizer", ['linear_lbfgs', 'linear_lbfgs_clipped', 'lbfgs'])
def test_no_light(variant, optimizer):
    """If no light reaches the sensor, the gradient is a constant. This crashed the whole program."""
    mi.set_variant(variant)
    key = 'projector.active_data'
    render = lambda values: 0 * dr.gather(mi.Float, values[key], dr.arange(mi.UInt32, 4) + 3)
    loss_fn = lambda volume, *args: dr.sum(dr.square(volume - 1))
    if optimizer == 'lbfgs':
        opt = LBFGS(line_search_fn=lambda values: loss_fn(render(values)))
    else:
        opt = LinearLBFGS(render_fn=render, loss_fn=loss_fn)
    opt[key] = dr.arange(mi.Float, 1000)
    for _ in range(3):
        volume = render(opt)
        loss = loss_fn(volume)
        dr.backward(loss, dr.ADFlag.Default | dr.ADFlag.AllowNoGrad)
        args = (volume, loss, lambda x: (x,), dr.inf if 'clipped' in optimizer else None) if optimizer != 'lbfgs' else (loss,)
        if not opt.step(*args):
            break
    assert np.array_equal(np.array(opt[key]), np.arange(1000))


@pytest.mark.parametrize("options, expected", [
    ({}, True),
    ({'integrator': {'regular_sampling': False}}, False),
    ({'integrator': {'transmission_only': False}}, False),
    ({'integrator': {'rr_depth': 3}}, False),
    ({'projector': {'type': 'lens', 'aperture_radius': 1., 'focus_distance': 20.}}, False),
    ({'medium': {'albedo': 0.5, 'phase': {'type': 'isotropic'}}}, False),
])
def test_is_deterministic(options, expected):
    mi.set_variant('llvm_ad_mono')
    config = load('box_hole_square', '')
    config['projector'] |= options.get('projector', {})
    config['vial']['medium'] |= options.get('medium', {})
    scene = mi.load_dict(load_scene(config))
    integrator = mi.load_dict({'type': 'volumeintegrator', 'regular_sampling': True, 'max_depth': 8, 'rr_depth': 8} | options.get('integrator', {}))
    sensor = scene.sensors()[0]
    assert is_deterministic(integrator, scene, sensor) == expected
    doses = [np.array(mi.render(scene, integrator=integrator, spp=1, seed=seed)) for seed in range(2)]
    if expected:
        assert np.array_equal(*doses)


@pytest.mark.parametrize("general", [False, True])
@pytest.mark.parametrize("factor", [0.1, 10., 1e3])
def test_units(factor, general, tmp_path):
    """The result does not depend on the unit of the lengths"""
    mi.set_variant('cuda_ad_mono')
    def run(factor):
        return optimize({
            'target': {'filename': FILES + 'box_hole.ply', 'size': 4. * factor},
            'vial': {'r_int': 7. * factor, 'r_ext': 8. * factor, 'medium': {'ior': 1.48, 'extinction': 0.1 / factor}},
            'projector': {'pixel_size': 0.15 * factor, 'n_patterns': 40, 'resx': 60, 'resy': 10},
            'n_steps': 8, 'output': str(tmp_path)
        } | (GENERAL if general else {})).numpy()
    dose = run(factor)
    target = np.load(tmp_path / 'target.npy') > 0.5
    assert np.mean((dose > 0.875) == target) > 0.99
    # Rounding errors can change the steps of the optimizer
    assert np.linalg.norm(dose - run(1.)) < 0.05 * np.linalg.norm(dose)


@pytest.mark.parametrize("changes, minimum", [
    # Each size is much smaller or much larger than usual. Is the print still correct?
    ({'vial': {'r_int': 70., 'r_ext': 80.}}, 0.99),
    ({'vial': {'r_int': 3., 'r_ext': 30., 'ior': 1.48}}, 0.99),
    ({'vial': {'r_int': 7.99}}, 0.99),
    ({'vial': {'medium': {'extinction': 1e-4}}}, 0.99),
    ({'vial': {'medium': {'extinction': 0.6}}}, 0.99),
    ({'vial': {'ior_surrounding': 1.48}}, 0.99),
    ({'projector': {'distance': 8.}}, 0.99),
    ({'projector': {'distance': 800.}}, 0.99),
    ({'projector': {'n_patterns': 800}, 'n_steps': 5}, 0.99),
    ({'projector': {'n_patterns': 5}}, 0.8),
    ({'projector': {'resx': 600}}, 0.99),
    ({'sensor': {'scalex': 12., 'scaley': 12., 'scalez': 3.}}, 0.99),
    ({'sensor': {'scalex': 45., 'scaley': 45., 'scalez': 1.2, 'film': {'resx': 60, 'resy': 60, 'resz': 8}}}, 0.99),
    ({'sensor': {'film': {'resx': 2, 'resy': 2, 'resz': 2}}}, 0.),
])
def test_extreme_sizes(changes, minimum, tmp_path):
    mi.set_variant('cuda_ad_mono')
    config = {
        'target': {'filename': FILES + 'box_hole.ply', 'size': 4.},
        'vial': {'r_int': 7., 'r_ext': 8., 'medium': {'ior': 1.48, 'extinction': 0.1}},
        'projector': {'pixel_size': 0.15, 'n_patterns': 60, 'resx': 60, 'resy': 10},
        'n_steps': 15, 'output': str(tmp_path)
    }
    for key, value in changes.items():
        for name, option in (value.items() if isinstance(value, dict) else ()):
            config.setdefault(key, {})[name] = config.get(key, {}).get(name, {}) | option if name == 'medium' else option
    dose = optimize(config | {key: value for key, value in changes.items() if not isinstance(value, dict)}).numpy()
    target, patterns = np.load(tmp_path / 'target.npy') > 0.5, np.load(tmp_path / 'patterns.npz')['patterns']
    assert np.isfinite(dose).all() and np.isfinite(patterns).all() and patterns.min() >= 0
    assert np.mean((dose > 0.875) == target) > minimum
