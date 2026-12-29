"""
Optimizations of complete configurations.

The configurations in `tests/files` are used with a lower resolution, such that each of them only needs a few seconds.
"""
import json
import os

import numpy as np
import pytest

import drtvam
import mitsuba as mi
from drtvam.optimize import optimize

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
