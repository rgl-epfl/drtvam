import copy
import json
import os
import re

import numpy as np
import pytest

import drtvam
import mitsuba as mi
import drjit as dr
from drtvam.checks import check_config, check_memory
from drtvam.config import PROJECTOR_DEFAULTS, complete_config
from drtvam.loss import ThresholdedLoss
from drtvam.optimize import fast_mode_reasons, load_scene, optimize

# A plate with a hole and a size of 1.6 x 1.6 x 0.4
MINIMAL = {
    'target': {'filename': 'tests/files/box_hole.ply', 'size': 1.6},
    'vial': {'r_int': 7, 'r_ext': 8, 'medium': {'ior': 1.5, 'extinction': 0.1}},
    'projector': {'pixel_size': 0.05}
}
MEDIUM = {'ior': 1.5, 'extinction': 0.1}
SMALL = {'n_patterns': 30, 'resx': 80, 'resy': 16}


def merge(config, changes):
    """Replace only the given entries of nested dictionaries. `None` removes an entry."""
    config = dict(config)
    for key, value in changes.items():
        if value is None:
            config.pop(key, None)
        elif isinstance(value, dict) and key in config:
            config[key] = merge(config[key], value)
        else:
            config[key] = value
    return config


@pytest.fixture(autouse=True)
def variant():
    mi.set_variant('llvm_ad_mono')


def shape(sensor):
    return tuple(sensor['film'][f'res{axis}'] for axis in 'xyz')


def size(sensor):
    return tuple(sensor[f'scale{axis}'] for axis in 'xyz')


def test_minimal():
    original = copy.deepcopy(MINIMAL)
    config = complete_config(MINIMAL)
    assert MINIMAL == original
    assert config['vial'] == MINIMAL['vial'] | {'type': 'cylindrical', 'ior': 1.5, 'height': 40., 'medium': MEDIUM | {'albedo': 0.}}
    assert config['projector'] == PROJECTOR_DEFAULTS | {'pixel_size': 0.05, 'distance': 20.}
    assert config['sensor'] == {'type': 'dda', 'scalex': 1.8, 'scaley': 1.8, 'scalez': 0.5,
                                'film': {'type': 'vfilm', 'resx': 36, 'resy': 36, 'resz': 10}}
    assert (config['loss'], config['optimizer'], config['n_steps']) == ({'type': 'threshold'}, {'type': 'linear_lbfgs'}, 25)
    assert complete_config(MINIMAL | {'physical_model': {'type': 'inhibitor'}})['loss'] == {'type': 'threshold_inhibitor'}
    # Everything is specified now, and it can be saved
    assert complete_config(json.loads(json.dumps(config))) == config


def test_defaults_agree():
    """The classes have the same defaults, if they are used without a configuration file"""
    projector = mi.load_dict({'type': 'collimated', 'pixel_size': 1, 'motion': 'circular', 'distance': 20})
    assert projector.size() == (PROJECTOR_DEFAULTS['n_patterns'], PROJECTOR_DEFAULTS['resy'], PROJECTOR_DEFAULTS['resx'])
    loss = ThresholdedLoss({})
    assert (loss.tl, loss.tu) == (0.8, 0.95)


@pytest.mark.parametrize("target, expected", [
    # Even numbers of voxels which are as large as a pixel
    ({}, (36, 36, 10)),
    ({'size': 1}, (22, 22, 6)),
    # The sensor is centered at the axis of rotation, so it has to be larger if the target is not
    ({'box_center_x': 0.5}, (58, 36, 10)),
    ({'box_center_y': -0.5}, (36, 58, 10)),
    ({'box_center_z': 0.5}, (36, 36, 32)),
])
def test_sensor(target, expected):
    config = complete_config(merge(MINIMAL, {'target': target}))
    assert shape(config['sensor']) == expected
    assert size(config['sensor']) == pytest.approx(0.05 * np.array(expected))

    scene = mi.load_dict(load_scene(config))
    sensor, box = scene.sensors()[0], next(s for s in scene.shapes() if s.id() == 'target').bbox()
    assert dr.allclose(sensor.voxel_size, 0.05)
    assert np.all(1.1 * np.abs(np.array([box.min, box.max])) <= np.array(sensor.bbox.max).ravel() + 1e-3)


def test_sensor_unscaled_target():
    config = merge(MINIMAL, {'target': {'size': None, 'scale_and_center': False}, 'projector': {'pixel_size': 1.}})
    box = mi.load_dict({'type': 'ply', 'filename': MINIMAL['target']['filename']}).bbox()
    half = np.maximum(np.abs(np.array(box.min)), np.abs(np.array(box.max)))
    assert size(complete_config(config)['sensor']) == pytest.approx(2 * np.maximum(1, np.ceil(1.1 * half - 1e-3)))


@pytest.mark.parametrize("sensor, expected_shape, expected_size", [
    # Only the size or the resolution
    ({'scalex': 2, 'scaley': 2.5, 'scalez': 1}, (40, 50, 20), (2, 2.5, 1)),
    ({'film': {'resx': 40, 'resy': 50, 'resz': 20}}, (40, 50, 20), (2, 2.5, 1)),
    # Only for some of the axes
    ({'scalez': 1}, (36, 36, 20), (1.8, 1.8, 1)),
    ({'scalex': 2, 'film': {'resx': 20}}, (20, 36, 10), (2, 1.8, 0.5)),
    # Everything is specified
    ({'scalex': 2, 'scaley': 2, 'scalez': 1, 'film': {'resx': 7, 'resy': 7, 'resz': 3}}, (7, 7, 3), (2, 2, 1)),
])
def test_partial_sensor(sensor, expected_shape, expected_size):
    for name in ('sensor', 'final_sensor'):
        result = complete_config(MINIMAL | {name: sensor})[name]
        assert shape(result) == expected_shape
        assert size(result) == pytest.approx(expected_size)
        assert result['type'] == 'dda' and result['film']['type'] == 'vfilm'


DIFFUSION = {'physical_model': {'type': 'inhibitor_diffusion', 'diffusion_coefficient': 1e-3, 'number_time_steps': 5}, 'print_time': 20}


def test_sensor_diffusion(capsys):
    """The surrounding resin supplies new inhibitor, so it has to be a part of the sensor"""
    # 3 * sqrt(2 * 1e-3 * 20) = 0.6
    config = complete_config(MINIMAL | DIFFUSION)
    assert shape(config['sensor']) == (28 * 2, 28 * 2, 16 * 2)
    assert "up to 0.6 around the target" in capsys.readouterr().out
    # It is still 10 % if the diffusion is slow
    assert shape(complete_config(MINIMAL | DIFFUSION | {'print_time': 1e-3})['sensor']) == (36, 36, 10)
    # There is no resin outside of the vial
    square = {'vial': {'type': 'square', 'w_int': 2, 'w_ext': 3, 'medium': MEDIUM}}
    assert shape(complete_config(MINIMAL | DIFFUSION | square)['sensor']) == (40, 40, 32)


@pytest.mark.parametrize("changes, expected", [
    ({}, None),
    ({'sensor': {'scalex': 2.8, 'scaley': 2.8, 'scalez': 1.6}}, None),
    ({'sensor': {'scalex': 1.8, 'scaley': 2.8, 'scalez': 0.5}}, "too small in x and z"),
    ({'sensor': {'scalex': 1.8, 'scaley': 2.8, 'scalez': 0.5}, 'print_time': 0.01}, None),
    ({'sensor': {'scalex': 1.8, 'scaley': 2.8, 'scalez': 0.5}, 'physical_model': {'type': 'inhibitor'}}, None),
    # The sensor ends at the wall
    ({'vial': {'type': 'square', 'w_int': 2, 'w_ext': 3, 'medium': MEDIUM}}, None),
    ({'vial': {'type': 'square', 'w_int': 2, 'w_ext': 3, 'medium': MEDIUM}, 'sensor': {'scalex': 2, 'scaley': 1.8, 'scalez': 1.6}},
     "too small in y"),
])
def test_diffusion_warning(changes, expected):
    config = complete_config(MINIMAL | DIFFUSION | changes)
    messages = check_config(config, mi.load_dict(load_scene(config)))
    if expected is None:
        assert messages == []
    else:
        assert len(messages) == 1 and expected in messages[0]


def test_surface_aware_sensor():
    config = complete_config(MINIMAL | {'sensor': {'film': {'surface_aware': True}}, 'final_sensor': {}})
    assert config['sensor']['film']['surface_aware'] and 'surface_aware' not in config['final_sensor']['film']
    assert shape(config['sensor']) == shape(config['final_sensor'])
    mi.load_dict(load_scene(config))


VIALS = {
    'index_matched': ({'r': 7}, {}, 20),
    'cylindrical': ({'r_int': 7, 'r_ext': 16}, {'ior': 1.5}, 24),
    'square': ({'w_int': 14, 'w_ext': 30}, {'ior': 1.5}, 1.5 * 30 / 2**0.5),
    'double_cylindrical': ({'r_int_outer': 7, 'r_ext_outer': 8, 'r_int_inner': 2, 'r_ext_inner': 3, 'ior_inside_inner': 1.},
                           {'ior_inner': 1.5, 'ior_outer': 1.5}, 20),
    'custom': ({'filename_vial_outer': 'tests/files/cuvette_outer.ply', 'filename_vial_inner': 'tests/files/cuvette_inner.ply'},
               {'ior': 1.5}, None),
}


@pytest.mark.parametrize("kind", VIALS)
def test_vials(kind):
    required, defaults, distance = VIALS[kind]
    config = complete_config(MINIMAL | {'vial': {'type': kind, 'medium': MEDIUM} | required})
    height = {'cylindrical': {'height': 64.}, 'square': {'height': 100.}, 'custom': {}}.get(kind, {'height': 40.})
    assert config['vial'] == {'type': kind, 'medium': MEDIUM | {'albedo': 0.}} | required | defaults | height
    if distance is not None:
        assert config['projector']['distance'] == pytest.approx(distance)
    scene = mi.load_dict(load_scene(config))
    # All rays start outside of the vial
    vial = [s.bbox() for s in scene.shapes() if s.id() != 'target']
    radius = max(np.abs([np.array(box.min)[:2], np.array(box.max)[:2]]).max() for box in vial)
    assert config['projector']['distance'] > radius

    # Every required value is in the error
    for key in required:
        with pytest.raises(ValueError, match=f"not complete(.|\n)*'vial.{key}'"):
            complete_config(MINIMAL | {'vial': {'type': kind, 'medium': MEDIUM} | {k: v for k, v in required.items() if k != key}})


def test_double_vial_depth():
    """The light also has to reach the resin behind the inner vial"""
    vial = {'type': 'double_cylindrical', 'medium': MEDIUM} | VIALS['double_cylindrical'][0]
    config = complete_config(merge(MINIMAL, {'vial': None}) | {'vial': vial})
    assert (config['max_depth'], config['rr_depth']) == (8, 8)
    assert complete_config(config | {'max_depth': 7})['max_depth'] == 7
    assert 'max_depth' not in complete_config(MINIMAL)


def test_lens_optimization(tmp_path):
    """The dose is also calculated if only the field of view is specified"""
    os.makedirs(tmp_path / 'patterns')
    lens = {'type': 'lens', 'aperture_radius': 0.5, 'focus_distance': 50., 'distance': 50.} | SMALL
    metrics = []
    for size in ({'pixel_size': 0.05}, {'fov': float(np.rad2deg(2 * np.arctan(0.05 * 80 / 2 / 50.)))}):
        optimize(MINIMAL | {'projector': lens | size, 'output': str(tmp_path), 'n_steps': 2, 'spp': 4, 'spp_ref': 4})
        with open(tmp_path / 'output_metrics.json') as f:
            metrics.append(json.load(f)['numerical_absorbed_dose_per_cubicmeter'])
    assert metrics[0] == pytest.approx(metrics[1], rel=1e-2)


@pytest.mark.parametrize("options", [{}, {'fast_mode': False, 'spp': 2}])
def test_efficiencies(options, tmp_path, capsys):
    """The pixels which do not see the target only change the total efficiency"""
    results = []
    for resx, radon in ((80, False), (120, False), (80, True)):
        optimize(MINIMAL | {'projector': {'pixel_size': 0.05} | SMALL | {'resx': resx}, 'output': str(tmp_path), 'n_steps': 8,
                            'filter_radon': radon} | options)
        with open(tmp_path / 'output_metrics.json') as f:
            metrics = json.load(f)
        assert metrics['efficiency'] == metrics['total_efficiency'] < metrics['pattern_efficiency'] < 1
        results.append((metrics['pattern_efficiency'], metrics['total_efficiency'], metrics['numerical_absorbed_dose_per_cubicmeter']))
    small, large, filtered = np.array(results)
    assert large[0] == pytest.approx(small[0], rel=0.05) and large[1] == pytest.approx(small[1] * 80 / 120, rel=0.05)
    assert filtered == pytest.approx(small, rel=0.1)
    text = capsys.readouterr().out
    assert "Pattern efficiency ρ" in text and "Total efficiency η" in text and "All others are disabled" in text


@pytest.mark.parametrize("changes, expected", [
    ({}, True),
    ({'filter_radon': None}, True),
    ({'filter_radon': False}, False),
    ({'fast_mode': False, 'spp': 1}, False),
    ({'fast_mode': False, 'spp': 1, 'filter_radon': True}, True),
])
def test_filter_radon(changes, expected, tmp_path, capsys):
    """It is the default with the fast mode"""
    config = MINIMAL | {'projector': {'pixel_size': 0.05} | SMALL, 'output': str(tmp_path), 'n_steps': 1}
    optimize(config | changes)
    assert ("All others are disabled" in capsys.readouterr().out) == expected


def test_filter_radon_existing_patterns(tmp_path, capsys):
    """The light of existing patterns is not removed"""
    config = MINIMAL | {'projector': {'pixel_size': 0.05} | SMALL, 'output': str(tmp_path), 'n_steps': 1}
    patterns = np.ones((SMALL['n_patterns'], SMALL['resy'], SMALL['resx']), dtype=np.float32)
    default, unfiltered, filtered = [np.array(optimize(config | changes, patterns_fwd=patterns))
                                     for changes in ({}, {'filter_radon': False}, {'filter_radon': True})]
    assert np.allclose(default, unfiltered, rtol=1e-4) and np.sum(filtered) < 0.95 * np.sum(default)

    capsys.readouterr()
    np.savez(tmp_path / 'start.npz', patterns=patterns)
    optimize(config | {'projector': {'pixel_size': 0.05, 'patterns': str(tmp_path / 'start.npz')}, 'n_steps': 0})
    assert np.array_equal(np.load(tmp_path / 'patterns.npz')['patterns'], patterns)
    assert "All others are disabled" not in capsys.readouterr().out


def test_filter_corner():
    square = {'vial': {'type': 'square', 'w_int': 14, 'w_ext': 16, 'medium': MEDIUM}}
    assert complete_config(MINIMAL | square | {'filter_corner': {'radius': 0.2}})['filter_corner'] == {'dist': 8, 'radius': 0.2}
    assert complete_config(MINIMAL | square | {'filter_corner': {'dist': 7}})['filter_corner'] == {'dist': 7}
    assert 'filter_corner' not in complete_config(MINIMAL | square)


def test_index_matched_without_ior():
    config = MINIMAL | {'vial': {'type': 'index_matched', 'r': 7, 'medium': {'extinction': 0.1}}}
    mi.load_dict(load_scene(config))


def test_missing_values():
    with pytest.raises(ValueError) as error:
        complete_config({})
    keys = re.findall(r"- '(.*)'", str(error.value))
    assert keys == ['target.filename', 'target.size', 'vial.r_int', 'vial.r_ext', 'vial.medium.ior', 'vial.medium.extinction',
                    'projector.pixel_size']

    lens = {'type': 'lens', 'aperture_radius': 1., 'focus_distance': 50., 'distance': 50.}
    for key in ('aperture_radius', 'focus_distance', 'distance'):
        with pytest.raises(ValueError, match=f"'projector.{key}'"):
            complete_config(MINIMAL | {'projector': merge(lens, {'pixel_size': 0.05, key: None})})
    with pytest.raises(ValueError) as error:
        complete_config(MINIMAL | {'physical_model': {'type': 'inhibitor_diffusion'}})
    assert re.findall(r"- '(.*)'", str(error.value)) == ['print_time', 'physical_model.diffusion_coefficient',
                                                         'physical_model.number_time_steps']
    with pytest.raises(ValueError, match="'fov'"):
        complete_config(MINIMAL | {'projector': lens})
    with pytest.raises(ValueError, match="'target' has to be a dictionary"):
        complete_config(MINIMAL | {'target': 'benchy.ply'})


def test_lens_fov():
    """The size of a pixel is calculated from the field of view"""
    lens = {'type': 'lens', 'aperture_radius': 1., 'focus_distance': 50., 'distance': 50., 'fov': 10.}
    config = complete_config(MINIMAL | {'projector': lens})
    scene = mi.load_dict(load_scene(config))
    assert dr.allclose(scene.sensors()[0].voxel_size, scene.emitters()[0].pixel_size, rtol=1e-3)


@pytest.mark.parametrize("changes, reason", [
    ({}, None),
    ({'spp': 1, 'spp_ref': 1, 'spp_grad': 1, 'transmission_only': True, 'regular_sampling': True}, None),
    ({'vial': {'type': 'square', 'w_int': 14, 'w_ext': 16}}, None),
    # The user wants something else
    ({'spp': 4}, "'spp' = 4"),
    ({'spp_ref': 16}, "'spp_ref' = 16"),
    ({'spp_grad': 2}, "'spp_grad' = 2"),
    ({'transmission_only': False}, "'transmission_only' = false"),
    ({'regular_sampling': False}, "'regular_sampling' = false"),
    # Not possible
    ({'vial': {'medium': {'albedo': 0.5, 'phase': {'type': 'rayleigh'}}}}, "scattering"),
    ({'projector': {'type': 'telecentric', 'aperture_radius': 0.1, 'focus_distance': 20., 'distance': 20.}}, "TelecentricProjector"),
    ({'sensor': {'film': {'surface_aware': True}}, 'final_sensor': {}}, "surface-aware"),
    # One ray per pixel is not enough
    ({'sensor': {'scalex': 2, 'scaley': 2, 'scalez': 0.6, 'film': {'resx': 100, 'resy': 100, 'resz': 30}}}, "different sizes"),
])
def test_automatic_fast_mode(changes, reason):
    config = complete_config(merge(MINIMAL, changes))
    reasons = fast_mode_reasons(config, mi.load_dict(load_scene(config)))
    if reason is None:
        assert reasons == []
    else:
        assert len(reasons) == 1 and reason in reasons[0]


@pytest.mark.parametrize("changes, expected", [
    # (spp, spp_grad) during the optimization, and spp of the final dose
    ({'fast_mode': False}, (4, 4, 8)),
    ({'spp': 3}, (3, 3, 6)),
    ({'spp': 3, 'spp_grad': 2, 'spp_ref': 5}, (3, 2, 5)),
    ({}, (1, 1, 1)),
    ({'fast_mode': True, 'spp': 3}, (1, 1, 1)),
])
def test_spp(changes, expected, tmp_path, monkeypatch):
    calls = []
    render = mi.render
    monkeypatch.setattr(mi, 'render', lambda *args, **kwargs: calls.append((kwargs['spp'], kwargs.get('spp_grad'))) or render(*args, **kwargs))
    optimize(MINIMAL | {'projector': {'pixel_size': 0.05} | SMALL, 'output': str(tmp_path), 'n_steps': 1} | changes)
    assert calls[0] == expected[:2] and calls[-1] == (expected[2], None)


@pytest.mark.parametrize("variant_name", ['llvm_ad_mono', 'cuda_ad_mono'])
def test_optimize(variant_name, tmp_path, capsys):
    if variant_name not in mi.variants() or not dr.has_backend(getattr(dr.JitBackend, variant_name[:4].upper())):
        pytest.skip()
    mi.set_variant(variant_name)
    os.makedirs(tmp_path / 'patterns')
    config = merge(MINIMAL, {'projector': SMALL, 'output': str(tmp_path), 'n_steps': 15})
    original = copy.deepcopy(config)

    automatic = np.array(optimize(config))
    text = capsys.readouterr().out
    assert config == original
    assert "Using the fast mode" in text and "36 x 36 x 10 voxels" in text and "Warning" not in text and "ALIASING" not in text
    with open(tmp_path / 'output_metrics.json') as f:
        assert json.load(f)['iou'] > 0.99

    # Exactly the same as the explicit options
    explicit = np.array(optimize(complete_config(config) | {'fast_mode': True, 'loss': {'type': 'threshold', 'tl': 0.8, 'tu': 0.95}}))
    assert np.allclose(automatic, explicit, atol=1e-4)
    capsys.readouterr()

    for changes, expected in (({'fast_mode': False}, None), ({'spp': 2}, "not used because of\n  - 'spp' = 2")):
        usual = np.array(optimize(config | {'n_steps': 1} | changes))
        text = capsys.readouterr().out
        assert "Using the fast mode" not in text and (expected or "") in text
        assert usual.shape == automatic.shape


def test_command_line(tmp_path, monkeypatch, capsys):
    """The minimal configuration also works in the command line, and nested options can be added"""
    from drtvam.optimize import main
    config = merge(MINIMAL, {'target': {'filename': os.path.abspath(MINIMAL['target']['filename'])}, 'projector': SMALL})
    with open(tmp_path / 'config.json', 'w') as f:
        json.dump(config, f)
    monkeypatch.setattr('sys.argv', ['drtvam', '--backend=llvm', str(tmp_path / 'config.json'), '-Dn_steps=2', '-Dloss.tl=0.7',
                                     '-Dsensor.scalez=0.6'])
    main()
    assert "Using the fast mode" in capsys.readouterr().out
    with open(tmp_path / 'opt_config.json') as f:
        saved = json.load(f)
    # The saved file contains the defaults, so the result can be reproduced
    assert saved['loss'] == {'type': 'threshold', 'tl': 0.7}
    assert shape(saved['sensor']) == (36, 36, 12)
    assert saved['projector']['distance'] == 20
    assert np.load(tmp_path / 'final.npy').shape[:3] == (12, 36, 36)


def test_command_line_forward_mode(tmp_path, monkeypatch):
    """The dose of saved patterns is the same as after the optimization"""
    from drtvam.optimize import main
    config = merge(MINIMAL, {'target': {'filename': os.path.abspath(MINIMAL['target']['filename'])}, 'projector': SMALL,
                             'output': str(tmp_path / 'optimized'), 'n_steps': 3, 'export_wasserstein_distance': True})
    with open(tmp_path / 'config.json', 'w') as f:
        json.dump(config, f)
    optimize(config)
    with open(tmp_path / 'optimized' / 'output_metrics.json') as f:
        metrics = json.load(f)
    target, dose = (np.load(tmp_path / 'optimized' / f'{name}.npy') for name in ('target', 'final'))
    # The distance of two distributions which do not overlap much is the difference of their means
    assert metrics['wasserstein_distance'] == pytest.approx(dose[target > 0].mean() - dose[target == 0].mean(), rel=.05)

    args = ['drtvam', str(tmp_path / 'config.json'), '--forward_mode', '-D', f"output={tmp_path / 'forward'}"]
    monkeypatch.setattr('sys.argv', args + ['--patterns', str(tmp_path / 'optimized' / 'patterns.npz')])
    main()
    assert np.allclose(np.load(tmp_path / 'forward' / 'final.npy'), dose, atol=1e-3)

    monkeypatch.setattr('sys.argv', args)
    with pytest.raises(ValueError, match="you must specify the patterns"):
        main()


def test_memory():
    assert check_memory(400 * 400 * 400, 200**3) is None
    assert "GB" in check_memory(400 * 1024 * 768, 200**3)
    assert "GB" in check_memory(1, 1000**3)
    assert "'filter_radon' = true" in check_memory(200e6, 200**3) and "filter_radon" not in check_memory(200e6, 200**3, filter_radon=True)
    # A shorter history helps
    assert check_memory(130e6, 200**3) is not None
    assert check_memory(130e6, 200**3, {'type': 'linear_lbfgs', 'm': 1}) is None
    assert check_memory(130e6, 200**3, {'type': 'adam'}) is None
    # Dr.Jit rounds the size of the arrays to a power of two. This example needs 11.8 GB (measured with fewer patterns, and extrapolated)
    assert "roughly 12 GB" in check_memory(79.4e6, 550 * 286 * 440)
    assert check_memory(66e6, 550 * 286 * 440) is None


@pytest.mark.parametrize("changes, messages", [
    ({'target': {'size': 0}}, ["'target.size' = 0 has to be larger than 0"]),
    ({'target': {'size': '2'}}, ["'target.size' = '2' has to be a number"]),
    ({'vial': {'r_int': -1, 'medium': {'extinction': 0.}}}, ["'vial.r_int' = -1 has", "'vial.medium.extinction' = 0.0 has to be larger than 0"]),
    ({'vial': {'medium': {'extinction': float('nan')}}}, ["'vial.medium.extinction' = nan"]),
    ({'vial': {'medium': {'albedo': 1.}}}, ["'vial.medium.albedo' = 1.0 has to be at least 0 and smaller than 1"]),
    ({'vial': {'r_int': 9}}, ["'vial.r_int' = 9 has to be smaller than 'vial.r_ext' = 8"]),
    ({'vial': {'r_int': 8}}, ["has to be smaller"]),
    ({'vial': {'type': 'square', 'w_int': 3, 'w_ext': 2, 'r_int': None, 'r_ext': None}}, ["'vial.w_int' = 3 has to be smaller than 'vial.w_ext' = 2"]),
    ({'vial': {'type': 'double_cylindrical', 'r_int': None, 'r_ext': None, 'r_ext_outer': 8, 'r_int_outer': 7, 'r_ext_inner': 7.5, 'r_int_inner': 1,
               'ior_inside_inner': 1.}}, ["'vial.r_ext_inner' = 7.5 has to be smaller than 'vial.r_int_outer' = 7"]),
    ({'projector': {'pixel_size': -0.1}}, ["'projector.pixel_size' = -0.1"]),
    ({'projector': {'resx': 0}}, ["'projector.resx' = 0 has to be an integer of at least 1"]),
    ({'projector': {'n_patterns': 2.5}}, ["'projector.n_patterns' = 2.5 has to be an integer"]),
    # The projector would be inside of the vial
    ({'projector': {'distance': 7.9}}, ["'projector.distance' = 7.9 has to be larger than .* 8. "]),
    ({'vial': {'type': 'square', 'w_int': 14, 'w_ext': 16, 'r_int': None, 'r_ext': None}, 'projector': {'distance': 11}}, ["11.31"]),
    ({'n_steps': -1}, ["'n_steps' = -1 has to be an integer of at least 0"]),
    ({'spp': 0}, ["'spp' = 0"]),
    ({'sensor': {'scalex': 0., 'film': {'resy': 0}}}, ["'sensor.scalex'", "'sensor.film.resy'"]),
])
def test_impossible_values(changes, messages):
    with pytest.raises(ValueError, match="(?s)not possible.*" + ".*".join(messages)) as error:
        complete_config(merge(MINIMAL, changes))
    assert str(error.value).count('\n') == len(messages)


def test_height():
    """The default is only larger for very large vials and targets, for example if the unit is micrometer"""
    assert complete_config(MINIMAL)['vial']['height'] == 40
    assert complete_config(merge(MINIMAL, {'vial': {'height': 3}}))['vial']['height'] == 3
    assert complete_config(merge(MINIMAL, {'vial': {'r_int': 7000, 'r_ext': 8000}}))['vial']['height'] == 32000
    assert complete_config(merge(MINIMAL, {'target': {'size': 200}}))['vial']['height'] >= 50


@pytest.mark.parametrize("changes", [{'target': {'size': 0.05}}, {'target': {'box_center_x': 3}, 'sensor': {'scalex': 2, 'scaley': 2, 'scalez': 1}},
                                     {'projector': {'pixel_size': 1.5}}])
def test_target_without_voxels(changes, tmp_path):
    with pytest.raises(ValueError, match="does not contain the center of a single voxel"):
        optimize(merge(MINIMAL, changes | {'output': str(tmp_path)}))


@pytest.mark.parametrize("options", [{}, {'fast_mode': False}])
def test_target_without_light(options, tmp_path):
    """The projector is 10 mm above the target"""
    with pytest.raises(ValueError, match="No pixel of the projector sees the target"):
        optimize(merge(MINIMAL, {'target': {'box_center_z': 10}, 'projector': SMALL, 'output': str(tmp_path)} | options))
