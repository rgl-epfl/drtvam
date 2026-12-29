import copy
import re

import numpy as np
import pytest

import drtvam
import mitsuba as mi
import drjit as dr
from drtvam.checks import check_aliasing, check_config, check_width
from drtvam.config import complete_config
from drtvam.messages import warn
from drtvam.optimize import fast_mode_reasons, load_scene, optimize

# The target is a plate with a hole and a size of 1.6 x 1.6 x 0.4
CONFIG = {
    'vial': {'type': 'cylindrical', 'r_int': 7., 'r_ext': 8., 'ior': 1.52, 'medium': {'ior': 1.5, 'extinction': 0.1, 'albedo': 0.}},
    'projector': {'type': 'collimated', 'n_patterns': 10, 'resx': 100, 'resy': 14, 'pixel_size': 0.05, 'motion': 'circular',
                  'distance': 20},
    'sensor': {'type': 'dda', 'scalex': 1.6, 'scaley': 1.6, 'scalez': 0.4,
               'film': {'type': 'vfilm', 'resx': 32, 'resy': 32, 'resz': 8}},
    'target': {'filename': 'tests/files/box_hole.ply', 'size': 1.6},
    'loss': {'type': 'threshold', 'tl': 0.8, 'tu': 0.95},
    'n_steps': 1
}
SCATTERING = {'medium': CONFIG['vial']['medium'] | {'albedo': 0.5, 'phase': {'type': 'rayleigh'}}}


def merge(config, changes):
    """Replace only the given entries of nested dictionaries. `None` removes an entry."""
    config = dict(config)
    for key, value in changes.items():
        if value is None:
            del config[key]
        elif isinstance(value, dict) and key in config:
            config[key] = merge(config[key], value)
        else:
            config[key] = value
    return config


def film(resx, resy, resz):
    return {'film': {'resx': resx, 'resy': resy, 'resz': resz}}


def square(**changes):
    return {'type': 'square', 'w_int': 14., 'w_ext': 16., 'r_int': None, 'r_ext': None} | changes


@pytest.mark.parametrize("changes, expected", [
    ({}, []),
    ({'fast_mode': True}, []),
    ({'regular_sampling': True, 'spp': 1}, []),
    ({'vial': SCATTERING}, []),
    # The radius of the target is 1.13
    ({'vial': {'medium': {'extinction': 1.8}}}, []),
    ({'vial': {'medium': {'extinction': 2.5}}}, ["absorbs too much light. Only 5.9%"]),
    # The vial does not matter, because its absorption is the same for all angles
    ({'vial': {'r_int': 40., 'r_ext': 50.}, 'projector': {'distance': 60}}, []),
    # Voxels and pixels
    ({'sensor': film(16, 16, 4)}, []),
    ({'sensor': film(32, 32, 4)}, ["are not cubes"]),
    ({'sensor': film(24, 24, 6)}, ["do not fit to the voxels"]),
    ({'sensor': film(64, 64, 16)}, ["do not fit to the voxels"]),
    ({'projector': {'pixel_size': 0.0499}}, []),
    ({'projector': {'pixel_size': 0.049}}, ["do not fit to the voxels"]),
    # Size of the target
    ({'target': {'size': 1.7}}, ["larger than the sensor in x and y and z"]),
    ({'target': {'box_center_z': 0.1}}, ["larger than the sensor in z"]),
    ({'target': {'box_center_x': 0.1}}, ["larger than the sensor in x"]),
    ({'vial': {'r_int': 1.1, 'r_ext': 2.}}, ["not completely within the resin"]),
    ({'vial': {'r_int': 1.2, 'r_ext': 2.}}, []),
    # The thick wall shifts the light, so the projector has to cover 4.2 mm on each side for an angle of 54 degrees
    ({'vial': square(w_int=1.5), 'projector': {'resx': 180}}, ["not completely within the resin"]),
    ({'vial': square(w_int=1.7), 'projector': {'resx': 180}}, []),
    ({'vial': square(w_int=1.7), 'projector': {'resx': 130}}, ["not wide enough"]),
    ({'vial': {'height': 0.3}}, ["not completely within the resin"]),
    # Refraction. The radius of the target is 1.13 mm
    ({'vial': {'r_int': 1.5, 'r_ext': 1.6}}, ["does not reach the outer part"]),
    ({'vial': {'r_int': 1.5, 'r_ext': 1.6, 'ior_surrounding': 1.33}}, []),
    # The target has to be visible. It is magnified to 1.70 mm in x
    ({'projector': {'resx': 70}}, []),
    ({'projector': {'resx': 60}}, ["not wide enough"]),
    ({'projector': {'resx': 60}, 'vial': square()}, ["not wide enough"]),
    ({'projector': {'resy': 4}}, ["not high enough"]),
    ({'projector': {'resx': 60, 'resy': 4}}, ["not high enough", "not wide enough"]),
    ({'projector': {'cropx': 70, 'crop_offset_x': 15}}, []),
    ({'projector': {'cropx': 80, 'crop_offset_x': 20}}, ["cut off at the left or right edge.*covers x from -1.5 to 2.5.*"
                                                          "Remove 'cropx' and 'crop_offset_x'.*not centered"]),
    ({'projector': {'cropy': 9, 'crop_offset_y': 0}}, ["not high enough"]),
    ({'projector': {'cropy': 9, 'crop_offset_y': 0}, 'target': {'box_center_z': 0.05, 'size': 1.2}}, []),
    # Sampling
    ({'transmission_only': False}, ["'transmission_only' = false with a low 'spp' = 4"]),
    ({'transmission_only': False, 'spp': 10}, []),
    ({'projector': {'type': 'telecentric', 'aperture_radius': 0.1, 'focus_distance': 20.}}, ["'telecentric' with a low 'spp' = 4"]),
    ({'projector': {'type': 'lens', 'aperture_radius': 0.1, 'focus_distance': 20.}, 'spp': 9}, ["'lens' with a low 'spp' = 9"]),
    ({'projector': {'type': 'lens', 'aperture_radius': 0.1, 'focus_distance': 20.}, 'spp': 10}, []),
    ({'projector': {'type': 'lens', 'aperture_radius': 0., 'focus_distance': 20.}, 'spp': 1}, []),
    ({'regular_sampling': True}, []),
    ({'regular_sampling': True, 'spp': 32}, ["always uses one ray per pixel, so 'spp' = 32 is ignored"]),
    ({'regular_sampling': True, 'spp': 8, 'spp_ref': 16, 'spp_grad': 1}, ["so 'spp' = 8 and 'spp_ref' = 16 are ignored"]),
    ({'regular_sampling': True, 'transmission_only': False}, ["low 'spp' = 1. Consider 'regular_sampling' = false"]),
    # Vial
    ({'vial': {'type': 'index_matched', 'r': 7., 'r_int': None, 'r_ext': None, 'ior': None}}, ["never perfectly index matched"]),
    ({'vial': {'occlusions': [{'filename': 'tests/files/occlusion.ply'}]}}, ["contains occlusions"]),
])
def test_messages(changes, expected):
    mi.set_variant('llvm_ad_mono')
    config = merge(CONFIG, changes)
    messages = all_messages(config, mi.load_dict(load_scene(copy.deepcopy(config))))
    assert len(messages) == len(expected), messages
    for message, text in zip(messages, expected):
        assert text in message or re.search(text, message)


def all_messages(config, scene):
    radon = mi.load_dict({'type': 'radon', 'max_depth': 6, 'rr_depth': 6}).render(scene, spp=4).numpy()
    return check_config(config, scene) + [message for message in [check_width(config, scene, np.flatnonzero(radon))] if message]


def test_width_of_square_vial():
    """The corners of the target need the largest width if the vial is rotated by 45 degrees"""
    mi.set_variant('llvm_ad_mono')
    vial = {'type': 'square', 'w_int': 1.8, 'w_ext': 2.4, 'ior': 1.59, 'medium': {'ior': 1.35, 'extinction': 0.05}}
    for resx, expected in ((44, True), (56, False)):
        config = CONFIG | {'vial': vial, 'projector': CONFIG['projector'] | {'n_patterns': 40, 'resx': resx}}
        message = (all_messages(config, mi.load_dict(load_scene(config))) + [None])[0]
        # The width is enough from the sides, but not from the corners
        assert (message is not None) == expected
        if expected:
            assert 0.1 < int(re.search(r"edge in (\d+)% of the patterns", message)[1]) / 100 < 1


def test_names_of_occlusions():
    """Mitsuba merges meshes with the same material to one without a name"""
    mi.set_variant('llvm_ad_mono')
    clear = {'bsdf': {'type': 'dielectric', 'int_ior': 1.52, 'ext_ior': 1.5}}
    occlusions = [{'filename': 'docs/src/resources/benchy.ply'} | clear, {'filename': 'tests/files/hollow_gear.ply'} | clear,
                  {'filename': 'tests/files/occlusion.ply'}]
    config = complete_config(merge(CONFIG, {'vial': {'occlusions': occlusions}}))
    reasons = fast_mode_reasons(config, mi.load_dict(load_scene(config)))
    assert any("the shape of 'docs/src/resources/benchy.ply' and 'tests/files/hollow_gear.ply'" in reason for reason in reasons), reasons
    assert any("the material of 'tests/files/occlusion.ply'" in reason for reason in reasons), reasons


def test_colors(monkeypatch, capsys):
    monkeypatch.delenv('NO_COLOR', raising=False)
    monkeypatch.delenv('FORCE_COLOR', raising=False)
    warn("test")
    # Not in a file
    assert capsys.readouterr().out == "Warning: test\n"
    monkeypatch.setenv('FORCE_COLOR', '1')
    warn("test")
    assert capsys.readouterr().out == "\033[33mWarning: test\033[0m\n"
    monkeypatch.setenv('NO_COLOR', '1')
    warn("test")
    assert capsys.readouterr().out == "Warning: test\n"


def relative_dose(config, radii):
    """Dose at the given distances to the center for uniform patterns, relative to the center."""
    scene = mi.load_dict(load_scene(copy.deepcopy(config)))
    params = mi.traverse(scene)
    params['projector.active_data'] = dr.ones(mi.Float, dr.width(params['projector.active_data']))
    params.update()
    dose = mi.render(scene, params, integrator=mi.load_dict({'type': 'fastvolumeintegrator', 'split_rows': True}),
                     sensor=scene.sensors()[0]).numpy().squeeze()
    position = (np.arange(40) + 0.5) * 3 / 40 - 1.5
    radius = np.hypot(position, position[:, None])
    means = [dose[(radius > r - 0.05) & (radius < r + 0.05)].mean() for r in radii]
    return np.array(means) / dose[radius < 0.5].mean(), all_messages(config, scene)


# A single slice which is slightly larger than the target. Without absorption, the dose is uniform if all angles contribute
SLICE = {'projector': {'n_patterns': 72, 'resy': 1}, 'sensor': {'scalex': 3., 'scaley': 3., 'scalez': 0.075} | film(40, 40, 1),
         'vial': {'medium': {'extinction': 1e-3}}}


@pytest.mark.parametrize("resx, warning", [(60, True), (70, False)])
def test_projector_width(resx, warning):
    mi.set_variant('llvm_ad_mono')
    # The corners of the target have a radius of 1.13
    (dose,), messages = relative_dose(merge(merge(CONFIG, SLICE), {'projector': {'resx': resx}}), [1.08])
    assert (dose < 0.95) == warning
    assert any("not wide" in message for message in messages) == warning


def test_refraction_limit():
    mi.set_variant('llvm_ad_mono')
    config = merge(merge(CONFIG, SLICE), {'vial': {'r_int': 1.5, 'r_ext': 1.6}})
    dose, messages = relative_dose(config, [0.95, 1.2])
    assert dose[0] > 0.93 and dose[1] < 0.87, dose
    assert any("The limit is r_ext / n = 1.067" in message for message in messages)


@pytest.mark.parametrize("changes, expected", [
    ({'fast_mode': True}, None),
    # Two pixels per voxel
    ({'fast_mode': True, 'sensor': film(16, 16, 4)}, None),
    ({'fast_mode': True, 'sensor': film(24, 24, 6)}, "'fast_mode' uses exactly one ray"),
    # `spp` is ignored
    ({'fast_mode': True, 'spp': 8, 'sensor': film(24, 24, 6)}, "'fast_mode' uses exactly one ray"),
    # The pixels are larger than the voxels
    ({'fast_mode': True, 'sensor': film(64, 64, 16)}, "Voxels of the sensor:    0.025 x 0.025 x 0.025"),
    ({'regular_sampling': True, 'sensor': film(24, 24, 6)}, "'regular_sampling' uses exactly one ray"),
    # The sizes are the same, but there is an odd number of rows and an even number of slices
    ({'regular_sampling': True, 'projector': {'resy': 15}}, "Rows of the projector: 15"),
    ({'regular_sampling': True, 'projector': {'resy': 15, 'cropy': 10, 'crop_offset_y': 2}}, "exactly between two slices"),
    ({'regular_sampling': True, 'projector': {'resy': 15}, 'sensor': {'scalez': 0.45} | film(32, 32, 9)}, None),
    ({'regular_sampling': True, 'projector': {'resy': 15}, 'sensor': film(16, 16, 4)}, "exactly between two slices"),
    ({'fast_mode': True, 'projector': {'resy': 15}}, None),
    ({'projector': {'resy': 15}}, None),
    ({'spp': 1, 'sensor': film(24, 24, 6)}, None),
])
def test_aliasing(changes, expected):
    mi.set_variant('llvm_ad_mono')
    config = merge(CONFIG, changes)
    scene = mi.load_dict(load_scene(copy.deepcopy(config)))
    message = check_aliasing(config, scene)
    assert (message is None) == (expected is None)
    if expected is not None:
        assert expected in message
        # There is only one warning about this
        assert check_config(config, scene) == []


def test_optimize_prints_warnings(tmp_path, capsys):
    mi.set_variant('llvm_ad_mono')
    (tmp_path / 'patterns').mkdir()
    config = CONFIG | {'output': str(tmp_path), 'fast_mode': True}
    optimize(copy.deepcopy(merge(config, {'sensor': film(24, 24, 6), 'projector': {'resx': 60}})))
    output = capsys.readouterr().out
    assert output.count("Warning: ") == 1 and "Warning: The projector is not wide enough" in output
    # At the start and at the end
    assert output.count("ALIASING: ") == 2
    assert output.index("ALIASING: ") < output.index("Optimizing patterns") < output.rindex("ALIASING: ")
    optimize(copy.deepcopy(config))
    output = capsys.readouterr().out
    assert "Warning: " not in output and "ALIASING" not in output
