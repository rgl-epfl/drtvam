import inspect
import json
import glob
import os
import re

import numpy as np
import pytest

import drtvam
import mitsuba as mi
from drtvam import geometry, lbfgs, loss, options
from drtvam.config import complete_config
from drtvam.optimize import optimize
from drtvam.options import unknown_options

MINIMAL = {
    'target': {'filename': 'tests/files/box_hole.ply', 'size': 1.6},
    'vial': {'r_int': 7, 'r_ext': 8, 'medium': {'ior': 1.5, 'extinction': 0.1}},
    'projector': {'pixel_size': 0.05, 'n_patterns': 10, 'resx': 80, 'resy': 16}
}


@pytest.mark.parametrize("config, expected", [
    # Typing errors
    ({'filter_radom': True}, "'filter_radom' does not exist and is ignored. Did you mean 'filter_radon'"),
    ({'n_step': 3}, "Did you mean 'n_steps'"),
    ({'Spp': 3}, "Did you mean 'spp'"),
    ({'target': {'box_centre_x': 1}}, "Did you mean 'target.box_center_x'"),
    ({'vial': {'ior_surounding': 1.3}}, "Did you mean 'vial.ior_surrounding'"),
    ({'vial': {'medium': {'extintion': 1.3}}}, "Did you mean 'vial.medium.extinction'"),
    ({'vial': {'occlusions': [{'filename': 'a.ply'}, {'filname': 'a.ply'}]}}, "Did you mean 'vial.occlusions[1].filename'"),
    ({'projector': {'pixelsize': 1}}, "Did you mean 'projector.pixel_size'"),
    ({'final_sensor': {'film': {'surface_awar': 1}}}, "Did you mean 'final_sensor.film.surface_aware'"),
    ({'loss': {'weight_objects': 1}}, "Did you mean 'loss.weight_object'"),
    ({'optimizer': {'type': 'sgd', 'momentun': 1}}, "Did you mean 'optimizer.momentum'"),
    ({'filter_corner': {'radus': 1}}, "Did you mean 'filter_corner.radius'"),
    ({'physical_model': {'type': 'inhibitor', 'inhibitor_ini': 1}}, "Did you mean 'physical_model.inhibitor_init'"),
    ({'psf_analysis': [{'x': 1, 'y': 1, 'index': 1}]}, "'psf_analysis[0].index' does not exist"),
    # Wrong section
    ({'surface_aware': True}, "It belongs to 'sensor.film'"),
    ({'loss': {'n_steps': 3}}, "It belongs to the top level"),
    ({'medium': {}}, "It belongs to 'vial'"),
    # Wrong type
    ({'vial': {'type': 'square', 'r_int': 3}}, "'vial.r_int' does not exist for the type 'square'"),
    ({'projector': {'fov': 3}}, "'projector.fov' does not exist for the type 'collimated'"),
    ({'loss': {'type': 'l2', 'tl': 0.8}}, "'loss.tl' does not exist for the type 'l2'"),
    ({'physical_model': {'type': 'inhibitor'}, 'loss': {'tl': 0.8}}, "for the type 'threshold_inhibitor'"),
    # Something completely different
    ({'xyz': 3}, "The option 'xyz' does not exist and is ignored."),
])
def test_unknown(config, expected):
    messages = unknown_options(config)
    assert len(messages) == 1 and expected in messages[0]


def test_no_warnings():
    assert unknown_options({}) == unknown_options(MINIMAL) == unknown_options(complete_config(MINIMAL)) == []
    # Comments, and types which are registered by the user
    assert unknown_options({'_comment': 'test', 'vial': {'_note': 1}, 'loss': {'type': 'my_loss', 'a': 1}}) == []
    # Wrong types of the values lead to another error
    assert unknown_options({'target': 'benchy.ply', 'psf_analysis': [3], 'vial': None}) == []


@pytest.mark.parametrize("filename", glob.glob('tests/files/box*.json') + glob.glob('tests/files/*cylindrical.json'), ids=os.path.basename)
def test_files(filename):
    with open(filename) as f:
        assert unknown_options(json.load(f)) == []


def test_all_options():
    """If an option is added to the code, it also has to be added to the list"""
    read = r"""(?:{0}\.get\(|{0}\[)['"](\w+)['"]|['"](\w+)['"] in {0}\b"""
    used = lambda text, name: {a or b for a, b in re.findall(read.format(name), text)}
    source = lambda *path: open(os.path.join(os.path.dirname(drtvam.__file__), *path)).read()

    for name in ('optimize.py', 'checks.py', 'physical_models.py', 'config.py', 'utils.py'):
        assert used(source(name), 'config') <= options.GENERAL | {'dist', 'inhibitor_init'}, name
    base = used(inspect.getsource(geometry.Container), 'params') | {'type'}
    assert base == options.VIAL[0]
    assert used(inspect.getsource(geometry.Container), 'medium') | {'phase'} == options.MEDIUM
    for kind, cls in geometry.geometries.items():
        assert used(inspect.getsource(cls), 'params') - base == options.VIAL[1][kind], kind
    common, types = options.PROJECTOR
    assert used(source('projector.py') + source('motion.py'), 'props') == (common | types['lens']) - {'type'}
    assert used(source('sensor.py'), 'props') | {'film', 'type'} | {f'scale{x}' for x in 'xyz'} == \
        options.SENSOR[0].union(*options.SENSOR[1].values()) | {'to_world'}
    assert used(source('film.py'), 'props') | {'type'} == options.FILM
    assert used(source('integrators', 'filter_corner.py'), 'props') == options.FILTER_CORNER

    for kind, cls in loss.losses.items():
        text = ''.join(inspect.getsource(c) for c in cls.__mro__ if c is not object) + inspect.getsource(loss.get_weight_sparsity)
        assert used(text, 'props') == options.LOSS[1][kind], kind
    classes = {'linear_lbfgs': lbfgs.LinearLBFGS, 'lbfgs': lbfgs.LBFGS, 'adam': mi.ad.Adam, 'sgd': mi.ad.SGD}
    internal = {'self', 'params', 'render_fn', 'loss_fn', 'line_search_fn'}
    for kind, cls in classes.items():
        assert set(inspect.signature(cls.__init__).parameters) - internal == options.OPTIMIZER[1][kind], kind


def test_messages(tmp_path, capsys):
    """Unknown options in all sections are really ignored, and there is one warning for each of them"""
    mi.set_variant('llvm_ad_mono')
    wrong = {'filter_radom': True, 'projector': MINIMAL['projector'] | {'pixelsize': 3, '_comment': 'test'}, 'loss': {'_comment': 1, 'tI': 3},
             'sensor': {'scale': 1, '_comment': 1, 'film': {'resxyz': 1, '_comment': 1}}, 'optimizer': {'learning_rate': 1, '_comment': 1}}
    options = {'n_steps': 1, 'output': str(tmp_path)}
    dose = optimize(MINIMAL | options | wrong)
    text = capsys.readouterr().out
    assert text.count("does not exist") == 6 and "_comment" not in text
    for name in ('filter_radom', 'projector.pixelsize', 'loss.tI', 'sensor.scale', 'sensor.film.resxyz', 'optimizer.learning_rate'):
        assert text.count(f"The option '{name}' does not exist") == 1
    assert np.allclose(np.array(dose), np.array(optimize(MINIMAL | options)), rtol=1e-4)

    # The reason for the missing value
    with pytest.raises(ValueError, match="(?s)not complete.*'vial.r_int'.*'vial.r_itn' does not exist.*Did you mean 'vial.r_int'"):
        complete_config(MINIMAL | {'vial': {'r_itn': 7, 'r_ext': 8, 'medium': MINIMAL['vial']['medium']}})


@pytest.mark.parametrize("motion", [{}, {'clockwise': True}])
def test_orientation(motion):
    """A pixel is at the same position in the printing plane for all projectors: x to the right and y down, seen from the projector"""
    mi.set_variant('llvm_ad_mono')
    size = {'n_patterns': 5, 'resx': 41, 'resy': 21, 'motion': 'circular', 'distance': 50.} | motion
    lens = {'aperture_radius': 1e-4, 'focus_distance': 50.}
    projectors = [mi.load_dict(size | props) for props in (
        {'type': 'collimated', 'pixel_size': 0.1}, {'type': 'telecentric', 'pixel_size': 0.1} | lens, {'type': 'lens', 'pixel_size': 0.1} | lens,
        {'type': 'lens', 'fov': float(np.rad2deg(2 * np.arctan(41 * 0.1 / 2 / 50)))} | lens)]
    for pattern in range(5):
        angle = 2 * np.pi * pattern / 5 * (-1 if motion else 1)
        forward, right = -np.array([np.cos(angle), np.sin(angle), 0]), np.array([-np.sin(angle), np.cos(angle), 0])
        for x, y in ((0, 0), (20, 10), (33, 4), (40, 20)):
            expected = (x - 20) * 0.1 * right + (10 - y) * 0.1 * np.array([0, 0, 1])
            for projector in projectors:
                ray, _ = projector.sample_ray(mi.Float(pattern / 5), mi.Vector2f(0.), mi.Vector2f((x + 0.5) / 41, (y + 0.5) / 21),
                                              mi.Point2f(0.5))
                origin, direction = np.array(ray.o).ravel(), np.array(ray.d).ravel()
                point = origin - (origin @ forward) / (direction @ forward) * direction
                assert np.allclose(point, expected, atol=1e-3)
