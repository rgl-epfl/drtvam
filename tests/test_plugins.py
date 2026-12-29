"""Own vials, motions and losses, see `docs/src/plugin_doc.rst`"""
import numpy as np
import pytest

import drtvam
import mitsuba as mi
import drjit as dr
from drtvam import geometry, loss, motion
from drtvam.optimize import optimize


@pytest.fixture
def registered():
    """Remove the new plugins at the end"""
    known = [(plugins, dict(plugins)) for plugins in (geometry.geometries, motion.motions, loss.losses)]
    yield
    for plugins, before in known:
        plugins.clear()
        plugins.update(before)


def test_own_plugins(registered, tmp_path):
    mi.set_variant('cuda_ad_mono')

    class ThickVial(geometry.CylindricalVial):
        def __init__(self, params):
            super().__init__(params | {'r_ext': 2 * params['r_int']})

    class HalfTurn(motion.CircularMotion):
        def eval(self, time):
            return super().eval(time / 2)

    class CubicLoss(loss.ThresholdedLoss):
        def __init__(self, props):
            super().__init__(props | {'K': 3})

    drtvam.register_geometry('thick', ThickVial)
    drtvam.register_motion('half', HalfTurn)
    drtvam.register_loss('cubic', CubicLoss)
    volume = optimize({
        'vial': {'type': 'thick', 'r_int': 1.5, 'ior': 1.5, 'medium': {'ior': 1.4, 'extinction': .1}},
        'projector': {'type': 'collimated', 'n_patterns': 40, 'resx': 40, 'resy': 12, 'pixel_size': .06, 'motion': 'half', 'distance': 10},
        'sensor': {'type': 'dda', 'scalex': 1.8, 'scaley': 1.8, 'scalez': .6, 'film': {'type': 'vfilm', 'resx': 30, 'resy': 30, 'resz': 10}},
        'target': {'filename': 'tests/files/box_hole.ply', 'size': 1.6}, 'loss': {'type': 'cubic', 'tl': .8, 'tu': .95}, 'n_steps': 15,
        'output': str(tmp_path)}).numpy()[..., 0]
    target = np.load(tmp_path / 'target.npy')[..., 0] > .5
    assert np.mean((volume > .87) == target) > .97

    for function, cls in ((drtvam.register_geometry, ThickVial), (drtvam.register_motion, HalfTurn), (drtvam.register_loss, CubicLoss)):
        with pytest.raises(ValueError, match='already registered'):
            function({drtvam.register_geometry: 'thick', drtvam.register_motion: 'half', drtvam.register_loss: 'cubic'}[function], cls)
        with pytest.raises(ValueError, match='not a subclass'):
            function('new', dict)


def test_unknown_types(tmp_path):
    mi.set_variant('cuda_ad_mono')
    config = {'vial': {'type': 'cylindrical', 'r_int': 1.5, 'r_ext': 1.6, 'medium': {'ior': 1.4, 'extinction': .1}},
              'projector': {'type': 'collimated', 'n_patterns': 4, 'resx': 20, 'resy': 6, 'pixel_size': .1},
              'target': {'filename': 'tests/files/box_hole.ply', 'size': 1.2}, 'n_steps': 1, 'output': str(tmp_path)}
    for section in ('loss', 'optimizer'):
        with pytest.raises(ValueError, match='Unknown'):
            optimize(config | {section: {'type': 'something'}})
    with pytest.raises(ValueError):
        optimize(config | {'vial': config['vial'] | {'type': 'something'}})
