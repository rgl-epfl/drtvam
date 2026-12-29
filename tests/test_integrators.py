"""The gradient has to be the exact adjoint of the simulation, for all kinds of vials, projectors, sensors and resins"""
import numpy as np
import pytest

import drtvam
import mitsuba as mi
import drjit as dr
from drtvam.optimize import target_transform

RES, N_PATTERNS, PIXELS = 12, 6, 16
MEDIUM = {'ior': 1.45, 'extinction': .3, 'albedo': 0.}
SCATTERING = MEDIUM | {'extinction': .6, 'albedo': .5, 'phase': {'type': 'hg', 'g': .8}}
GLASS = {'ior': 1.5, 'ior_surrounding': 1.33}
OCCLUSION = {'filename': 'tests/files/occlusion.ply'}

VIALS = {
    'index_matched': ('IndexMatchedVial', {'r': 2.5}),
    'cylindrical': ('CylindricalVial', {'r_int': 2.5, 'r_ext': 2.8} | GLASS),
    'square': ('SquareVial', {'w_int': 5., 'w_ext': 5.6} | GLASS),
    'double_cylindrical': ('DoubleCylindricalVial', {'r_int_outer': 2.5, 'r_ext_outer': 2.8, 'r_int_inner': .4, 'r_ext_inner': .6, 'ior_outer': 1.5,
                                                     'ior_inner': 1.5, 'ior_inside_inner': 1.33, 'ior_surrounding': 1.33}),
    'custom': ('CustomVial', {'filename_vial_outer': 'tests/files/cuvette_outer.ply', 'filename_vial_inner': 'tests/files/cuvette_inner.ply', 'ior': 1.5}),
    'black_occlusion': ('SquareVial', {'w_int': 5., 'w_ext': 5.6, 'occlusions': [OCCLUSION]} | GLASS),
    'glass_occlusion': ('SquareVial', {'w_int': 5., 'w_ext': 5.6, 'occlusions': [OCCLUSION | {'bsdf': {'type': 'dielectric', 'ext_ior': 1.45, 'int_ior': 1.5}}]} | GLASS),
}
PROJECTORS = {
    'collimated': {},
    'telecentric': {'aperture_radius': .3, 'focus_distance': 10.},
    'lens': {'aperture_radius': .3, 'focus_distance': 10.},
}


def build_scene(vial='cylindrical', projector='collimated', sensor='dda', medium=MEDIUM, surface_aware=False, size=4., **options):
    name, values = VIALS[vial]
    patterns = np.random.default_rng(0).random((N_PATTERNS, PIXELS, PIXELS)).astype(np.float32)
    patterns[patterns < .3] = 0
    scene = {
        'type': 'scene',
        'projector': {'type': projector, 'patterns': mi.TensorXf(patterns), 'pixel_size': size / PIXELS, 'motion': 'circular', 'distance': 10.}
                     | PROJECTORS[projector] | options,
        'sensor': {'type': sensor, 'to_world': mi.ScalarTransform4f().scale([size, size, size / 2]),
                   'film': {'type': 'vfilm', 'resx': RES, 'resy': RES, 'resz': RES // 2, 'surface_aware': surface_aware}},
    }
    if sensor == 'ratio':
        scene['sensor']['majorant'] = 5.
    if surface_aware:
        scene['target'] = {'type': 'ply', 'filename': 'tests/files/box_hole.ply', 'to_world': target_transform({'filename': 'tests/files/box_hole.ply', 'size': 2.5})[0], 'bsdf': {'type': 'null'}}
    return mi.load_dict(scene | getattr(drtvam.geometry, name)(values | {'medium': dict(medium)}).to_dict())


def check_adjoint(scene, tol=2e-4, spp=4, **options):
    """<w, A p> = <A^T w, p>, if both use the same rays"""
    params = mi.traverse(scene)
    key = 'projector.active_data'
    integrator = mi.load_dict({'type': 'volumeintegrator', 'max_depth': 12, 'rr_depth': 5} | options)
    data = params[key].numpy().astype(np.float64)
    dr.enable_grad(params[key])
    params.update()
    # `mi.render` does not allow the same seed for both
    volume = integrator.render(scene, sensor=0, seed=3, spp=spp)
    weights = np.random.default_rng(1).random(volume.shape).astype(np.float32)
    integrator.render_backward(scene, params, mi.TensorXf(weights), sensor=0, seed=3, spp=spp)
    dose, gradient = volume.numpy().astype(np.float64), params[key].grad.numpy()
    assert np.all(np.isfinite(dose)) and np.all(np.isfinite(gradient)) and dose.max() > 0
    assert np.vdot(weights, dose) == pytest.approx(gradient @ data, rel=tol)
    return dose


@pytest.mark.parametrize("variant", ["cuda_ad_mono", "llvm_ad_mono"])
@pytest.mark.parametrize("vial", VIALS)
@pytest.mark.parametrize("medium", ['absorption', 'scattering'])
def test_vials(variant, vial, medium):
    mi.set_variant(variant)
    check_adjoint(build_scene(vial, medium=MEDIUM if medium == 'absorption' else SCATTERING))


@pytest.mark.parametrize("variant", ["cuda_ad_mono"])
@pytest.mark.parametrize("projector", PROJECTORS)
@pytest.mark.parametrize("sensor", ['dda', 'ratio', 'delta'])
def test_projectors_and_sensors(variant, projector, sensor):
    mi.set_variant(variant)
    check_adjoint(build_scene(projector=projector, sensor=sensor, medium=SCATTERING))


@pytest.mark.parametrize("variant", ["cuda_ad_mono"])
@pytest.mark.parametrize("medium", ['absorption', 'scattering'])
@pytest.mark.parametrize("options", [{'transmission_only': False}, {'regular_sampling': True}, {'sample_time': True}, {'print_time': 3.}])
def test_options(variant, medium, options):
    mi.set_variant(variant)
    check_adjoint(build_scene(medium=MEDIUM if medium == 'absorption' else SCATTERING), **options)


@pytest.mark.parametrize("variant", ["cuda_ad_mono"])
@pytest.mark.parametrize("medium", ['absorption', 'scattering'])
@pytest.mark.parametrize("vial", ['cylindrical', 'square'])
def test_surface_aware(variant, medium, vial):
    """The first channel is the dose of the target, and the second one the dose around it"""
    mi.set_variant(variant)
    medium = MEDIUM if medium == 'absorption' else SCATTERING
    dose = check_adjoint(build_scene(vial, medium=medium, surface_aware=True))
    scene = build_scene(vial, medium=medium)
    normal = mi.load_dict({'type': 'volumeintegrator', 'max_depth': 12, 'rr_depth': 5}).render(scene, sensor=0, seed=3, spp=4).numpy()
    assert dose.shape == normal.shape[:3] + (2,)
    # Average of both channels, weighted with the volumes. The rays are a bit different, because of the additional surfaces
    volume = build_scene(vial, medium=medium, surface_aware=True)
    volume = volume.sensors()[0].compute_volume(volume).numpy()
    assert (dose * volume).sum() == pytest.approx(normal.sum() * volume.sum() / normal.size, rel=.01)
    assert dose[..., 0].max() > 0 and np.all(dose[volume == 0] == 0)
