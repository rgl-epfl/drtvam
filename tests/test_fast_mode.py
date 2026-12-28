import json

import numpy as np
import pytest

import drtvam
import mitsuba as mi
import drjit as dr
from drtvam.geometry import geometries
from drtvam.integrators import fast
from drtvam.optimize import optimize

MEDIUM = {'ior': 1.4849, 'extinction': 0.3, 'albedo': 0.0}
VIALS = {
    'index_matched': {'type': 'index_matched', 'r': 7., 'medium': MEDIUM},
    'cylindrical': {'type': 'cylindrical', 'r_int': 7., 'r_ext': 8., 'ior': 1.52, 'medium': MEDIUM},
    # The sensor is larger than the vial
    'small_cylindrical': {'type': 'cylindrical', 'r_int': 1.8, 'r_ext': 2., 'ior': 1.52, 'medium': MEDIUM},
    'square': {'type': 'square', 'w_int': 7., 'w_ext': 8., 'ior': 1.52, 'medium': MEDIUM},
    # Two segments per ray
    'double_cylindrical': {'type': 'double_cylindrical', 'r_ext_outer': 8., 'r_int_outer': 7., 'r_ext_inner': 1.2,
                           'r_int_inner': 1., 'ior_outer': 1.52, 'ior_inner': 1.5, 'ior_inside_inner': 1.4,
                           'medium': MEDIUM},
}
VARIANTS = ['cuda_ad_mono', 'llvm_ad_mono']


def build_scene(vial, projector={}, sensor={}, film={}):
    return mi.load_dict({
        'type': 'scene',
        'projector': {
            'type': 'collimated',
            'n_patterns': 30,
            'resx': 56,
            'resy': 33,
            'pixel_size': 0.101,
            'motion': 'circular',
            'distance': 20.
        } | projector if 'patterns' not in projector else projector,
        'sensor': {
            'type': 'dda',
            'to_world': mi.ScalarTransform4f().scale([4., 3.7, 3.]),
            'film': {'type': 'vfilm', 'resx': 43, 'resy': 36, 'resz': 21} | film,
        } | sensor
    } | geometries[vial['type']](vial).to_dict())


def load_integrators(split_rows=False, **props):
    props = {'max_depth': 16, 'rr_depth': 16, 'regular_sampling': True, 'print_time': 2.} | props
    return [mi.load_dict({'type': 'fastvolumeintegrator', 'split_rows': split_rows} | props),
            mi.load_dict({'type': 'volumeintegrator'} | props)]


def random_array(shape, seed=0):
    return np.random.default_rng(seed).random(shape, dtype=np.float32)


def dose_and_gradient(scene, integrator, data, weights):
    """Dose, and the gradient of the sum of the weighted dose"""
    params = mi.traverse(scene)
    data = mi.Float(data)
    dr.enable_grad(data)
    params['projector.active_data'] = data
    params.update()
    dose = mi.render(scene, params, integrator=integrator, spp=1)
    dr.backward(dr.sum(dose * mi.TensorXf(weights), axis=None))
    return dose.numpy(), dr.grad(data).numpy()


def assert_same(scene, tol=2e-4, integrators=None):
    # Mitsuba moves a ray by up to ~1e-4 mm after each surface, depending on the angle. In round vials, the fast integrator uses
    # the mean of all angles instead. This difference is ten times smaller than the error compared to the exact paths.
    fast_integrator, integrator = integrators or load_integrators()
    data = random_array(scene.emitters()[0].active_size())
    weights = random_array((*reversed(scene.sensors()[0].resolution()), 1), seed=1)
    dose, gradient = dose_and_gradient(scene, fast_integrator, data, weights)
    dose_ref, gradient_ref = dose_and_gradient(scene, integrator, data, weights)

    assert dose.shape == dose_ref.shape and gradient.shape == gradient_ref.shape
    assert np.linalg.norm(dose_ref) > 0
    assert np.linalg.norm(dose - dose_ref) < tol * np.linalg.norm(dose_ref)
    assert np.linalg.norm(gradient - gradient_ref) < tol * np.linalg.norm(gradient_ref)
    # The gradient is the exact transpose
    assert np.isclose(np.vdot(dose.astype(np.float64), weights), np.vdot(data.astype(np.float64), gradient), rtol=1e-5)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("vial", VIALS)
def test_same_as_volume_integrator(variant, vial):
    mi.set_variant(variant)
    assert_same(build_scene(VIALS[vial]))


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("projector", [
    {'clockwise': True, 'n_patterns': 1},
    # Several pixels per voxel, and slices without any pixel
    {'resx': 130, 'resy': 47, 'pixel_size': 0.03},
    # Several voxels per pixel, and the projector is higher than the sensor
    {'resx': 10, 'resy': 10, 'pixel_size': 0.41},
    {'cropx': 21, 'cropy': 13, 'crop_offset_x': 9, 'crop_offset_y': 11},
])
def test_projector(variant, projector):
    mi.set_variant(variant)
    assert_same(build_scene(VIALS['cylindrical'], projector))


@pytest.mark.parametrize("variant", VARIANTS)
def test_ray_on_grid_line(variant):
    mi.set_variant(variant)
    # One of the rays starts almost exactly on a grid line. It was stuck in a row of voxels in the DDA of the sensor.
    projector = {'n_patterns': 400, 'resx': 800, 'resy': 1, 'pixel_size': 0.01}
    sensor = {'to_world': mi.ScalarTransform4f().scale(4.)}
    scene = build_scene(VIALS['index_matched'], projector, sensor, {'resx': 400, 'resy': 400, 'resz': 1})
    data, weights = np.ones(400 * 800, dtype=np.float32), random_array((1, 400, 400, 1))
    gradient, gradient_ref = [dose_and_gradient(scene, integrator, data, weights)[1] for integrator in load_integrators()]
    # The error of a stuck ray is around 0.04
    assert np.abs(gradient - gradient_ref).max() < 0.01 * gradient_ref.mean()


def random_setup(seed, vial, layers):
    """Random sizes, resolutions, refractive indices, absorption, ... The rays are never exactly on the grid lines."""
    rng = np.random.default_rng(seed)
    r = rng.uniform(1.5, 8)
    medium = {'ior': rng.uniform(1.3, 1.6), 'extinction': 10**rng.uniform(-2, 0.3), 'albedo': 0.}
    wall, ior = rng.uniform(1.03, 1.3), rng.uniform(1.3, 1.9, 3)
    vial = {
        'index_matched': {'r': r},
        'cylindrical': {'r_int': r, 'r_ext': r * wall, 'ior': ior[0]},
        'square': {'w_int': 1.6 * r, 'w_ext': 1.6 * r * wall, 'ior': ior[0]},
        'double_cylindrical': {'r_ext_outer': r * wall, 'r_int_outer': r, 'r_ext_inner': 0.3 * r, 'r_int_inner': 0.22 * r,
                               'ior_outer': ior[0], 'ior_inner': ior[1], 'ior_inside_inner': ior[2]},
    }[vial] | {'type': vial, 'medium': medium}
    size = rng.uniform(0.8, 2.3) * r
    resx = int(rng.integers(5, 90))
    projector = {'n_patterns': int(rng.integers(1, 40)), 'resx': resx, 'resy': layers, 'clockwise': bool(rng.integers(2)),
                 'pixel_size': size * rng.uniform(0.8, 1.4) / resx}
    to_world = mi.ScalarTransform4f().translate([*rng.uniform(0.01, 0.1, 2) * r, 0]).scale(
        [size, size * rng.uniform(0.6, 1.2), projector['pixel_size'] * layers * rng.uniform(0.9, 1.1)])
    film = {'resx': int(rng.integers(3, 60)), 'resy': int(rng.integers(3, 60)), 'resz': layers}
    return build_scene(vial, projector, {'to_world': to_world}, film)


def fast_methods(monkeypatch, **props):
    """Yield all ways to calculate the primal pass: table or matrix, in one piece or in blocks"""
    for table in (True, False):
        for blocks in (False, True):
            with monkeypatch.context() as patch:
                if not table:
                    patch.setattr(fast._RayTable, 'create', staticmethod(lambda *args: None))
                if blocks:
                    patch.setattr(fast, 'MAX_MATRIX_SIZE', 0)
                    patch.setattr(fast, 'MAX_BLOCK_SIZE', 20_000)
                yield f"{table=} {blocks=}", load_integrators(**props)[0]


def assert_all_methods_same(scene, monkeypatch, tol):
    data = random_array(scene.emitters()[0].active_size())
    weights = random_array((*reversed(scene.sensors()[0].resolution()), 1), seed=1)
    dose_ref, gradient_ref = dose_and_gradient(scene, load_integrators()[1], data, weights)
    assert np.linalg.norm(dose_ref) > 0
    for name, integrator in fast_methods(monkeypatch):
        dose, gradient = dose_and_gradient(scene, integrator, data, weights)
        assert np.linalg.norm(dose - dose_ref) < tol * np.linalg.norm(dose_ref), name
        assert np.linalg.norm(gradient - gradient_ref) < tol * np.linalg.norm(gradient_ref), name
        assert np.isclose(np.vdot(dose.astype(np.float64), weights), np.vdot(data.astype(np.float64), gradient), rtol=1e-5), name


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("vial", ['index_matched', 'cylindrical', 'square', 'double_cylindrical'])
@pytest.mark.parametrize("layers, seed", [(1, seed) for seed in range(5)] + [(2, 10), (3, 12), (9, 14)])
def test_random_setups(variant, vial, layers, seed, monkeypatch):
    mi.set_variant(variant)
    assert_all_methods_same(random_setup(seed, vial, layers), monkeypatch, tol=1e-3)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("vial", ['index_matched', 'square'])
@pytest.mark.parametrize("layers", [1, 3])
def test_rays_between_voxels(variant, vial, layers, monkeypatch):
    mi.set_variant(variant)
    # All rays are exactly between two voxels. Each ray has to choose one of them, but not both or none.
    projector = {'n_patterns': 4, 'resx': 21, 'resy': layers, 'pixel_size': 0.25}
    scene = build_scene(VIALS[vial], projector, {'to_world': mi.ScalarTransform4f().scale([8., 8., 0.25 * layers])},
                        {'resx': 32, 'resy': 32, 'resz': layers})
    data = random_array(scene.emitters()[0].active_size())
    weights = random_array((layers, 32, 32, 1), seed=1)
    results = []
    for name, integrator in fast_methods(monkeypatch):
        dose, gradient = dose_and_gradient(scene, integrator, data, weights)
        assert np.isclose(np.vdot(dose.astype(np.float64), weights), np.vdot(data.astype(np.float64), gradient), rtol=1e-5), name
        results.append(dose)
    dose_ref = dose_and_gradient(scene, load_integrators()[1], data, weights)[0]
    for dose in results:
        assert np.allclose(dose.sum(axis=(1, 2)), dose_ref.sum(axis=(1, 2)), rtol=1e-4)
        assert np.linalg.norm(dose - results[0]) < 1e-3 * np.linalg.norm(results[0])


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("vial", ['index_matched', 'cylindrical', 'square', 'double_cylindrical'])
@pytest.mark.parametrize("pixel, parts, odd", [
    # Size of a pixel in voxels. The rows are split into parts which fit to the slices.
    (1., 2, 0), (0.75, 6, 0), (1.5, 6, 0), (2., 4, 0), (1 / 3, 2, 0),
    # The rows are exactly between two slices
    (1., 2, 1), (0.5, 2, 1)])
def test_split_rows(variant, vial, pixel, parts, odd, monkeypatch):
    mi.set_variant(variant)
    voxel = 0.17
    resx, resy = 2 * int(3.2 / voxel / pixel), 2 * round(3.5 / pixel) + odd
    sensor = {'to_world': mi.ScalarTransform4f().translate([0.0131, -0.0177, 0.]).scale([39 * voxel, 36 * voxel, 6 * voxel])}
    film = {'resx': 39, 'resy': 36, 'resz': 6}
    projector = {'n_patterns': 13, 'resx': resx, 'resy': resy, 'pixel_size': pixel * voxel}
    scene = build_scene(VIALS[vial], projector, sensor, film)
    # Use many small pixels with the same value as reference
    fine = {'resy': resy * parts, 'pixel_size': mi.Point2f(pixel * voxel, pixel * voxel / parts)}
    reference = build_scene(VIALS[vial], projector | fine, sensor, film)

    patterns, weights = random_array((13, resy, resx)), random_array((6, 36, 39, 1), seed=1)
    fine_patterns = np.repeat(patterns, parts, axis=1)
    dose_ref, gradient_ref = dose_and_gradient(reference, load_integrators()[1], fine_patterns.ravel(), weights)
    gradient_ref = gradient_ref.reshape(13, resy, parts, resx).sum(axis=2).ravel()
    for name, integrator in fast_methods(monkeypatch, split_rows=True):
        dose, gradient = dose_and_gradient(scene, integrator, patterns.ravel(), weights)
        assert np.linalg.norm(dose - dose_ref) < 5e-4 * np.linalg.norm(dose_ref), name
        assert np.linalg.norm(gradient - gradient_ref) < 5e-4 * np.linalg.norm(gradient_ref), name
        assert np.isclose(np.vdot(dose.astype(np.float64), weights), np.vdot(patterns.astype(np.float64), gradient), rtol=1e-5), name


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("vial", ['cylindrical', 'square'])
def test_split_rows_active_pixels(variant, vial):
    mi.set_variant(variant)
    patterns = random_array((30, 33, 56), seed=2)
    patterns[patterns < 0.9] = 0
    patterns[:, :, 25:30] = 0
    weights = random_array((21, 36, 43, 1), seed=1)
    dose_ref, gradient_ref = dose_and_gradient(build_scene(VIALS[vial]), load_integrators(split_rows=True)[0], patterns.ravel(),
                                               weights)
    projector = {'type': 'collimated', 'patterns': mi.TensorXf(patterns), 'filter_nonzero': True, 'pixel_size': 0.101,
                 'motion': 'circular', 'distance': 20.}
    dose, gradient = dose_and_gradient(build_scene(VIALS[vial], projector), load_integrators(split_rows=True)[0],
                                       patterns[patterns > 0], weights)
    assert np.linalg.norm(dose - dose_ref) < 1e-6 * np.linalg.norm(dose_ref)
    gradient_ref = gradient_ref.reshape(patterns.shape)[patterns > 0]
    assert np.linalg.norm(gradient - gradient_ref) < 1e-6 * np.linalg.norm(gradient_ref)


@pytest.mark.parametrize("variant", VARIANTS)
def test_almost_parallel_ray(variant, monkeypatch):
    mi.set_variant(variant)
    # A component of the direction of one ray is ~1e-8 instead of 0 due to rounding errors. The dose of this ray was 1e8 times
    # too large, because the distance to the next voxel has no correct digits.
    vial = {'type': 'double_cylindrical', 'r_ext_outer': 5.50476240737147, 'r_int_outer': 4.786749919453452,
            'r_ext_inner': 1.4360249758360357, 'r_int_inner': 1.0530849822797594, 'ior_outer': 1.4232740194744196,
            'ior_inner': 1.4899821934790773, 'ior_inside_inner': 1.3250885127044496,
            'medium': {'ior': 1.4239960479264153, 'extinction': 1.764500684491914, 'albedo': 0.0}}
    projector = {'n_patterns': 36, 'resx': 71, 'resy': 1, 'pixel_size': 0.11142246892062456}
    sensor = {'to_world': mi.ScalarTransform4f().scale([6.341007232666016, 5.587245941162109, 0.10946325212717056])}
    scene = build_scene(vial, projector, sensor, {'resx': 40, 'resy': 27, 'resz': 1})
    # The central ray is almost on a grid line, so the general integrator can choose the other voxel
    assert_all_methods_same(scene, monkeypatch, tol=0.05)


@pytest.mark.parametrize("variant", VARIANTS)
def test_active_pixels(variant):
    mi.set_variant(variant)
    patterns = random_array((30, 33, 56), seed=2)
    patterns[patterns < 0.9] = 0
    patterns[:, :, 25:30] = 0
    projector = {'type': 'collimated', 'patterns': mi.TensorXf(patterns), 'filter_nonzero': True, 'pixel_size': 0.101,
                 'motion': 'circular', 'distance': 20.}
    scene = build_scene(VIALS['cylindrical'], projector)
    assert scene.emitters()[0].active_size() < 0.2 * patterns.size
    # There are only a few rays per voxel
    assert_same(scene, tol=1e-3)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("vial", VIALS.values(), ids=VIALS.keys())
@pytest.mark.parametrize("split_rows", [False, True])
def test_find_pixels(variant, vial, split_rows):
    """Exactly the pixels which illuminate the target are found"""
    mi.set_variant(variant)
    scene = build_scene(vial, projector={'cropx': 50, 'crop_offset_x': 3})
    sensor, projector = scene.sensors()[0], scene.emitters()[0]
    params = mi.traverse(scene)
    key = 'projector.active_data'
    pixels = projector.active_pixels.numpy()
    params[key] = mi.Float(random_array(len(pixels), 1))
    params.update()

    volume = np.zeros(sensor.film().data.shape, dtype=np.float32)
    # Also in the resin of the double vial
    volume[3:6, 15:20, 37:41] = 1
    volume = mi.TensorXf(volume)
    fast_integrator, usual = load_integrators(split_rows)
    found = fast_integrator.find_pixels(scene, sensor, volume)
    # Nothing changes, and the size of the blocks does not matter
    assert dr.width(projector.active_data) == len(pixels) and dr.max(projector.active_data)[0] > 0
    assert np.array_equal(projector.active_pixels.numpy(), pixels)
    blocks = fast_integrator.find_pixels(scene, sensor, volume, block_size=777)
    assert np.array_equal(found.numpy(), blocks.numpy())
    assert 0 < dr.width(found) < 0.5 * len(pixels)

    # The other pixels do not illuminate the target, and without the found ones there is no light
    dose = lambda data, integrator: np.sum(simulate(scene, params, integrator, data) * volume.numpy())
    is_found = np.isin(pixels, found.numpy())
    integrators = [fast_integrator] if split_rows else [fast_integrator, usual]
    for integrator in integrators:
        assert dose(np.where(is_found, 0, 1), integrator) <= 1e-6 * dose(np.ones(len(pixels)), integrator)
    # Each found pixel is needed
    for i in np.random.default_rng(0).choice(np.flatnonzero(is_found), 5, replace=False):
        assert dose(np.arange(len(pixels)) == i, fast_integrator) > 0


def simulate(scene, params, integrator, data):
    params['projector.active_data'] = mi.Float(np.asarray(data, dtype=np.float32))
    params.update()
    return mi.render(scene, params, integrator=integrator, spp=1).numpy()


@pytest.mark.parametrize("variant", VARIANTS)
def test_no_light(variant):
    mi.set_variant(variant)
    # All pixels are above the sensor
    scene = build_scene(VIALS['cylindrical'], {'resy': 100, 'cropy': 3})
    data, weights = random_array(30 * 3 * 56), random_array((21, 36, 43, 1))
    dose, gradient = dose_and_gradient(scene, load_integrators()[0], data, weights)
    assert np.all(dose == 0) and np.all(gradient == 0)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("vial", VIALS)
def test_table_or_matrix(variant, vial):
    mi.set_variant(variant)
    integrator = load_integrators()[0]
    mi.render(build_scene(VIALS[vial]), integrator=integrator)
    # The matrix is only required if the vial is not round
    assert (integrator._table is None) == (integrator._matrix is not None) == (vial == 'square')
    integrator.clear_cache()
    assert integrator._table is None and integrator._matrix is None


@pytest.mark.parametrize("variant", VARIANTS)
def test_crossing_rays(variant):
    mi.set_variant(variant)
    # The vial is a strong lens, so there are caustics
    vial = {'type': 'cylindrical', 'r_int': 1.8, 'r_ext': 2., 'ior': 1.9, 'medium': MEDIUM | {'ior': 1.9}}
    scene = build_scene(vial, {'resx': 150, 'pixel_size': 0.027})
    integrators = load_integrators()
    assert_same(scene, integrators=integrators)
    table = integrators[0]._table
    # There are copies of some paths
    assert dr.width(table.geometry) > 4 * 150


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("vial", ['cylindrical', 'square'])
def test_memory_limits(variant, vial, monkeypatch):
    mi.set_variant(variant)
    monkeypatch.setattr(fast, 'MAX_MATRIX_SIZE', 0)
    monkeypatch.setattr(fast, 'MAX_BLOCK_SIZE', 100_000)
    assert_same(build_scene(VIALS[vial]))
    monkeypatch.setattr(fast, 'MAX_MATRIX_SIZE', 2**30)
    assert_same(build_scene(VIALS[vial]))


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("vial", ['cylindrical', 'square'])
def test_changed_scene(variant, vial):
    mi.set_variant(variant)
    scene = build_scene(VIALS[vial])
    params = mi.traverse(scene)
    integrators = load_integrators()
    # The table or the matrix is stored, but it should not be used anymore if something changes
    for key, value in [(None, None), ('printing_medium.sigma_t.value.value', 0.1), ('vial_interior.bsdf.eta', 0.9)]:
        if key is not None:
            params[key] = value
            params.update()
        assert_same(scene, integrators=integrators)


@pytest.mark.parametrize("variant", VARIANTS)
def test_forward_ad(variant):
    mi.set_variant(variant)
    scene = build_scene(VIALS['cylindrical'])
    params = mi.traverse(scene)
    patterns = mi.Float(random_array(scene.emitters()[0].active_size()))

    a = mi.Float(1.)
    dr.enable_grad(a)
    params['projector.active_data'] = a * a * patterns
    params.update()
    dose = mi.render(scene, params, integrator=load_integrators()[0])
    dr.forward(a)
    assert np.linalg.norm(dose.numpy()) > 0
    assert np.allclose(dr.grad(dose).numpy(), 2 * dose.numpy(), rtol=1e-4)


@pytest.mark.parametrize("change, issue", [
    ({}, None),
    ({'integrator': {'regular_sampling': False}}, "'regular_sampling' = false"),
    ({'integrator': {'transmission_only': False}}, "'transmission_only' = false"),
    ({'integrator': {'sample_time': True}}, "'sample_time' = true"),
    ({'projector': {'type': 'lens', 'aperture_radius': 1., 'focus_distance': 20.}}, "has to be 'collimated'"),
    ({'sensor': {'type': 'ratio', 'majorant': 1.}}, "has to be 'dda'"),
    ({'film': {'surface_aware': True}}, "surface-aware"),
    ({'sensor': {'to_world': mi.ScalarTransform4f().scale(41.)}}, "higher than"),
    ({'vial': {'medium': MEDIUM | {'albedo': 0.5, 'phase': {'type': 'rayleigh'}}}}, "scattering"),
    ({'vial': {'occlusions': [{'filename': 'tests/files/occlusion.ply'}]}}, "clear or index matched"),
    # A tilted plate, see below
    ({'vial': {'occlusions': [{'filename': None, 'bsdf': {'type': 'null'}}]}}, "same for all z"),
])
@pytest.mark.parametrize("variant", ['llvm_ad_mono'])
def test_issues(variant, change, issue, tmp_path):
    mi.set_variant(variant)
    vial = VIALS['cylindrical'] | change.get('vial', {})
    if issue == "same for all z":
        mi.load_dict({'type': 'cube', 'to_world': mi.ScalarTransform4f().rotate([1, 0, 0], 20)}).write_ply(
            str(tmp_path / 'tilted.ply'))
        vial['occlusions'][0]['filename'] = str(tmp_path / 'tilted.ply')
    scene = build_scene(vial, change.get('projector', {}), change.get('sensor', {}), change.get('film', {}))
    integrator = load_integrators(**change.get('integrator', {}))[1]
    issues = fast.fast_mode_issues(scene, scene.sensors()[0], integrator)
    if issue is None:
        assert issues == []
    else:
        assert len(issues) == 1 and issue in issues[0]
        with pytest.raises(Exception):
            mi.render(scene, integrator=load_integrators(**change.get('integrator', {}))[0])


@pytest.mark.parametrize("variant", ['llvm_ad_mono'])
def test_only_gradients_of_patterns(variant):
    mi.set_variant(variant)
    scene = build_scene(VIALS['cylindrical'])
    params = mi.traverse(scene)
    dr.enable_grad(params['printing_medium.sigma_t.value.value'])
    params.update()
    dose = mi.render(scene, params, integrator=load_integrators()[0])
    with pytest.raises(Exception):
        dr.backward(dr.sum(dose, axis=None))


def run_optimization(output, patterns_fwd=None, **changes):
    (output / 'patterns').mkdir(parents=True)
    config = {
        'vial': VIALS['cylindrical'],
        'projector': {'type': 'collimated', 'n_patterns': 40, 'resx': 60, 'resy': 50, 'pixel_size': 0.05,
                      'motion': 'circular', 'distance': 20},
        'sensor': {'type': 'dda', 'scalex': 2, 'scaley': 2, 'scalez': 1.2,
                   'film': {'type': 'vfilm', 'resx': 40, 'resy': 40, 'resz': 24}},
        'target': {'filename': 'tests/files/box_hole.ply', 'size': 1.6},
        'loss': {'type': 'threshold', 'tl': 0.8, 'tu': 0.95},
        'n_steps': 7, 'output': str(output)
    } | changes
    optimize(json.loads(json.dumps(config)), patterns_fwd=patterns_fwd)
    return np.load(output / 'loss.npy'), np.load(output / 'final.npy')


SAME_AS_FAST = {'spp': 1, 'spp_ref': 1, 'spp_grad': 1, 'regular_sampling': True, 'transmission_only': True}


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("options", [
    {},
    {'filter_radon': True, 'progressive': True},
    {'filter_corner': {'dist': 1., 'radius': 0.1}},
    {'optimizer': {'type': 'lbfgs'}, 'filter_radon': True},
    {'optimizer': {'type': 'adam', 'lr': 0.1}, 'loss': {'type': 'l2'},
     'projector': {'type': 'collimated', 'n_patterns': 40, 'resx': 60, 'resy': 50, 'pixel_size': 0.05,
                   'motion': 'circular', 'distance': 20, 'max_pattern_value': 0.5}},
    {'final_sensor': {'type': 'dda', 'scalex': 2.1, 'scaley': 2.2, 'scalez': 1.2,
                      'film': {'type': 'vfilm', 'resx': 40, 'resy': 40, 'resz': 24}}},
    {'physical_model': {'type': 'inhibitor'}, 'loss': {'type': 'threshold_inhibitor', 'tl': 0.8, 'tu': 0.95}},
    {'psf_analysis': [{'x': 20, 'y': 25, 'index_pattern': 3, 'intensity': 2.}]},
])
def test_optimize(variant, options, tmp_path):
    mi.set_variant(variant)
    loss_ref, dose_ref = run_optimization(tmp_path / 'reference', **SAME_AS_FAST, **options)
    loss, dose = run_optimization(tmp_path / 'fast', fast_mode=True, **options)
    assert np.linalg.norm(dose_ref) > 0
    assert np.allclose(loss, loss_ref, rtol=0.01)
    assert np.linalg.norm(dose - dose_ref) < 0.01 * np.linalg.norm(dose_ref)


@pytest.mark.parametrize("variant", VARIANTS)
def test_forward_mode(variant, tmp_path):
    mi.set_variant(variant)
    patterns = random_array((40, 50, 60))
    dose_ref, dose = [run_optimization(tmp_path / name, patterns_fwd=patterns, **options)[1]
                      for name, options in [('reference', SAME_AS_FAST), ('fast', {'fast_mode': True})]]
    assert np.linalg.norm(dose - dose_ref) < 1e-3 * np.linalg.norm(dose_ref)


def test_config(tmp_path, capsys, monkeypatch):
    mi.set_variant('llvm_ad_mono')
    used = []
    render = fast.FastVolumeIntegrator.render
    monkeypatch.setattr(fast.FastVolumeIntegrator, 'render',
                        lambda self, *args, **kwargs: used.append(kwargs.get('spp')) or render(self, *args, **kwargs))

    # It is used automatically if nothing else is specified, see also test_config.py
    run_optimization(tmp_path / 'false', **SAME_AS_FAST, n_steps=1, fast_mode=False)
    run_optimization(tmp_path / 'spp', n_steps=1, spp=2)
    assert not used
    run_optimization(tmp_path / 'default', **SAME_AS_FAST, n_steps=1)
    assert len(used) > 0
    used.clear()
    capsys.readouterr()
    run_optimization(tmp_path / 'true', n_steps=1, fast_mode=True, spp=8)
    assert len(used) > 0
    assert "'fast_mode' uses 'spp' = 1 instead of 8" in capsys.readouterr().out

    # All problems are listed at once
    medium = MEDIUM | {'albedo': 0.5, 'phase': {'type': 'rayleigh'}}
    with pytest.raises(ValueError) as error:
        run_optimization(tmp_path / 'error', fast_mode=True, regular_sampling=False, transmission_only=False,
                         vial=VIALS['cylindrical'] | {'medium': medium})
    for issue in ("'fast_mode' = true is not compatible with", "'regular_sampling' = false", "'transmission_only' = false",
                  "scattering"):
        assert issue in str(error.value)
    for value in ('auto', 1, 0):
        with pytest.raises(ValueError, match="either true or false"):
            run_optimization(tmp_path / f'invalid_{value}', fast_mode=value)


def test_exported_files(tmp_path, capsys):
    mi.set_variant('llvm_ad_mono')
    run_optimization(tmp_path / 'result', n_steps=2, fast_mode=True)
    # They are written in the background, but all of them have to be complete at the end
    assert "All files have been written" in capsys.readouterr().out.splitlines()[-1]
    assert len(list((tmp_path / 'result' / 'patterns').iterdir())) == 40
    patterns = np.load(tmp_path / 'result' / 'patterns.npz')['patterns']
    normalized = np.load(tmp_path / 'result' / 'patterns_normalized_uint8.npz')['patterns']
    assert patterns.shape == normalized.shape == (40, 50, 60) and normalized.max() == 255
    assert np.abs(normalized - 255 * patterns / patterns.max()).max() <= 1
    image = np.array(mi.Bitmap(str(tmp_path / 'result' / 'patterns' / '0007.exr'))).squeeze()
    assert np.array_equal(image, patterns[7])
    for name in ('final', 'target'):
        # The slices are arranged in a grid
        volume, image = np.load(tmp_path / 'result' / f'{name}.npy'), np.array(mi.Bitmap(str(tmp_path / 'result' / f'{name}.exr')))
        assert np.array_equal(image[:volume.shape[1], :volume.shape[2]].squeeze(), volume[0].squeeze()) and volume.max() > 0
    assert (tmp_path / 'result' / 'histogram.png').stat().st_size > 10_000


def test_failed_export(tmp_path, monkeypatch):
    mi.set_variant('llvm_ad_mono')

    def fail(*args, **kwargs):
        raise OSError("No space left on device")

    # An error in a background thread must not be ignored
    monkeypatch.setitem(optimize.__globals__, 'save_npz', fail)
    with pytest.raises(OSError, match="No space left"):
        run_optimization(tmp_path / 'result', n_steps=1, fast_mode=True)


@pytest.mark.parametrize("variant", VARIANTS)
def test_no_stripes(variant, tmp_path):
    mi.set_variant(variant)
    # With 1 ray per pixel, the slices contain one or two rows of pixels, and the optimization compensates that
    options = {'projector': {'type': 'collimated', 'n_patterns': 40, 'resx': 80, 'resy': 32, 'pixel_size': 0.0375,
                             'motion': 'circular', 'distance': 20}, 'n_steps': 15}
    std = []
    for name, sampling in [('one', {'regular_sampling': True, 'spp': 1}), ('fast', {'fast_mode': True})]:
        run_optimization(tmp_path / name, **options, **sampling)
        patterns = np.load(tmp_path / name / 'patterns.npz')['patterns']
        # The real dose
        dose = run_optimization(tmp_path / f'{name}_real', patterns_fwd=patterns, **options, regular_sampling=False, spp_ref=64)[1]
        target = np.load(tmp_path / name / 'target.npy').squeeze() > 0.5
        std.append(dose.squeeze()[target].std())
    assert std[0] > 0.15
    assert std[1] < 0.05
