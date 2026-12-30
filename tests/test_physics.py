"""
Compare the simulation with analytic results, and with a small independent simulation in double precision (`reference.py`).

There is no scattering, except for `test_scattering`.
"""
import numpy as np
import pytest

import drtvam
import mitsuba as mi
import drjit as dr
from drtvam.geometry import geometries
import reference as simulation

VARIANTS = ['cuda_ad_mono', 'llvm_ad_mono']
INTEGRATORS = ['volumeintegrator', 'fastvolumeintegrator']
SIGMA = 0.25
MEDIUM = {'ior': 1.48, 'extinction': SIGMA, 'albedo': 0.}
VIALS = {
    'index_matched': {'type': 'index_matched', 'r': 5., 'medium': MEDIUM},
    'cylindrical': {'type': 'cylindrical', 'r_int': 5., 'r_ext': 6., 'ior': 1.54, 'medium': MEDIUM},
    'square': {'type': 'square', 'w_int': 7., 'w_ext': 8., 'ior': 1.54, 'medium': MEDIUM},
    'double_cylindrical': {'type': 'double_cylindrical', 'r_ext_outer': 6., 'r_int_outer': 5., 'r_ext_inner': 1.4,
                           'r_int_inner': 1., 'ior_outer': 1.54, 'ior_inner': 1.5, 'ior_inside_inner': 1.4, 'medium': MEDIUM},
}
PROJECTOR = {'type': 'collimated', 'n_patterns': 7, 'resx': 50, 'resy': 1, 'pixel_size': 0.17, 'motion': 'circular',
             'distance': 20.}
# The center is shifted, so there are no rays along the grid lines
CENTER, SIZE, RES = np.array([0.0613, -0.0371, 0.]), np.array([8.1, 7.7, 0.17]), (23, 20, 1)


def build_scene(vial, projector={}, center=CENTER, size=SIZE, res=RES, sensor={}):
    return mi.load_dict({
        'type': 'scene',
        'projector': PROJECTOR | projector,
        'sensor': {
            'type': 'dda',
            'to_world': mi.ScalarTransform4f().translate(list(center)).scale(list(size)),
            'film': {'type': 'vfilm'} | dict(zip(('resx', 'resy', 'resz'), map(int, res))),
        } | sensor
    } | geometries[vial['type']](vial).to_dict())


def simulate(scene, patterns, integrator='volumeintegrator'):
    """Dose of the patterns with shape [resz, resy, resx]"""
    params = mi.traverse(scene)
    params['projector.active_data'] = mi.Float(np.asarray(patterns, dtype=np.float32).ravel())
    params.update()
    integrator = mi.load_dict({'type': integrator, 'regular_sampling': True, 'print_time': 1., 'max_depth': 16, 'rr_depth': 16})
    return mi.render(scene, params, integrator=integrator, spp=1).numpy()[..., 0].astype(np.float64)


def backproject(scene, weights, integrator='volumeintegrator'):
    """Gradient of `sum(dose * weights)` with respect to the patterns"""
    params = mi.traverse(scene)
    data = dr.zeros(mi.Float, scene.emitters()[0].active_size())
    dr.enable_grad(data)
    params['projector.active_data'] = data
    params.update()
    integrator = mi.load_dict({'type': integrator, 'regular_sampling': True, 'print_time': 1., 'max_depth': 16, 'rr_depth': 16})
    dose = mi.render(scene, params, integrator=integrator, spp=1)
    dr.backward(dr.sum(dose * mi.TensorXf(np.asarray(weights, dtype=np.float32)[..., None]), axis=None))
    return dr.grad(data).numpy().reshape(scene.emitters()[0].size()).astype(np.float64)


def pixel_position(i, n, pixel_size=PROJECTOR['pixel_size']):
    return (i + 0.5 - n / 2) * pixel_size


def reference(vial, patterns, projector={}, center=CENTER, size=SIZE, res=RES, **options):
    """Independent simulation of patterns with shape [n_patterns, resy, resx]"""
    return simulation.simulate(VIALS.get(vial, vial) if isinstance(vial, str) else vial, PROJECTOR | projector, patterns, center, size, res, **options)


def limit(vial):
    # Mitsuba slightly moves the rays after each surface. This is only relevant for meshes
    return 1e-3 if vial == 'square' else 1e-4


def error(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("integrator", INTEGRATORS)
@pytest.mark.parametrize("vial", VIALS)
def test_reference(variant, integrator, vial):
    mi.set_variant(variant)
    patterns = np.random.default_rng(0).random((7, 1, 50))
    dose = simulate(build_scene(VIALS[vial]), patterns, integrator)[0]
    assert error(dose, reference(vial, patterns)[0]) < limit(vial)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("projector", ['telecentric', 'lens'])
@pytest.mark.parametrize("vial", VIALS)
def test_other_projectors(variant, projector, vial):
    mi.set_variant(variant)
    patterns = np.random.default_rng(7).random((7, 1, 50))
    # With a tiny aperture, there is one ray per pixel again
    options = {'type': projector, 'aperture_radius': 1e-6, 'focus_distance': 20.}
    assert error(simulate(build_scene(VIALS[vial], options), patterns), reference(vial, patterns, options)) < limit(vial)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("integrator", INTEGRATORS)
def test_layers(variant, integrator):
    mi.set_variant(variant)
    patterns = np.random.default_rng(1).random((7, 3, 50))
    # There are three rows of pixels, but four slices. No light hits the lowest slice, and the first row is the highest one.
    center, size = CENTER + [0, 0, -0.17 / 2], SIZE * [1, 1, 4]
    dose = simulate(build_scene(VIALS['cylindrical'], {'resy': 3}, center, size, (*RES[:2], 4)), patterns, integrator)
    assert np.all(dose[0] == 0)
    for z in range(1, 4):
        assert error(dose[z], reference('cylindrical', patterns[:, 3 - z, None])[0]) < limit('cylindrical')
    assert error(dose, reference('cylindrical', patterns, center=center, size=size, res=(*RES[:2], 4))) < limit('cylindrical')


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("integrator", INTEGRATORS)
def test_energy(variant, integrator):
    mi.set_variant(variant)
    patterns = np.random.default_rng(2).random((7, 1, 50))
    # The sensor is larger than the vial, so it sees all the absorbed light
    size = np.array([10.5, 10.6, 0.17])
    dose = simulate(build_scene(VIALS['index_matched'], size=size), patterns, integrator)
    path = 2 * np.sqrt(5.**2 - pixel_position(np.arange(50), 50)**2)
    absorbed = 0.17**2 * np.sum(patterns * (1 - np.exp(-SIGMA * path)))
    assert np.isclose(dose.sum() * np.prod(size / RES), absorbed, rtol=1e-4)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("integrator", INTEGRATORS)
def test_uniform_illumination(variant, integrator):
    mi.set_variant(variant)
    n = 180
    size = np.array([6., 6., 0.05])
    projector = {'n_patterns': n, 'resx': 200, 'pixel_size': 0.05}
    dose = simulate(build_scene(VIALS['index_matched'], projector, size=size, res=(15, 15, 1)), np.ones((n, 1, 200)), integrator)
    # The light from each angle is attenuated on the way to the voxel: exp(-SIGMA * distance)
    x, y = [CENTER[a] + (np.arange(15) + 0.5) * 0.4 - 3 for a in range(2)]
    angle = 2 * np.pi * np.arange(n) / n
    along = x[None, :, None] * np.cos(angle) + y[:, None, None] * np.sin(angle)
    across = x[None, :, None] * np.sin(angle) - y[:, None, None] * np.cos(angle)
    expected = SIGMA * np.exp(-SIGMA * (np.sqrt(5.**2 - across**2) - along)).sum(axis=-1)
    assert np.allclose(dose[0], expected, rtol=5e-3)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("integrator", INTEGRATORS)
def test_radon_transform(variant, integrator):
    mi.set_variant(variant)
    # The gradient is the attenuated Radon transform of the weights. The integral is known for a Gaussian.
    width, x0, y0 = 0.8, 0.9, -0.5
    size, res = np.array([8., 8., 0.17]), (160, 160, 1)
    scene = build_scene(VIALS['index_matched'], size=size, res=res)
    x, y = [CENTER[a] + (np.arange(160) + 0.5) * 0.05 - 4 for a in range(2)]
    gaussian = np.exp(-((x - x0)**2 + (y[:, None] - y0)**2) / (2 * width**2))
    projection = backproject(scene, gaussian[None], integrator)[:, 0]
    angle, position = 2 * np.pi * np.arange(7)[:, None] / 7, pixel_position(np.arange(50), 50)
    # Distances between the ray and the center of the Gaussian, and between the entrance of the vial and the center
    across = position + x0 * np.sin(angle) - y0 * np.cos(angle)
    along = np.sqrt(5.**2 - position**2) - x0 * np.cos(angle) - y0 * np.sin(angle)
    expected = np.sqrt(2 * np.pi) * width * np.exp(-across**2 / (2 * width**2) - SIGMA * along + (SIGMA * width)**2 / 2)
    # At 0 degrees, the rays are parallel to the voxels, so the error is up to half a voxel
    assert error(projection * np.prod(size / res) / (0.17**2 * SIGMA), expected) < 1e-2


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("integrator", INTEGRATORS)
@pytest.mark.parametrize("vial", VIALS)
def test_linear_and_adjoint(variant, integrator, vial):
    mi.set_variant(variant)
    rng = np.random.default_rng(3)
    scene = build_scene(VIALS[vial])
    a, b, weights = rng.random((7, 1, 50)), rng.random((7, 1, 50)), rng.random((1, 20, 23))
    dose_a, dose_b = simulate(scene, a, integrator), simulate(scene, b, integrator)
    assert error(simulate(scene, 2 * a + 0.3 * b, integrator), 2 * dose_a + 0.3 * dose_b) < 1e-5
    assert np.isclose(np.sum(dose_a * weights), np.sum(a * backproject(scene, weights, integrator)), rtol=1e-5)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("integrator", INTEGRATORS)
@pytest.mark.parametrize("vial", VIALS)
def test_symmetry(variant, integrator, vial):
    mi.set_variant(variant)
    patterns = np.random.default_rng(4).random((8, 1, 50))
    projector, grid = {'n_patterns': 8}, (np.zeros(3), np.array([8., 8., 0.17]), (20, 20, 1))
    scene = build_scene(VIALS[vial], projector, *grid)
    dose = simulate(scene, patterns, integrator)[0]
    # Rotate everything by 90 degrees: (x, y) -> (-y, x)
    assert error(simulate(scene, np.roll(patterns, 2, axis=0), integrator)[0], np.rot90(dose, axes=(1, 0))) < 1e-4
    # Mirror everything: (x, y) -> (x, -y)
    mirrored = build_scene(VIALS[vial], projector | {'clockwise': True}, *grid)
    assert error(simulate(mirrored, patterns[..., ::-1], integrator)[0], dose[::-1]) < 1e-4


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("sensor", ['dda', 'ratio', 'delta'])
def test_scattering(variant, sensor):
    mi.set_variant(variant)
    # The light is scattered forward by less than 0.1 degrees, so only the absorption counts
    albedo = 0.4
    medium = MEDIUM | {'extinction': SIGMA / (1 - albedo), 'albedo': albedo, 'phase': {'type': 'hg', 'g': 0.999999}}
    size, res = np.array([10.5, 10.6, 0.4]), np.array([6, 5, 1])
    scene = build_scene(VIALS['index_matched'] | {'medium': medium}, {}, CENTER, size, res, 
                        {'type': sensor} | ({'majorant': 0.5} if sensor == 'ratio' else {}))
    patterns = np.random.default_rng(5).random((7, 1, 50))
    params = mi.traverse(scene)
    params['projector.active_data'] = mi.Float(np.float32(patterns.ravel()))
    params.update()
    integrator = mi.load_dict({'type': 'volumeintegrator', 'regular_sampling': False, 'print_time': 1., 'max_depth': 64,
                               'rr_depth': 64})
    dose = mi.render(scene, params, integrator=integrator, spp=2048).numpy()[0, ..., 0]
    # The rays are spread over the pixels
    expected = reference(VIALS['index_matched'] | {'medium': MEDIUM}, patterns, size=size, res=res, samples=100)
    assert error(dose, expected[0]) < 5e-3


@pytest.mark.parametrize("variant", VARIANTS)
def test_surface_aware(variant):
    mi.set_variant(variant)
    # A box with the size of 6 x 8 x 2 voxels
    size, res = np.array([8., 8., 2.]), (16, 16, 4)
    box = {'type': 'cube', 'to_world': mi.ScalarTransform4f().scale([1.5, 2., 0.5]), 'bsdf': {'type': 'null'}}
    patterns = np.random.default_rng(6).random((7, 40, 40), dtype=np.float32)
    projector = {'type': 'collimated', 'patterns': mi.TensorXf(patterns), 'pixel_size': 0.21, 'motion': 'circular',
                 'distance': 20.}

    def simulate_target(surface_aware):
        scene = mi.load_dict({
            'type': 'scene',
            'projector': projector,
            'sensor': {
                'type': 'dda',
                'to_world': mi.ScalarTransform4f().scale(list(size)),
                'film': {'type': 'vfilm', 'resx': 16, 'resy': 16, 'resz': 4, 'surface_aware': surface_aware},
            },
            'target': box,
        } | geometries['cylindrical'](VIALS['cylindrical']).to_dict())
        integrator = mi.load_dict({'type': 'volumeintegrator', 'regular_sampling': True, 'print_time': 1., 'max_depth': 16,
                                   'rr_depth': 16})
        return mi.render(scene, integrator=integrator, spp=1).numpy()
    dose, dose_split = simulate_target(False)[..., 0], simulate_target(True)
    inside = np.zeros((4, 16, 16), dtype=bool)
    inside[1:3, 4:12, 5:11] = True
    assert error(dose_split[..., 0], dose * inside) < 1e-4
    assert error(dose_split[..., 1], dose * ~inside) < 1e-4


def scaled(values, factor):
    """Use another unit for all lengths of a vial or a projector"""
    lengths = ('r', 'w', 'height', 'distance', 'pixel_size', 'focus_distance', 'aperture_radius')
    values = {key: value * factor if key.startswith(lengths) and not key.startswith('res') else value for key, value in values.items()}
    if 'medium' in values:
        values['medium'] = values['medium'] | {'extinction': values['medium']['extinction'] / factor}
    return values


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("factor", [1e-3, 0.1, 10., 1e3])
@pytest.mark.parametrize("vial", VIALS)
def test_units(variant, factor, vial):
    """The unit of the lengths is arbitrary: the result is the same in meters and micrometers"""
    mi.set_variant(variant)
    rng = np.random.default_rng(8)
    patterns, weights = rng.random((7, 1, 50)), rng.random(RES[::-1])
    projectors = {integrator: {} for integrator in INTEGRATORS} | {'lens': {'type': 'lens', 'aperture_radius': 1e-6, 'focus_distance': 20.}}
    for name, projector in projectors.items():
        integrator = 'volumeintegrator' if name == 'lens' else name
        expected = reference(vial, patterns, projector) / factor
        config = VIALS[vial] | {'height': 100. if vial == 'square' else 40.}
        scene = build_scene(scaled(config, factor), scaled(PROJECTOR | projector, factor), CENTER * factor, SIZE * factor)
        assert error(simulate(scene, patterns, integrator), expected) < limit(vial)
        assert np.isclose(np.sum(patterns * backproject(scene, weights, integrator)), np.sum(expected * weights), rtol=1e-3)


CYLINDRICAL, SQUARE, DOUBLE = [VIALS[name] for name in ('cylindrical', 'square', 'double_cylindrical')]


def with_medium(vial, **medium):
    return vial | {'medium': vial['medium'] | medium}


# Every size 10x smaller and 10x larger: (vial, changes of the projector and the sensor, largest error)
SIZES = {
    'thick wall': (CYLINDRICAL | {'r_ext': 16.}, {}, 1e-4),
    'thin wall': (CYLINDRICAL | {'r_ext': 5.1}, {}, 1e-4),
    'very thin wall': (CYLINDRICAL | {'r_ext': 5.001}, {}, 1e-4),
    'thick square wall': (SQUARE | {'w_ext': 17.}, {}, 1e-3),
    'thin square wall': (SQUARE | {'w_ext': 7.002}, {}, 1e-3),
    'small vial': (CYLINDRICAL | {'r_int': 0.5, 'r_ext': 0.6}, {}, 1e-4),
    'large vial': (CYLINDRICAL | {'r_int': 50., 'r_ext': 60.}, {'projector': {'distance': 200.}}, 2e-4),
    'small square vial': (SQUARE | {'w_int': 0.7, 'w_ext': 0.8}, {}, 2e-3),
    'large square vial': (SQUARE | {'w_int': 70., 'w_ext': 80.}, {'projector': {'distance': 200.}}, 1e-3),
    'low vial': (CYLINDRICAL | {'height': 0.5}, {}, 1e-4),
    'low square vial': (SQUARE | {'height': 0.5}, {}, 1e-4),
    'thin capillary': (DOUBLE | {'r_ext_inner': 0.14, 'r_int_inner': 0.1}, {}, 1e-4),
    'narrow gap': (DOUBLE | {'r_ext_inner': 4.5, 'r_int_inner': 4.4}, {}, 2e-4),
    'small pixels': (CYLINDRICAL, {'projector': {'pixel_size': 0.017}}, 1e-4),
    'large pixels': (CYLINDRICAL, {'projector': {'pixel_size': 1.7}}, 5e-4),
    'large pixels, square vial': (SQUARE, {'projector': {'pixel_size': 1.7}}, 2e-3),
    'small voxels': (CYLINDRICAL, {'size': SIZE * [0.1, 0.1, 1]}, 3e-4),
    'large voxels': (CYLINDRICAL, {'size': SIZE * [10, 10, 1]}, 1e-4),
    'one voxel': (CYLINDRICAL, {'res': (1, 1, 1), 'size': SIZE * [10, 10, 1]}, 1e-5),
    'narrow voxels': (CYLINDRICAL, {'size': SIZE * [1, 0.1, 1]}, 5e-4),
    'thin slice': (CYLINDRICAL, {'size': SIZE * [1, 1, 0.01]}, 1e-4),
    'thick slice': (CYLINDRICAL, {'size': SIZE * [1, 1, 100]}, 1e-4),
    'projector at the vial': (CYLINDRICAL, {'projector': {'distance': 6.001}}, 1e-4),
    'projector far away': (CYLINDRICAL, {'projector': {'distance': 2000.}}, 2e-4),
    'low absorption': (with_medium(CYLINDRICAL, extinction=1e-5), {}, 1e-4),
    'high absorption': (with_medium(CYLINDRICAL, extinction=10.), {}, 1e-3),
    'index matching bath': (CYLINDRICAL | {'ior_surrounding': 1.48}, {}, 5e-4),
    'bath with a higher index': (CYLINDRICAL | {'ior_surrounding': 1.7}, {}, 2e-4),
    'square vial in a bath': (SQUARE | {'ior_surrounding': 1.7}, {}, 1e-3),
    'high index': (CYLINDRICAL | {'ior': 3.}, {}, 1e-4),
    # The outer rays do not reach the resin
    'total reflection': (with_medium(CYLINDRICAL, ior=1.05), {}, 3e-4),
    'total reflection, square vial': (with_medium(SQUARE, ior=1.05), {}, 1e-3),
    'total reflection, air inside': (DOUBLE | {'ior_inside_inner': 1.}, {}, 1e-4),
}


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("name", SIZES)
def test_sizes(variant, name):
    mi.set_variant(variant)
    vial, options, largest = SIZES[name]
    projector, size, res = options.get('projector', {}), options.get('size', SIZE), options.get('res', RES)
    rng = np.random.default_rng(9)
    patterns, weights = rng.random((7, 1, 50)), rng.random(res[::-1])
    expected = reference(vial, patterns, projector, size=size, res=res)
    assert expected.sum() > 0
    scene = build_scene(vial, projector, size=size, res=res)
    for integrator in INTEGRATORS:
        dose = simulate(scene, patterns, integrator)
        assert error(dose, expected) < largest, integrator
        assert np.isclose(np.sum(patterns * backproject(scene, weights, integrator)), np.sum(dose * weights), rtol=1e-5), integrator


def write_ply(filename, triangles):
    with open(filename, 'w') as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {3 * len(triangles)}\nproperty float x\nproperty float y\nproperty float z\n"
                f"element face {len(triangles)}\nproperty list uchar int vertex_indices\nend_header\n")
        np.savetxt(f, triangles.reshape(-1, 3), '%.9g')
        np.savetxt(f, np.insert(np.arange(3 * len(triangles)).reshape(-1, 3), 0, 3, axis=1), '%d')
    return str(filename)


def rotate(triangles, angle):
    c, s = np.cos(angle), np.sin(angle)
    return triangles @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


# A rotated plate through the whole vial, a small box, and a thin rod
OBSTACLES = [rotate(simulation.box([1., 0.6, 30.], (1.5, 0.3, 0.)), 0.3), simulation.box([0.7, 0.7, 0.5], (-1.3, -1., 0.2)),
             simulation.box([0.2, 0.3, 30.], (0.1, -2., 0.))]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("vial", VIALS)
@pytest.mark.parametrize("obstacles", [[0], [1], [0, 1, 2]])
def test_shadows(variant, vial, obstacles, tmp_path):
    """Occlusions absorb all the light which hits them"""
    mi.set_variant(variant)
    rng = np.random.default_rng(10)
    grid = {'size': SIZE * [1, 1, 3.4], 'res': (23, 20, 5)}
    patterns, weights = rng.random((7, 3, 50)), rng.random((5, 20, 23))
    occlusions = [{'filename': write_ply(tmp_path / f'{i}.ply', OBSTACLES[i])} for i in obstacles]
    scene = build_scene(VIALS[vial] | {'occlusions': occlusions}, {'resy': 3}, **grid)
    expected = reference(vial, patterns, obstacles=[(simulation.Mesh(OBSTACLES[i]), None, None, True, False) for i in obstacles], **grid)
    # They are clearly visible
    assert error(reference(vial, patterns, **grid), expected) > 0.05
    dose = simulate(scene, patterns)
    assert error(dose, expected) < limit(vial)
    assert np.isclose(np.sum(patterns * backproject(scene, weights)), np.sum(dose * weights), rtol=1e-5)
    with pytest.raises(Exception):
        simulate(scene, patterns, 'fastvolumeintegrator')


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("vial", VIALS)
@pytest.mark.parametrize("ior", [1., 1.6])
def test_transparent_object(variant, vial, ior, tmp_path):
    """An object made of glass, or a hole filled with air, refracts the light. The fast mode supports this as well."""
    mi.set_variant(variant)
    patterns = np.random.default_rng(11).random((7, 1, 50))
    n = MEDIUM['ior'] if vial != 'index_matched' else 1.48
    occlusion = {'filename': write_ply(tmp_path / 'object.ply', OBSTACLES[0]), 'bsdf': {'type': 'dielectric', 'int_ior': ior, 'ext_ior': n}}
    scene = build_scene(VIALS[vial] | {'occlusions': [occlusion]})
    expected = reference(vial, patterns, obstacles=[(simulation.Mesh(OBSTACLES[0]), n, ior, True, False)])
    assert error(reference(vial, patterns), expected) > 0.05
    for integrator in INTEGRATORS:
        assert error(simulate(scene, patterns, integrator), expected) < limit(vial)


def simulate_random(scene, patterns, spp, seed=0, **options):
    params = mi.traverse(scene)
    params['projector.active_data'] = mi.Float(np.float32(patterns.ravel()))
    params.update()
    integrator = mi.load_dict({'type': 'volumeintegrator', 'print_time': 1., 'max_depth': 40, 'rr_depth': 40} | options)
    return mi.render(scene, params, integrator=integrator, spp=spp, seed=seed).numpy()[..., 0].astype(np.float64)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("projector", ['telecentric', 'lens'])
@pytest.mark.parametrize("vial", VIALS)
@pytest.mark.parametrize("aperture", [0.1, 5., 15.])
def test_aperture(variant, projector, vial, aperture):
    """From an almost collimated beam to a cone with an angle of 34 degrees to its axis"""
    mi.set_variant(variant)
    patterns = np.zeros((3, 9, 9))
    patterns[0, 4, 4], patterns[1, 2, 6], patterns[2, 7, 1] = 1., 0.5, 0.7
    # The focus is not at the axis of rotation
    options = {'type': projector, 'n_patterns': 3, 'resx': 9, 'resy': 9, 'pixel_size': 0.4, 'aperture_radius': aperture, 'focus_distance': 22.}
    grid = {'size': np.array([8., 7.6, 6.]), 'res': (5, 4, 4)}
    expected = reference(vial, patterns, options, samples=4000, **grid)
    dose = simulate_random(build_scene(VIALS[vial], options, **grid), patterns, 2**17)
    assert error(dose, expected) < 0.015
    assert np.isclose(dose.sum(), expected.sum(), rtol=3e-3)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("vial", VIALS)
def test_reflections(variant, vial, tmp_path):
    """With `transmission_only` = false, the light which is reflected inside of the vial is not lost"""
    mi.set_variant(variant)
    patterns = np.random.default_rng(12).random((3, 1, 20))
    options, grid = {'n_patterns': 3, 'resx': 20, 'pixel_size': 0.4}, {'size': np.array([8.1, 7.7, 0.4]), 'res': (4, 3, 1)}
    config = with_medium(VIALS[vial], ior=1.2) | {'occlusions': [{'filename': write_ply(tmp_path / 'black.ply', OBSTACLES[0])}]}
    obstacles = [(simulation.Mesh(OBSTACLES[0]), None, None, True, False)]
    expected = reference(config, patterns, options, samples=300, obstacles=obstacles, reflections=True, **grid)
    dose = simulate_random(build_scene(config, options, **grid), patterns, 2**17, transmission_only=False)
    assert error(dose, expected) < 2.5e-3
    if vial != 'index_matched':
        # It is a small, but clear difference
        assert error(reference(config, patterns, options, samples=300, obstacles=obstacles, **grid), expected) > 5e-3


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("position, width", [(1.5, 2.), (0., 12.)])
def test_target_outside_of_resin(variant, position, width, tmp_path):
    """The target does not change the light, even if a part of it is within an object made of glass, or outside of the vial"""
    mi.set_variant(variant)
    patterns = np.random.default_rng(13).random((7, 1, 50))
    occlusion = {'filename': write_ply(tmp_path / 'object.ply', OBSTACLES[0]), 'bsdf': {'type': 'dielectric', 'int_ior': 1.6, 'ext_ior': 1.48}}
    film = {'type': 'vfilm', 'resx': RES[0], 'resy': RES[1], 'resz': 1, 'surface_aware': True}
    vial = geometries['cylindrical'](CYLINDRICAL | {'occlusions': [occlusion]})
    scene = mi.load_dict({
        'type': 'scene',
        'projector': PROJECTOR,
        'sensor': {'type': 'dda', 'to_world': mi.ScalarTransform4f().translate(list(CENTER)).scale(list(SIZE)), 'film': film},
        'target': {'type': 'cube', 'to_world': mi.ScalarTransform4f().translate([position, 0.1, 0.]).scale(width / 2), 'bsdf': {'type': 'null'}},
    } | vial.to_dict())
    params = mi.traverse(scene)
    params['projector.active_data'] = mi.Float(np.float32(patterns.ravel()))
    params.update()
    integrator = mi.load_dict({'type': 'volumeintegrator', 'regular_sampling': True, 'print_time': 1., 'max_depth': 16, 'rr_depth': 16})
    dose = mi.render(scene, params, integrator=integrator, spp=1).numpy().astype(np.float64)
    volume = scene.sensors()[0].compute_volume(scene).numpy()
    # Both channels are the average dose of the part of the voxel inside and outside of the target
    total = (dose * volume).sum(axis=-1) / np.prod(SIZE / RES)
    assert error(total, reference('cylindrical', patterns, obstacles=[(simulation.Mesh(OBSTACLES[0]), 1.48, 1.6, True, False)])) < 1e-3
