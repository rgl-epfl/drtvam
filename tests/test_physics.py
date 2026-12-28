"""
Compare the simulation with analytic results, and with a small independent ray tracer in double precision.

Except for `test_scattering`, all scenes only absorb light, and there is no randomness.
"""
import numpy as np
import pytest

import drtvam
import mitsuba as mi
import drjit as dr
from drtvam.geometry import geometries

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
# (is round, radius or half width, refractive index outside, refractive index inside, medium outside, medium inside)
SURFACES = {
    'index_matched': [(True, 5., 1., 1., False, True)],
    'cylindrical': [(True, 6., 1., 1.54, False, False), (True, 5., 1.54, 1.48, False, True)],
    'square': [(False, 4., 1., 1.54, False, False), (False, 3.5, 1.54, 1.48, False, True)],
    'double_cylindrical': [(True, 6., 1., 1.54, False, False), (True, 5., 1.54, 1.48, False, True),
                           (True, 1.4, 1.48, 1.5, True, False), (True, 1., 1.5, 1.4, False, False)],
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


def pixel_ray(k, i, n_patterns, resx, pixel_size, lens=False):
    """The projector rotates around the z axis. Seen from the projector, the first column is on the left."""
    angle = 2 * np.pi * k / n_patterns
    direction = -np.array([np.cos(angle), np.sin(angle)])
    offset = pixel_position(i, resx, pixel_size) * np.array([direction[1], -direction[0]])
    if lens:
        # All rays start at the same point, and the pixels are focused at the center of the vial
        return -20 * direction, (offset + 20 * direction) / np.linalg.norm(offset + 20 * direction)
    return offset - 20 * direction, direction


def intersect(origin, direction, is_round, r):
    """Distance to the next intersection, and the normal"""
    if is_round:
        b, c = origin @ direction, origin @ origin - r**2
        if b**2 - c < 0:
            return np.inf, None
        candidates = [t for t in (-b - np.sqrt(b**2 - c), -b + np.sqrt(b**2 - c)) if t > 1e-9]
        t = min(candidates, default=np.inf)
        return t, (origin + t * direction) / r if t < np.inf else None
    best = np.inf, None
    for axis in range(2):
        for side in (-r, r):
            t = (side - origin[axis]) / direction[axis] if direction[axis] != 0 else np.inf
            if 1e-9 < t < best[0] and abs(origin[1 - axis] + t * direction[1 - axis]) <= r:
                best = t, np.eye(2)[axis] * np.sign(side)
    return best


def refract(direction, normal, n_out, n_in):
    """Snell's law. Returns the new direction, and the transmitted power of unpolarized light (Fresnel)"""
    cos_i = direction @ normal
    # The normal shows outwards
    n1, n2 = (n_out, n_in) if cos_i < 0 else (n_in, n_out)
    tangent = direction - cos_i * normal
    sin2 = (n1 / n2)**2 * (tangent @ tangent)
    if sin2 >= 1:
        return None, 0.
    cos_t, cos_i = np.sqrt(1 - sin2), abs(cos_i)
    r_s = (n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t)
    r_p = (n1 * cos_t - n2 * cos_i) / (n1 * cos_t + n2 * cos_i)
    return n1 / n2 * tangent + np.sign(direction @ normal) * cos_t * normal, 1 - (r_s**2 + r_p**2) / 2


def reference(vial, patterns, center=CENTER, size=SIZE, res=RES, pixel_size=PROJECTOR['pixel_size'], lens=False, offset=None):
    """
    Independent simulation of one layer of patterns with shape [n_patterns, resx].

    Mitsuba moves a ray slightly after each surface, so it does not hit the same surface again. `offset` does the same as the
    versions before 3.10, and it is enabled for them by default.
    """
    if offset is None:
        offset = OLD_OFFSET
    lower, voxel = (center - size / 2)[:2], (size / res)[:2]
    dose = np.zeros((res[1], res[0]))
    for (k, i), power in np.ndenumerate(patterns):
        origin, direction = pixel_ray(k, i, *patterns.shape, pixel_size, lens)
        in_medium = False
        while True:
            hits = [intersect(origin, direction, *surface[:2]) for surface in SURFACES[vial]]
            nearest = int(np.argmin([t for t, _ in hits]))
            t, normal = hits[nearest]
            if t == np.inf or power == 0:
                break
            if in_medium:
                # Split the segment at all grid lines. Each part belongs to the voxel at its center.
                lines = [(lower[a] + np.arange(res[a] + 1) * voxel[a] - origin[a]) / direction[a]
                         for a in range(2) if direction[a] != 0]
                distances = np.unique(np.clip(np.concatenate([[0, t], *lines]), 0, t))
                points = origin + (0.5 * (distances[1:] + distances[:-1]))[:, None] * direction
                x, y = np.floor((points - lower) / voxel).astype(int).T
                inside = (x >= 0) & (x < res[0]) & (y >= 0) & (y < res[1])
                np.add.at(dose, (y[inside], x[inside]), (-power * np.diff(np.exp(-SIGMA * distances)))[inside])
                power *= np.exp(-SIGMA * t)
            _, _, n_out, n_in, medium_out, medium_in = SURFACES[vial][nearest]
            in_medium = medium_in if direction @ normal < 0 else medium_out
            origin = origin + t * direction
            direction, transmitted = refract(direction, normal, n_out, n_in)
            power *= transmitted
            if direction is None:
                break
            if offset:
                origin += 1500 * 2.**-24 * (1 + np.abs(origin).max()) * np.sign(direction @ normal) * normal
    # Area of a pixel (which emits `patterns` per area), divided by the volume of a voxel
    return dose * PROJECTOR['pixel_size']**2 / np.prod(size / res)


# Before version 3.10, Mitsuba moves all rays by ~1e-4 mm. This is known, and included in the reference.
OLD_OFFSET = not hasattr(mi.SurfaceInteraction3f, 'p_err')


def limit(integrator, vial):
    if OLD_OFFSET:
        # In round vials, the fast integrator uses the mean path of all angles. But the offset depends on the angle.
        return 1e-5 if integrator == 'volumeintegrator' else 2e-4
    # The offset is much smaller now, except for meshes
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
    assert error(dose, reference(vial, patterns[:, 0])) < limit(integrator, vial)
    # The error of the offset itself is small
    assert error(dose, reference(vial, patterns[:, 0], offset=False)) < 2e-3


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("projector", ['telecentric', 'lens'])
@pytest.mark.parametrize("vial", VIALS)
def test_other_projectors(variant, projector, vial):
    mi.set_variant(variant)
    patterns = np.random.default_rng(7).random((7, 1, 50))
    # With a tiny aperture, there is one ray per pixel again
    scene = build_scene(VIALS[vial], {'type': projector, 'aperture_radius': 1e-6, 'focus_distance': 20.})
    assert error(simulate(scene, patterns)[0], reference(vial, patterns[:, 0], lens=projector == 'lens')) < limit('volumeintegrator', vial)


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
        assert error(dose[z], reference('cylindrical', patterns[:, 3 - z])) < limit(integrator, 'cylindrical')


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
    # The rays are spread over the pixels, so use narrow pixels as reference
    fine = np.repeat(patterns[:, 0], 5, axis=-1) / 5
    expected = reference('index_matched', fine, CENTER, size, res, pixel_size=0.17 / 5)
    assert error(dose, expected) < 5e-3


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
