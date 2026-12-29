import numpy as np
import pytest
import drtvam
import mitsuba as mi
import drjit as dr

from drtvam.checks import check_config, default_depth, scattering_events

KEY = 'projector.active_data'
SIGMA_T, ALBEDO = 'printing_medium.sigma_t.value.value', 'printing_medium.albedo.value.value'
VARIANTS = ["cuda_ad_mono", "llvm_ad_mono"]


def build_scene(sigma_s=10., sigma_a=0.1, g=0.95, sensor='dda', vial='cylindrical', projector='collimated', size=2., res=16, n_patterns=8,
                pixels=(16, 8), dark=False, radius=1.2, **options):
    medium = {'ior': 1.4, 'extinction': sigma_s + sigma_a, 'albedo': sigma_s / (sigma_s + sigma_a), 'phase': {'type': 'hg', 'g': g}}
    if vial == 'cylindrical':
        container = drtvam.geometry.CylindricalVial({'r_int': radius, 'r_ext': radius + .2, 'ior': 1.5, 'ior_surrounding': 1.4, 'medium': medium} | options)
    elif vial == 'square':
        container = drtvam.geometry.SquareVial({'w_int': 2 * radius, 'w_ext': 2 * radius + .4, 'ior': 1.5, 'ior_surrounding': 1.4, 'medium': medium} | options)
    else:
        container = drtvam.geometry.IndexMatchedVial({'r': radius, 'medium': medium} | options)
    patterns = np.zeros((n_patterns, pixels[1], pixels[0]), dtype=np.float32)
    patterns[:, 2:-2, 4:-3] = 1 + np.random.default_rng(0).random((n_patterns, pixels[1] - 4, pixels[0] - 7))
    if not dark:
        patterns += .1
    lens = {'aperture_radius': .1, 'focus_distance': 20.} if projector != 'collimated' else {}
    return mi.load_dict({
        'type': 'scene',
        'projector': {'type': projector, 'patterns': mi.TensorXf(patterns), 'pixel_size': 2. / pixels[0], 'motion': 'circular', 'distance': 20.} | lens,
        'sensor': {'type': sensor, 'to_world': mi.ScalarTransform4f().scale([size, size, size]),
                   'film': {'type': 'vfilm', 'resx': res, 'resy': res, 'resz': res}} | ({'majorant': 4 * (sigma_s + sigma_a)} if sensor == 'ratio' else {}),
    } | container.to_dict())


def integrator(**options):
    return mi.load_dict({'type': 'volumeintegrator', 'max_depth': 1000, 'rr_depth': 1000} | options)


def statistics(function, n=6):
    """Mean and its standard error for different seeds"""
    values = np.stack([np.atleast_1d(function(seed)).astype(np.float64) for seed in range(n)])
    return values.mean(0), values.std(0, ddof=1) / n**.5


def assert_same(a, b, tol=5.):
    (a, error_a), (b, error_b) = a, b
    assert np.all(np.abs(a - b) < tol * np.hypot(error_a, error_b) + 1e-4 * np.abs(a)), (a, b, error_a, error_b)


def coarse(volume):
    """Few numbers which still show where the light is"""
    v = volume.numpy().reshape(16, 16, 16)
    return v.reshape(2, 8, 4, 4, 4, 4).mean((1, 3, 5)).ravel()


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("sensor", ['dda', 'ratio', 'delta'])
def test_no_overflow(variant, sensor):
    """exp(sigma_t * path) and sigma_s^n do not fit into single precision for such rays"""
    mi.set_variant(variant)
    scene = build_scene(sigma_s=100., g=.99, sensor=sensor)
    params = mi.traverse(scene)
    dr.enable_grad(params[KEY], params[SIGMA_T])
    params.update()
    volume = mi.render(scene, params, integrator=integrator(), spp=1)
    dr.backward(dr.sum(volume.array))
    assert np.all(np.isfinite(volume.numpy())) and volume.numpy().sum() > 0
    gradient = params[KEY].grad.numpy()
    assert np.all(np.isfinite(gradient)) and gradient.max() > 0
    assert np.isfinite(params[SIGMA_T].grad.numpy()).all()


@pytest.mark.parametrize("variant", VARIANTS)
def test_energy(variant):
    """All of the light is absorbed in a large index matched vial, because almost nothing is scattered backwards"""
    mi.set_variant(variant)
    size = 24.
    scene = build_scene(sigma_s=3., sigma_a=1.5, g=.9999, vial='index_matched', radius=10., size=size)
    volume = mi.render(scene, integrator=integrator(), spp=1024 if 'cuda' in variant else 256).numpy()
    power = scene.emitters()[0].active_data.numpy().sum() * (2. / 16)**2
    assert volume.sum() * (size / 16)**3 == pytest.approx(power, rel=4e-3)


CASES = [{}, {'vial': 'square'}, {'vial': 'index_matched'}, {'projector': 'telecentric'}, {'projector': 'lens'}, {'sigma_s': 2., 'g': 0.}]


@pytest.mark.parametrize("variant", ["cuda_ad_mono"])
@pytest.mark.parametrize("case", CASES)
def test_same_dose(variant, case):
    """All sensors agree within the noise, also for the gradient of the patterns"""
    mi.set_variant(variant)
    results, gradients = [], []
    weights = mi.Float(np.random.default_rng(1).random(16**3).astype(np.float32))
    for sensor in ('dda', 'ratio', 'delta'):
        scene = build_scene(sensor=sensor, **case)
        params = mi.traverse(scene)
        method = integrator()
        results.append(statistics(lambda seed: coarse(mi.render(scene, integrator=method, spp=128, seed=seed))))
        dr.enable_grad(params[KEY])
        params.update()

        def gradient(seed):
            dr.set_grad(params[KEY], 0.)
            dr.backward(dr.sum(mi.render(scene, params, integrator=method, spp=1, spp_grad=128, seed=seed).array * weights))
            return params[KEY].grad.numpy().reshape(8, 2, 4, 4, 4).mean((2, 4)).ravel()

        gradients.append(statistics(gradient))
    assert results[0][0].min() > 0 and gradients[0][0].min() > 0
    for other in (1, 2):
        assert_same(results[0], results[other], 6)
        assert_same(gradients[0], gradients[other], 6)


@pytest.mark.parametrize("variant", ["cuda_ad_mono"])
def test_forward_mode(variant):
    """Forward and backward mode lead to the same derivative, for the medium and for the patterns"""
    mi.set_variant(variant)
    for sigma_s in (4., 0.):
        for sensor in ('dda', 'ratio') + (('delta',) if sigma_s > 0 else ()):
            for key in (SIGMA_T, ALBEDO, KEY) if sigma_s > 0 else (SIGMA_T, KEY):
                scene = build_scene(sigma_s=sigma_s, sigma_a=.3, g=.8, sensor=sensor)
                params = mi.traverse(scene)
                results = []
                for forward in (True, False):
                    dr.enable_grad(params[key])
                    dr.set_grad(params[key], 1. if forward else 0.)
                    params.update()
                    mean = dr.mean(mi.render(scene, params, integrator=integrator(), spp=1, spp_grad=16).array)
                    if forward:
                        results.append(dr.forward_to(mean).numpy().item())
                    else:
                        dr.backward(mean)
                        results.append(params[key].grad.numpy().sum())
                assert results[0] != 0 and results[0] == pytest.approx(results[1], rel=1e-4), (sigma_s, sensor, key)


@pytest.mark.parametrize("variant", ["cuda_ad_mono"])
def test_medium_gradient(variant):
    """The derivative with respect to the extinction agrees with finite differences"""
    mi.set_variant(variant)
    scene = build_scene(sigma_s=4., sigma_a=.3, g=.8)
    params = mi.traverse(scene)
    extinction = params[SIGMA_T].numpy().item()

    def total(value, seed):
        params[SIGMA_T] = value
        params.update()
        return mi.render(scene, integrator=integrator(), spp=1024, seed=seed).numpy().mean()

    eps = .4
    difference, error = statistics(lambda seed: (total(extinction + eps, seed) - total(extinction - eps, seed + 100)) / (2 * eps))
    params[SIGMA_T] = extinction
    dr.enable_grad(params[SIGMA_T])

    def derivative(seed):
        dr.set_grad(params[SIGMA_T], 0.)
        params.update()
        dr.backward(dr.mean(mi.render(scene, params, integrator=integrator(), spp=1, spp_grad=512, seed=seed).array))
        return params[SIGMA_T].grad.numpy()

    assert_same((difference, error + .02 * abs(difference)), statistics(derivative))


def test_delta_without_scattering():
    mi.set_variant('cuda_ad_mono')
    scene = build_scene(sigma_s=0., sensor='delta')
    with pytest.raises((ValueError, RuntimeError)) as error:
        integrator().render(scene, scene.sensors()[0], spp=1)
    assert 'purely absorptive' in str(error.value) + str(error.value.__cause__)


@pytest.mark.parametrize("sigma_s, g", [(20., .986), (20., .9), (8., 0.)])
def test_max_depth(sigma_s, g):
    """The default of max_depth is large enough, and there is a warning if the own value is too small"""
    mi.set_variant('cuda_ad_mono')
    scene = build_scene(sigma_s=sigma_s, g=g)
    medium = {'extinction': sigma_s + .1, 'albedo': sigma_s / (sigma_s + .1), 'phase': {'type': 'hg', 'g': g}}
    config = {'vial': {'type': 'cylindrical', 'medium': medium, 'r_int': 1.2, 'r_ext': 1.4, 'ior': 1.5}, 'projector': {'type': 'collimated'}, 'spp': 4}
    events = scattering_events(config, scene)
    assert events == pytest.approx(2.4 * sigma_s, rel=1e-3)
    total = lambda depth: mi.render(scene, integrator=integrator(max_depth=depth, rr_depth=8), spp=64).numpy().sum()
    exact = total(100000)
    assert total(default_depth(config, scene, 6)) == pytest.approx(exact, rel=1e-5)

    warnings = lambda **options: [m for m in check_config(config | options, scene) if 'too small for this resin' in m]
    assert not warnings() and not warnings(max_depth=-1) and not warnings(max_depth=1000)
    message, = warnings(max_depth=20)
    assert "'max_depth' = 20 is too small" in message and f'{events:.0f} times' in message
    assert "'max_depth' = 10 and 'max_depth_ref' = 16 are too small" in warnings(max_depth=10, max_depth_ref=16)[0]
    # Only little is missing without a warning
    lowest = next(d for d in range(1000) if not warnings(max_depth=d))
    assert .95 < total(lowest) / exact < 1
    config['vial']['medium'] = {'extinction': .1}
    assert default_depth(config, scene, 6) == 6 and not warnings(max_depth=3)


def simple_simulation(sigma_s, sigma_a, g, radius, height, n=200000, half_width=.5, half_height=.25, sensor=1.):
    """Independent and simple simulation of an index matched vial with parallel light from all angles: absorbed fraction in the sensor"""
    rng = np.random.default_rng(0)
    y = rng.uniform(-half_width, half_width, n)
    p = np.stack([np.sqrt(radius**2 - y**2), y, rng.uniform(-half_height, half_height, n)], 1)
    d = np.tile([-1., 0., 0.], (n, 1))
    angle = 2 * np.pi * rng.integers(0, 8, n) / 8
    c, s = np.cos(angle), np.sin(angle)
    p, d = (np.stack([v[:, 0] * c - v[:, 1] * s, v[:, 0] * s + v[:, 1] * c, v[:, 2]], 1) for v in (p, d))
    weight, absorbed = np.ones(n), 0.
    while len(weight) > 0:
        # Distance to the wall or the open ends, and to the next scattering event
        a, b, c = (d[:, :2]**2).sum(1) + 1e-15, (p[:, :2] * d[:, :2]).sum(1), (p[:, :2]**2).sum(1) - radius**2
        wall = np.maximum((-b + np.sqrt(np.maximum(b**2 - a * c, 0))) / a, 0)
        wall = np.minimum(wall, (height / 2 - p[:, 2] * np.sign(d[:, 2])) / np.maximum(np.abs(d[:, 2]), 1e-15))
        free = rng.exponential(1 / sigma_s, len(weight))
        t = np.minimum(wall, free)
        fraction = 1 - np.exp(-sigma_a * t)
        x = p - d * np.log(1 - rng.random(len(t)) * fraction)[:, None] / sigma_a
        absorbed += (weight * fraction)[np.all(np.abs(x) < sensor, axis=1)].sum()
        keep = (free < wall) & (weight > 1e-4)
        p, d, weight = (p + d * t[:, None])[keep], d[keep], (weight * (1 - fraction))[keep]
        # Henyey-Greenstein
        u, phi = rng.random((2, len(weight))) * [[1.], [2 * np.pi]]
        cos = 1 - 2 * u if g == 0 else (1 + g**2 - ((1 - g**2) / (1 - g + 2 * g * u))**2) / (2 * g)
        sin = np.sqrt(np.maximum(1 - cos**2, 0))
        e1 = np.cross(d, np.where(np.abs(d[:, :1]) < .9, [[1., 0., 0.]], [[0., 1., 0.]]))
        e1 /= np.linalg.norm(e1, axis=1)[:, None]
        d = (sin * np.cos(phi))[:, None] * e1 + (sin * np.sin(phi))[:, None] * np.cross(d, e1) + cos[:, None] * d
    return absorbed / n


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("height", [2.4, 40.])
@pytest.mark.parametrize("sigma_s, g", [(10., 0.), (10., .9)])
def test_open_vial(variant, height, sigma_s, g):
    """
    Cylinders are open at the top and the bottom. A ray which does not hit the wall is not lost, because it is scattered again before it
    leaves the resin. The result agrees with an independent simulation
    """
    mi.set_variant(variant)
    scene = build_scene(sigma_s=sigma_s, g=g, vial='index_matched', height=height, pixels=(16, 16))
    patterns = np.zeros((8, 16, 16), np.float32)
    patterns[:, 6:10, 4:12] = 1
    params = mi.traverse(scene)
    params[KEY] = mi.Float(patterns.ravel())
    params.update()
    volume = mi.render(scene, integrator=integrator(max_depth=3000), spp=2048).numpy()
    fraction = volume.sum() / 8**3 / (patterns.sum() / 8**2)
    assert fraction == pytest.approx(simple_simulation(sigma_s, .1, g, 1.2, height), rel=.012)
