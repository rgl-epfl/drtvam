import numpy as np
import pytest
import drtvam
import mitsuba as mi
import drjit as dr

D_EXT, D_INT, RES, N_PAT = 16.77, 15.33, 32, 16


def build_scene(albedo=0.0, sigma_t=0.1, res=RES):
    rng = np.random.default_rng(1)
    p = rng.random((N_PAT, res, res)).astype(np.float32)
    p[p < 0.6] = 0.  # sparse: ~60 % of the pixels are off
    return mi.load_dict({
        'type': 'scene',
        'dmd': {'type': 'collimated', 'patterns': mi.TensorXf(p), 'pixel_size': D_EXT / res,
                'motion': 'circular', 'distance': 1.5 * D_EXT},
        'sensor': {'type': 'dda', 'to_world': mi.ScalarTransform4f().scale(D_EXT),
                   'film': {'type': 'vfilm', 'resx': res, 'resy': res, 'resz': res}},
        'vial_exterior': {'type': 'cylinder', 'p0': [0., 0., -10.], 'p1': [0., 0., 10.], 'radius': 0.5 * D_EXT,
                          'bsdf': {'type': 'dielectric', 'int_ior': 1.514}},
        'vial_interior': {'type': 'cylinder', 'p0': [0., 0., -10.], 'p1': [0., 0., 10.], 'radius': 0.5 * D_INT,
                          'bsdf': {'type': 'dielectric', 'ext_ior': 1.514, 'int_ior': 1.4849},
                          'interior': {'type': 'homogeneous', 'sigma_t': sigma_t, 'albedo': albedo,
                                       'phase': {'type': 'isotropic'}}},
    })


def integrator(**kw):
    return mi.load_dict({'type': 'volumeintegrator', 'transmission_only': True, 'max_depth': 16} | kw)


def render_with_grad(scene, params, integ, w):
    key = 'dmd.active_data'
    dr.enable_grad(params[key])
    params.update()
    vol = mi.render(scene, params, integrator=integ, spp=1, seed=0, seed_grad=1)
    dr.backward(dr.sum(vol.array * w))
    g = dr.grad(params[key]).numpy()
    dr.disable_grad(params[key])
    return vol.numpy(), g


@pytest.mark.parametrize("variant", ["cuda_ad_mono", "llvm_ad_mono"])
@pytest.mark.parametrize("active_subset", [False, True])
def test_slice_order_is_exact(variant, active_subset):
    """Slice order gives the same dose and gradients as pattern order, also when only
    a subset of the pixels is active (as after filter_radon)."""
    mi.set_variant(variant)
    scene = build_scene()
    params = mi.traverse(scene)
    if active_subset:
        keep = np.random.default_rng(3).random(N_PAT * RES * RES) < 0.5
        params['dmd.active_pixels'] = mi.UInt32(np.nonzero(keep)[0].astype(np.uint32))
        params['dmd.active_data'] = mi.Float(params['dmd.active_data'].numpy()[keep])
        params.update()
    p0 = mi.Float(params['dmd.active_data'])
    w = mi.Float(np.random.default_rng(2).random(RES ** 3).astype(np.float32))
    out = {}
    for order in ('pattern', 'slice'):
        params['dmd.active_data'] = mi.Float(p0)
        params.update()
        out[order] = render_with_grad(scene, params, integrator(regular_sampling=True, ray_order=order), w)
    (va, ga), (vb, gb) = out['pattern'], out['slice']
    assert va.max() > 0
    assert np.allclose(vb, va, rtol=1e-5, atol=1e-6 * va.max())
    assert np.allclose(gb, ga, rtol=1e-5, atol=1e-6 * np.abs(ga).max())


@pytest.mark.parametrize("variant", ["cuda_ad_mono", "llvm_ad_mono"])
def test_slice_order_permutation(variant):
    """The traced pixels are sorted by (row, pattern, column) and each one appears exactly once."""
    mi.set_variant(variant)
    scene = build_scene()
    proj, sensor = scene.emitters()[0], scene.sensors()[0]
    subset = integrator(ray_order='slice').sorted_pixels(proj, sensor).numpy()
    assert np.array_equal(np.sort(subset), np.arange(proj.active_size()))
    pixel = proj.active_pixels.numpy()[subset]
    n_pat, h, w = proj.size()
    key = ((pixel // w) % h * n_pat + pixel // (h * w)) * w + pixel % w
    assert np.all(np.diff(key) > 0)


@pytest.mark.parametrize("variant", ["cuda_ad_mono"])
def test_ray_order_auto(variant):
    mi.set_variant(variant)
    sensor = build_scene().sensors()[0]
    assert not integrator(ray_order='auto').use_slice_order(sensor)           # 128 KB volume
    assert integrator(ray_order='auto', ray_order_min_mb=0.01).use_slice_order(sensor)
    assert integrator(ray_order='slice').use_slice_order(sensor)
    assert not integrator(ray_order='pattern', ray_order_min_mb=0.).use_slice_order(sensor)
    with pytest.raises((ValueError, RuntimeError), match="ray_order"):
        integrator(ray_order='diagonal')


@pytest.mark.parametrize("variant", ["cuda_ad_mono", "llvm_ad_mono"])
def test_changed_pixels(variant):
    """The sorted pixels are stored, but not used any more if the active pixels change. The dose of the previous simulation does not remain"""
    mi.set_variant(variant)
    scene = build_scene()
    params = mi.traverse(scene)
    # On the CPU, `numpy()` is only a view of the memory, which is released if the array is replaced
    pixels, data = params['dmd.active_pixels'].numpy().copy(), params['dmd.active_data'].numpy().copy()
    tested = integrator(regular_sampling=True, ray_order='slice')
    for step in (1, 3, 7, 1):
        params['dmd.active_pixels'] = mi.UInt32(pixels[::step].copy())
        params['dmd.active_data'] = mi.Float(data[::step].copy())
        params.update()
        reference = mi.render(scene, params, integrator=integrator(regular_sampling=True, ray_order='pattern'), spp=1).numpy()
        assert reference.max() > 0
        assert np.allclose(mi.render(scene, params, integrator=tested, spp=1).numpy(), reference, rtol=1e-4, atol=1e-5 * reference.max())
    params['dmd.active_data'] = dr.zeros(mi.Float, len(pixels))
    params.update()
    assert np.all(mi.render(scene, params, integrator=tested, spp=1).numpy() == 0)
