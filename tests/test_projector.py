import numpy as np
import pytest

import drtvam
import mitsuba as mi
import drjit as dr
from drtvam.projector import load_patterns
from drtvam.utils import save_img

VARIANTS = ["cuda_ad_mono", "llvm_ad_mono"]
BASE = {'n_patterns': 4, 'resx': 20, 'resy': 10, 'pixel_size': 1., 'motion': 'circular', 'distance': 20.}
LENS = {'aperture_radius': 2., 'focus_distance': 20.}
TYPES = {'collimated': {}, 'telecentric': LENS, 'lens': LENS}


def projector(kind='collimated', **options):
    """`None` removes an option"""
    if 'patterns' in options:
        options = {'n_patterns': None, 'resx': None, 'resy': None} | options
    return mi.load_dict({'type': kind} | {k: v for k, v in (BASE | TYPES[kind] | options).items() if v is not None})


def rays(emitter, time, x, y, aperture=(.5, .5)):
    """Rays for the positions x and y in pixels"""
    x, y = np.broadcast_arrays(np.asarray(x, float), y)
    n = x.size
    ray, weight = emitter.sample_ray(mi.Float(np.full(n, time)), mi.Vector2f(0), mi.Vector2f(x.ravel() / emitter.res.x, y.ravel() / emitter.res.y),
                                     mi.Point2f(*aperture) + dr.zeros(mi.Point2f, n))
    return ray.o.numpy().T.copy(), ray.d.numpy().T.copy(), (weight + dr.zeros(mi.Float, n)).numpy().copy()


@pytest.mark.parametrize("variant", VARIANTS)
def test_crop(variant):
    """Only the pixels of the crop emit light"""
    mi.set_variant(variant)
    emitter = projector(cropx=4, cropy=3, crop_offset_x=8, crop_offset_y=2)
    pattern, row, column = np.unravel_index(emitter.active_pixels.numpy(), emitter.size())
    assert emitter.active_size() == 4 * 3 * 4
    assert set(pattern) == set(range(4)) and set(row) == {2, 3, 4} and set(column) == {8, 9, 10, 11}

    integrator = mi.load_dict({'type': 'volumeintegrator'})
    sampler, spp = integrator.prepare(emitter, 0, 128)
    ray, _, _ = integrator.sample_rays(None, emitter, sampler)
    first = np.repeat(pattern, spp) == 0
    y, z = ray.o.y.numpy()[first], ray.o.z.numpy()[first]
    assert -2 <= y.min() < -1.9 and 1.9 < y.max() <= 2 and 0 <= z.min() < .1 and 2.9 < z.max() <= 3

    for options in ({'cropx': 21}, {'cropx': 15, 'crop_offset_x': 6}):
        with pytest.raises((ValueError, RuntimeError)):
            projector(**options)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("kind", TYPES)
@pytest.mark.parametrize("clockwise", [False, True])
def test_geometry(variant, kind, clockwise):
    """The center of the image is on the axis, the first row is at the top, and columns are along the rotation"""
    mi.set_variant(variant)
    emitter = projector(kind, clockwise=clockwise)
    for time in (0., .125, .4):
        angle = 2 * np.pi * time * (-1 if clockwise else 1)
        axis, side = np.array([np.cos(angle), np.sin(angle), 0]), np.array([-np.sin(angle), np.cos(angle), 0])
        x, y = np.array([10., 13., 10., 2.]), np.array([5., 5., 1., 9.])
        o, d, _ = rays(emitter, time, x, y)
        # All types have the same image in the plane of the axis
        t = -(o @ axis) / (d @ axis)
        hit = o + t[:, None] * d
        assert np.allclose(hit @ side, x - 10, atol=2e-3) and np.allclose(hit[:, 2], 5 - y, atol=2e-3)
        # The central ray is parallel to the optical axis. The others too, except for the lens
        assert np.allclose(d[0], -axis, atol=1e-5)
        assert np.allclose(d, -axis, atol=1e-5) == (kind != 'lens')


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("kind", ['telecentric', 'lens'])
def test_aperture(variant, kind):
    """Rays through different positions of the aperture meet in the focus"""
    mi.set_variant(variant)
    emitter = projector(kind)
    points = []
    for aperture in ((.5, .5), (0., .5), (.9, .2)):
        o, d, _ = rays(emitter, 0., [4., 15.], [3., 8.], aperture)
        points.append(o - (o[:, :1] / d[:, :1]) * d)
        points[-1][:, 0] = 0
        directions = d if aperture == (.5, .5) else directions
    assert np.allclose(points[0], points[1], atol=2e-3) and np.allclose(points[0], points[2], atol=2e-3)
    assert not np.allclose(d, directions, atol=1e-2)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("kind", TYPES)
def test_power(variant, kind):
    """The power of a pixel is its value times its area"""
    mi.set_variant(variant)
    _, _, weight = rays(projector(kind, pixel_size=.5), 0., 5.5, 5.5)
    assert weight == pytest.approx(.25 * 4 * 20 * 10, rel=1e-5)


def test_fov():
    mi.set_variant('cuda_ad_mono')
    fov = np.rad2deg(2 * np.arctan(20 / 2 / 20))
    a, b = projector('lens'), projector('lens', pixel_size=None, fov=float(fov))
    assert float(np.array(b.pixel_size).ravel()[0]) == pytest.approx(1, rel=1e-5)
    assert np.allclose(rays(a, .1, 3., 2.)[1], rays(b, .1, 3., 2.)[1], atol=1e-6)
    for options in ({'fov': 10.}, {'pixel_size': None}):
        with pytest.raises((AssertionError, RuntimeError)):
            projector('lens', **options)


def test_unknown_motion():
    mi.set_variant('cuda_ad_mono')
    for options in ({'motion': 'linear'}, {'motion': None}):
        with pytest.raises((ValueError, RuntimeError)):
            projector(**options)


@pytest.mark.parametrize("variant", VARIANTS)
def test_load_patterns(variant, tmp_path):
    """Patterns can be loaded from all files which are written by an optimization"""
    mi.set_variant(variant)
    patterns = np.random.default_rng(0).random((3, 5, 7)).astype(np.float32)
    patterns[patterns < .5] = 0
    np.save(tmp_path / 'patterns.npy', patterns)
    np.savez(tmp_path / 'patterns.npz', patterns=patterns)
    (tmp_path / 'patterns').mkdir()
    for i, pattern in enumerate(patterns):
        save_img(pattern, str(tmp_path / 'patterns' / f'{i:04d}.exr'))
    for name in ('patterns.npy', 'patterns.npz', 'patterns'):
        assert np.array_equal(load_patterns(str(tmp_path / name)).numpy(), patterns), name

    for source in (str(tmp_path / 'patterns.npz'), mi.TensorXf(patterns)):
        emitter = projector(patterns=source)
        assert emitter.size() == (3, 5, 7) and np.array_equal(emitter.patterns().numpy(), patterns)
    # Without the dark pixels
    emitter = projector(patterns=mi.TensorXf(patterns), filter_nonzero=True)
    assert emitter.active_size() == np.count_nonzero(patterns) and np.array_equal(emitter.patterns().numpy(), patterns)
    # The disabled pixels are black
    assert np.array_equal(emitter.patterns_numpy(), patterns) and emitter.patterns_numpy().dtype == np.float32


def test_wrong_patterns(tmp_path):
    mi.set_variant('cuda_ad_mono')
    np.savez(tmp_path / 'two.npz', a=np.zeros((2, 2, 2)), b=np.zeros((2, 2, 2)))
    np.save(tmp_path / '2d.npy', np.zeros((2, 2)))
    (tmp_path / 'text.txt').write_text('')
    (tmp_path / 'empty').mkdir()
    (tmp_path / 'different').mkdir()
    save_img(np.zeros((4, 5), np.float32), str(tmp_path / 'different' / '0.exr'))
    save_img(np.zeros((4, 6), np.float32), str(tmp_path / 'different' / '1.exr'))
    for name, message in (('two.npz', 'single array'), ('2d.npy', '3D'), ('text.txt', 'Unsupported'), ('empty', 'No patterns'), ('different', 'different resolution')):
        with pytest.raises(ValueError, match=message):
            load_patterns(str(tmp_path / name))
    for patterns in (mi.TensorXf(np.zeros((2, 2), np.float32)), 3):
        with pytest.raises((ValueError, RuntimeError)):
            projector(patterns=patterns)


def test_wrong_options():
    """The messages contain the name of the plugin"""
    mi.set_variant('cuda_ad_mono')
    with pytest.raises((ValueError, RuntimeError), match=r"\[CollimatedProjector\] pixel_size must"):
        projector(pixel_size='1')
    with pytest.raises((ValueError, RuntimeError), match=r"\[TelecentricProjector\] pixel_size must"):
        projector('telecentric', pixel_size='1')
    with pytest.raises((ValueError, RuntimeError), match=r"\[CollimatedProjector\] With the specified crop offset"):
        projector(cropx=2, crop_offset_x=1000)
    with pytest.raises((ValueError, RuntimeError), match=r"\[CollimatedProjector\] motion must"):
        projector(motion=3)
    for kind in TYPES:
        assert 'Projector' in str(projector(kind))
