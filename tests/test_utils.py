import mitsuba as mi
mi.set_variant('cuda_ad_mono', 'cuda_ad_rgb')
import drjit as dr
import numpy as np
import pytest
from drtvam.utils import (_power_of_ten, bhattacharyya_distance_coefficient, get_mesh_transform, reshape_grid, save_img,
                          wasserstein_distance_volumes)
from drtvam.utils import pattern_efficiencies, histogram, iou_loss, save_npz, save_vol

def test_iou():
    target = mi.TensorXf([1,1,0,0], shape=(2,2))

    pred = dr.ones(mi.TensorXf, shape=(2,2))
    assert dr.all(iou_loss(pred, target) == 0.5)

    pred = dr.zeros(mi.TensorXf, shape=(2,2))
    assert dr.all(iou_loss(pred, target) == 0.)

    pred = mi.TensorXf([1,0,0,0], shape=(2,2))
    assert dr.all(iou_loss(pred, target) == 0.5)

    pred = mi.TensorXf([1,1,1,0], shape=(2,2))
    assert dr.all(iou_loss(pred, target) == 2/3)

    pred = mi.TensorXf([0.6, 0.6, 0.6,0], shape=(2,2))
    assert dr.all(iou_loss(pred, target) == 0.)

    pred = mi.TensorXf([0.6, 0.6, 0.6,0], shape=(2,2))
    assert dr.all(iou_loss(pred, target, threshold=0.5) == 2/3)


def test_save_npz(tmp_path):
    array = np.random.default_rng(0).random((3, 4, 5), dtype=np.float32)
    save_npz(tmp_path / 'test.npz', patterns=array, integers=(array * 255).astype(np.uint8))
    file = np.load(tmp_path / 'test.npz')
    assert file.files == ['patterns', 'integers']
    assert file['patterns'].dtype == np.float32 and np.array_equal(file['patterns'], array)
    assert file['integers'].dtype == np.uint8 and np.array_equal(file['integers'], (array * 255).astype(np.uint8))


@pytest.mark.parametrize("variant", ['cuda_ad_mono', 'llvm_ad_mono'])
def test_histogram(variant):
    mi.set_variant(variant)
    edges = np.linspace(0, 1.2, 200)
    rng = np.random.default_rng(0)
    edges32 = edges.astype(np.float32)
    # Include values which are exactly at an edge, directly next to it, or outside of the range
    values = np.concatenate([rng.normal(0.6, 0.4, 10_000).astype(np.float32), edges32, np.nextafter(edges32[1:], np.float32(-1)),
                             np.nextafter(edges32, np.float32(2)), np.array([-1, -1e-30, 5, np.inf, -np.inf], dtype=np.float32)])
    active = rng.random(len(values)) > 0.3
    expected = np.histogram(values[active], edges)[0]
    assert np.array_equal(histogram(mi.Float(values), edges, mi.Bool(active)), expected)
    # Integers as edges have no rounding errors
    edges = np.arange(5.)
    values = np.array([0, 0.5, 1, 3, 4, 4, 4.5], dtype=np.float32)
    assert np.array_equal(histogram(mi.Float(values), edges, dr.ones(mi.Bool, 7)), [2, 1, 0, 3])
    assert np.array_equal(histogram(mi.Float(values), edges, dr.zeros(mi.Bool, 7)), [0, 0, 0, 0])


def test_power_of_ten():
    assert [_power_of_ten(10.**i, None) for i in (-1, 0, 5, 12)] == ["10⁻¹", "10⁰", "10⁵", "10¹²"]
    assert _power_of_ten(20., None) == ""


@pytest.mark.parametrize("shape", [(5, 6, 7), (5, 6, 7, 1), (5, 6, 7, 3)])
def test_save_vol(shape, tmp_path):
    vol = np.random.default_rng(0).random(shape, dtype=np.float32)
    save_vol(mi.TensorXf(vol), str(tmp_path / 'tensor.exr'))
    save_vol(vol, str(tmp_path / 'array.exr'))
    image = np.array(mi.Bitmap(str(tmp_path / 'tensor.exr')))
    assert np.array_equal(image, np.array(mi.Bitmap(str(tmp_path / 'array.exr'))))
    # The slices are arranged in a grid of 3 x 3
    image = image.reshape(18, 21, -1)
    assert np.array_equal(image[6:12, 7:14], vol.reshape(5, 6, 7, -1)[4]) and np.all(image[12:] == 0)


def test_pattern_efficiencies():
    patterns = np.zeros((2, 3, 4), dtype=np.float32)
    # The brightest pixel is 4. The pixel 23 does not see the target
    patterns.ravel()[[0, 1, 5, 23]] = [4, 2, 2, 1]
    pattern, total = pattern_efficiencies(patterns, np.array([0, 1, 5, 6], dtype=np.uint32))
    assert pattern == pytest.approx(8 / (4 * 4)) and total == pytest.approx(9 / (4 * 24))
    # Both are the same, if all pixels see the target
    pattern, total = pattern_efficiencies(patterns, np.arange(24))
    assert pattern == pytest.approx(total)
    assert pattern_efficiencies(patterns, np.array([], dtype=np.uint32))[0] == 0
    assert pattern_efficiencies(0 * patterns, np.arange(24)) == (0, 0)


def test_distances():
    """Distances between the distributions of the dose inside and outside of the target"""
    target = np.zeros((4, 5, 6), np.float32)
    target[1:3] = 1
    noise = np.random.default_rng(0).random(target.shape)
    separated = mi.TensorXf(np.where(target > 0, .9, .2).astype(np.float32))
    same = mi.TensorXf(noise.astype(np.float32))
    target = mi.TensorXf(target)
    assert wasserstein_distance_volumes(target, separated) == pytest.approx(.7, rel=1e-5)
    assert wasserstein_distance_volumes(target, same) < .1
    with np.errstate(divide='ignore'):
        distance, coefficient = bhattacharyya_distance_coefficient(target, separated)
    assert coefficient == 0 and distance == np.inf
    distance, coefficient = bhattacharyya_distance_coefficient(target, mi.TensorXf(np.full(target.shape, .5, np.float32)))
    assert coefficient == pytest.approx(1) and distance == pytest.approx(0, abs=1e-9)


def test_mesh_transform():
    """The largest side of the mesh gets the size, and its center is at the origin"""
    filename = 'tests/files/box_hole.ply'
    transform = get_mesh_transform(filename, mi.ScalarPoint3f(3), size=2.)
    box = mi.load_dict({'type': 'ply', 'filename': filename, 'to_world': transform}).bbox()
    assert np.max(np.array(box.extents())) == pytest.approx(2, rel=1e-5) and np.allclose(np.array(box.center()), 0, atol=1e-5)
    with pytest.raises(ValueError, match='larger than'):
        get_mesh_transform(filename, mi.ScalarPoint3f(1), size=2.)
    with pytest.raises(ValueError, match='Unsupported extension'):
        get_mesh_transform('mesh.stl', mi.ScalarPoint3f(1), size=2.)


def test_images(tmp_path):
    for shape in ((4, 5), (4, 5, 1), (4, 5, 3)):
        image = np.random.default_rng(0).random(shape).astype(np.float32)
        save_img(image, str(tmp_path / 'image.exr'))
        assert np.array_equal(np.array(mi.Bitmap(str(tmp_path / 'image.exr'))).reshape(shape), image)
    with pytest.raises(ValueError):
        save_img(np.zeros((2, 2, 2, 2), np.float32), str(tmp_path / 'image.exr'))
    with pytest.raises(ValueError):
        save_vol([1, 2], str(tmp_path / 'image.exr'))
    with pytest.raises(ValueError):
        reshape_grid(np.zeros((2, 2)))
