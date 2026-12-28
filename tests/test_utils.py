import mitsuba as mi
mi.set_variant('cuda_ad_mono', 'cuda_ad_rgb')
import drjit as dr
import numpy as np
import pytest
from drtvam.utils import iou_loss, save_npz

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
