import mitsuba as mi
import pytest

from drtvam.loss import *

def test_l2():
    # Binary mask and sum reduction
    target = mi.TensorXf([1,1,0,0], shape=(2,2,1))
    loss_fn = L2Loss({'reduction': 'sum'})

    pred = mi.TensorXf([1,2,3,4], shape=(2,2,1))
    dr.enable_grad(pred)
    loss = loss_fn(pred, target, 0 * target)
    assert loss == 26

    dr.backward(loss)
    assert dr.all(pred.grad.array == mi.Float([0,2,6,8]))

    # Binary mask and mean reduction
    loss_fn = L2Loss({'reduction': 'mean'})

    pred = mi.TensorXf([1,2,3,4], shape=(2,2,1))
    dr.enable_grad(pred)
    loss = loss_fn(pred, target, 0 * target)
    assert loss == 6.5

    dr.backward(loss)
    assert dr.all(pred.grad.array == mi.Float([0,0.5,1.5,2]))

    # Greyscale mask and sum reduction
    loss_fn = L2Loss({'reduction': 'sum'})
    target = mi.TensorXf([0.2, 0.8, 0.5, 0.], shape=(2,2,1))
    pred = mi.TensorXf([1., 1., 1., 1.], shape=(2,2,1))
    dr.enable_grad(pred)
    loss = loss_fn(pred, target, 0 * target)
    assert dr.allclose(loss,  0.8**2 + 0.2**2 + 0.5**2 + 1.)
    dr.backward(loss)
    assert dr.allclose(pred.grad.array, mi.Float([1.6, 0.4, 1., 2.]))


    # Surface-aware target and sum reduction
    target = mi.TensorXf([0.2, 0.8], shape=(1,1,2))
    pred = mi.TensorXf([0.4, 0.3], shape=(1,1,2))
    dr.enable_grad(pred)
    loss = loss_fn(pred, target, 0 * target)
    assert dr.allclose(loss, 0.2 * 0.6**2 + 0.8 * 0.3**2)
    dr.backward(loss)
    assert dr.allclose(pred.grad.array, mi.Float([-2*0.2*0.6, 2*0.8*0.3]))


@pytest.mark.parametrize("variant", ["cuda_ad_mono", "llvm_ad_mono"])
def test_thresholded(variant):
    mi.set_variant(variant)
    target = mi.TensorXf([1,1,0,0], shape=(2,2))
    loss_fn = ThresholdedLoss({'K': 2, 'tl': 0.9, 'tu': 0.95, 'reduction': 'sum'})

    pred = mi.TensorXf([0.5, 0.97, 0.92, 0.5], shape=(2,2,1))
    dr.enable_grad(pred)
    loss = loss_fn(pred, target, 0 * target)
    assert dr.allclose(loss, 0.45**2 + 0.02**2)
    dr.backward(loss)
    assert dr.allclose(pred.grad.array, mi.Float([-0.9, 0., 0.04, 0.]))

    loss_fn = ThresholdedLoss({'K': 2, 'tl': 0.9, 'tu': 0.95, 'reduction': 'mean'})

    pred = mi.TensorXf([0.5, 0.97, 0.92, 0.5], shape=(2,2,1))
    dr.enable_grad(pred)
    loss = loss_fn(pred, target, 0 * target)
    assert dr.allclose(loss, (0.45**2 + 0.02**2) / 4)
    dr.backward(loss)
    assert dr.allclose(pred.grad.array, mi.Float([-0.225, 0., 0.01, 0.]))

    loss_fn = ThresholdedLoss({'K': 1, 'tl': 0.9, 'tu': 0.95, 'reduction': 'sum'})

    pred = mi.TensorXf([0.5, 1.1, 0.92, 0.5], shape=(2,2,1))
    dr.enable_grad(pred)
    loss = loss_fn(pred, target, 0 * target)
    assert dr.allclose(loss, 0.57)
    dr.backward(loss)
    assert dr.allclose(pred.grad.array, mi.Float([-1, 1., 1., 0.]))

    loss_fn = ThresholdedLoss({'K': 2, 'tl': 0.4, 'tu': 0.95, 'reduction': 'sum'})

    pred = mi.TensorXf([0.5, 0.97, 0.92, 0.5], shape=(2,2,1))
    dr.enable_grad(pred)
    loss = loss_fn(pred, target, 0 * target)
    assert dr.allclose(loss, 0.45**2 + 0.52**2 + 0.1**2)
    dr.backward(loss)
    assert dr.allclose(pred.grad.array, mi.Float([-0.9, 0., 1.04, 0.2]))

    loss_fn = ThresholdedLoss({'K': 2, 'tl': 0.9, 'tu': 0.99, 'reduction': 'sum'})

    pred = mi.TensorXf([0.5, 0.97, 0.92, 0.5], shape=(2,2,1))
    dr.enable_grad(pred)
    loss = loss_fn(pred, target, 0 * target)
    assert dr.allclose(loss, 0.49**2 + 0.02**2 + 0.02**2)
    dr.backward(loss)
    assert dr.allclose(pred.grad.array, mi.Float([-0.98, -0.04, 0.04, 0.]))

    # Surface-aware target and sum reduction
    loss_fn = ThresholdedLoss({'K': 2, 'tl': 0.9, 'tu': 0.95, 'reduction': 'sum'})
    target = mi.TensorXf([0.2, 0.8, 2, 2], shape=(2,1,2))
    pred = mi.TensorXf([0.2, 0.1, 0.96, 0.92], shape=(2,1,2))
    dr.enable_grad(pred)
    loss = loss_fn(pred, target, 0 * target)
    assert dr.allclose(loss, 0.2 * 0.75**2 + 0.5 * 0.02**2)
    dr.backward(loss)
    assert dr.allclose(pred.grad.array, mi.Float([-2*0.2*0.75, 0., 0., 2*0.5*0.02]))


@pytest.mark.parametrize("variant", ["cuda_ad_mono", "llvm_ad_mono"])
def test_threshold_inhibitor(variant):
    mi.set_variant(variant)
    options = {'tp': 0.1, 'top': 0.5, 'tinhibitor': 0.2, 'weight_object': 2., 'weight_void': 3., 'weight_limit': 5.}
    target = mi.TensorXf([1, 1, 0, 0], shape=(2, 2, 1))
    polymerization = mi.TensorXf([0.05, 0.9, 0.3, 0.], shape=(2, 2, 1))
    inhibitor = mi.TensorXf([0.4, 0., 0.05, 0.6], shape=(2, 2, 1))
    # First voxel: not enough, second: too much, third: printed although it is outside, last: good
    expected = 2 * 0.45**2, 5 * 0.4**2, 3 * 0.45**2, 0.
    dr.enable_grad(polymerization, inhibitor)
    loss = losses['threshold_inhibitor'](options)(polymerization, target, 0 * target, inhibitor)
    assert dr.allclose(loss, sum(expected))
    dr.backward(loss)
    assert dr.allclose(polymerization.grad.array, mi.Float([-4 * 0.45, 10 * 0.4, 6 * 0.45, 0.]))
    assert dr.allclose(inhibitor.grad.array, mi.Float([4 * 0.45, 0., -6 * 0.45, 0.]))
    assert dr.allclose(losses['threshold_inhibitor'](options | {'reduction': 'mean'})(polymerization, target, 0 * target, inhibitor), sum(expected) / 4)
    # The target can also have no channels
    assert dr.allclose(losses['threshold_inhibitor'](options)(polymerization, target[..., 0], 0 * target, inhibitor), sum(expected))


def test_sparsity():
    mi.set_variant('cuda_ad_mono')
    target, patterns = mi.TensorXf([1, 0], shape=(1, 2, 1)), mi.Float([1., 2.])
    for name, extra in (('l2', ()), ('threshold', ()), ('threshold_inhibitor', (0 * target,))):
        with pytest.warns(UserWarning, match='discontinued'):
            loss = losses[name]({'weight_sparsity': 0.1, 'M': 2})
        value = loss(target, target, patterns, *extra)
        assert name == 'l2' or value.numpy() - losses[name]({})(target, target, patterns, *extra).numpy() == pytest.approx(0.5)


def test_errors():
    mi.set_variant('cuda_ad_mono')
    x = dr.ones(mi.TensorXf, (2, 2, 2, 1))
    for name, extra in (('l2', ()), ('threshold', ()), ('threshold_inhibitor', (x,))):
        with pytest.raises(ValueError, match='reduction'):
            losses[name]({'reduction': 'max'})
        with pytest.raises(ValueError, match='shapes do not match'):
            losses[name]({})(x, dr.ones(mi.TensorXf, (3, 2, 2, 1)), mi.Float(0), *extra)
        with pytest.raises(ValueError, match='invalid shape'):
            losses[name]({})(dr.ones(mi.TensorXf, (2, 2, 2, 3)), dr.ones(mi.TensorXf, (2, 2, 2, 3)), mi.Float(0), *extra)
    with pytest.raises(ValueError, match='must be smaller'):
        losses['threshold']({'tl': 0.9, 'tu': 0.8})
