"""Models for the oxygen inhibition, which are applied to the absorbed dose"""
import json

import numpy as np
import pytest

import drtvam
import mitsuba as mi
import drjit as dr
from drtvam.optimize import optimize
from drtvam.physical_models import assemble_physical_forward_model

SHAPE = (6, 12, 14, 1)
VARIANTS = ["cuda_ad_mono", "llvm_ad_mono"]


def config(kind=None, **options):
    sensor = {'scalex': 1.4, 'scaley': 1.2, 'scalez': .6, 'film': {'resx': 14, 'resy': 12, 'resz': 6}}
    return {'sensor': sensor, 'print_time': 60.} | ({} if kind is None else {'physical_model': {'type': kind} | options})


def apply(dose, *args, **options):
    return [result.numpy().copy() for result in assemble_physical_forward_model(config(*args, **options))(mi.TensorXf(dose))]


@pytest.fixture
def dose():
    return 2.5 * np.random.default_rng(0).random(SHAPE).astype(np.float32)


@pytest.mark.parametrize("variant", VARIANTS)
def test_inhibitor(variant, dose, tmp_path):
    """The dose first consumes the inhibitor, the rest polymerizes the resin"""
    mi.set_variant(variant)
    polymerization, inhibitor = apply(dose, 'inhibitor')
    assert np.allclose(polymerization, np.maximum(dose - 1, 0), atol=1e-6) and np.allclose(inhibitor, np.maximum(1 - dose, 0), atol=1e-6)

    initial = np.random.default_rng(1).random(SHAPE).astype(np.float32)
    np.save(tmp_path / 'initial.npy', initial)
    polymerization, inhibitor = apply(dose, 'inhibitor', inhibitor_init=str(tmp_path / 'initial.npy'))
    assert np.allclose(polymerization, np.maximum(dose - initial, 0), atol=1e-6) and np.allclose(inhibitor, np.maximum(initial - dose, 0), atol=1e-6)

    result, = apply(dose)
    assert np.array_equal(result, dose)


@pytest.mark.parametrize("variant", VARIANTS)
def test_diffusion(variant, dose):
    mi.set_variant(variant)
    steps = {'number_time_steps': 5}
    # Without diffusion, only the total dose matters
    slow = apply(dose, 'inhibitor_diffusion', diffusion_coefficient=1e-9, **steps)
    for a, b in zip(slow, apply(dose, 'inhibitor')):
        assert np.allclose(a, b, atol=1e-5)

    polymerization, inhibitor = apply(dose, 'inhibitor_diffusion', diffusion_coefficient=1e-3, **steps)
    # Nothing leaves the volume, so the consumed inhibitor is the dose which does not polymerize
    assert np.sum(1 - inhibitor, dtype=float) == pytest.approx(np.sum(dose - polymerization, dtype=float), rel=1e-3)
    # The inhibitor is smoother, and diffuses to the bright voxels
    assert inhibitor.std() < .7 * slow[1].std() and polymerization.sum() < slow[0].sum()
    # A homogeneous dose is not affected by the diffusion
    polymerization, inhibitor = apply(np.full(SHAPE, 1.6, np.float32), 'inhibitor_diffusion', diffusion_coefficient=1e-3, **steps)
    assert np.allclose(polymerization, .6, atol=1e-3) and np.allclose(inhibitor, 0, atol=1e-3)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("model", [('inhibitor', {}), ('inhibitor_diffusion', {'diffusion_coefficient': 1e-3, 'number_time_steps': 4})])
def test_gradient(variant, model, dose):
    mi.set_variant(variant)
    function = assemble_physical_forward_model(config(model[0], **model[1]))
    rng = np.random.default_rng(2)
    weights, direction = [rng.random(SHAPE).astype(np.float32) for _ in range(2)], rng.standard_normal(SHAPE).astype(np.float32)
    # Stay away from the kink, where the inhibitor is just consumed
    dose = np.where(np.abs(dose - 1) < .1, 1.3, dose).astype(np.float32)
    loss = lambda x: sum(dr.sum(result.array * mi.Float(w.ravel())) for result, w in zip(function(x), weights))
    x = mi.TensorXf(dose)
    dr.enable_grad(x)
    dr.backward(loss(x))
    eps = 2e-3
    difference = (loss(mi.TensorXf(dose + eps * direction)).numpy() - loss(mi.TensorXf(dose - eps * direction)).numpy()) / (2 * eps)
    assert np.vdot(x.grad.numpy(), direction) == pytest.approx(difference.item(), rel=.03)


@pytest.mark.parametrize("model", [{'type': 'inhibitor'}, {'type': 'inhibitor_diffusion', 'diffusion_coefficient': 5e-4, 'number_time_steps': 5}])
@pytest.mark.parametrize("fast_mode", [True, False])
def test_optimize(model, fast_mode, tmp_path):
    """The object polymerizes, and there is inhibitor left around it"""
    mi.set_variant('cuda_ad_mono')
    result = optimize({
        'vial': {'type': 'cylindrical', 'r_int': 1.6, 'r_ext': 1.8, 'medium': {'ior': 1.45, 'extinction': .1}},
        'projector': {'type': 'collimated', 'n_patterns': 60, 'resx': 40, 'resy': 12, 'pixel_size': .06},
        'target': {'filename': 'tests/files/box_hole.ply', 'size': 1.6}, 'physical_model': model, 'print_time': 20.,
        'n_steps': 15, 'fast_mode': fast_mode, 'output': str(tmp_path)})
    assert np.isfinite(result.numpy()).all()
    target = np.load(tmp_path / 'target.npy') > .5
    polymerization, inhibitor = (np.load(tmp_path / f'final_{name}.npy') for name in ('polymerization', 'inhibitor'))
    assert polymerization.shape == target.shape and np.mean(polymerization[target] > .05) > .9 and np.mean(polymerization[~target] < .05) > .95
    assert np.median(inhibitor[~target]) > .1 and np.median(inhibitor[target]) < .1
    with open(tmp_path / 'output_metrics.json') as f:
        assert json.load(f)['iou'] > .85
    assert (tmp_path / 'histogram_polymerization.png').exists()
