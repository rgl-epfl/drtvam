import mitsuba as mi
import drjit as dr
import pytest

import drtvam
from drtvam.convolution import make_drjit_conv
import numpy as np
import matplotlib.pyplot as plt

@pytest.mark.parametrize("variant", ["cuda_ad_mono", "llvm_ad_mono"])
def test_mitsuba_convolution(variant):
    mi.set_variant(variant)
    # Parameters
    spacing = 5e-3
    D = 10e-6
    dt = 10
    radius = 20
    size = 40   # 21

    # Build kernel
    conv = make_drjit_conv(spacing * 3, spacing * 1, spacing * 2, D, dt,
                           radiusz=radius, radiusy=radius, radiusx=radius)

    # Input: 3D array with a single 1 at the center
    arr = dr.reshape(mi.TensorXf(dr.zeros(mi.Float, size * size *  size)), (size, size, size, 1))
    arr[size//2, size//2, size//2] = 1.0
    r = arr

    # Convolve
    result = conv(r)
    result_np = (result)

    # plt.imshow(np.sum(result, axis=3)[:, :, size//2])
    # plt.colorbar()
    # plt.show()

    # Build expected kernel analytically (separable outer product)
    idy = mi.TensorXf(dr.arange(mi.Float, -radius, radius + 1) * spacing)[:-1]
    idx = mi.TensorXf(dr.arange(mi.Float, -radius, radius + 1) * spacing * 2)[:-1]
    idz = mi.TensorXf(dr.arange(mi.Float, -radius, radius + 1) * spacing * 3)[:-1]
    k1x = dr.exp(-(idx**2 / (4 * D * dt)))
    k1x /= dr.sum(k1x)
    k1y = dr.exp(-(idy**2 / (4 * D * dt)))
    k1y /= dr.sum(k1y)
    k1z = dr.exp(-(idz**2 / (4 * D * dt)))
    k1z /= dr.sum(k1z)

    print(k1z)
    kernel_3d = k1z[:, None, None, None] * k1y[None, :, None, None] * k1x[None, None, :, None]
    kernel_3d /= dr.sum(kernel_3d)

    # plt.imshow(np.sum(kernel_3d, axis=3)[:, :, size//2])
    # plt.colorbar()
    # plt.show()

    # Compare
    max_err = dr.max(dr.abs(result_np - kernel_3d))
    assert dr.abs(dr.sum(result) - 1.0) < 1e-6, "Convolution result is not normalized!"
    assert dr.abs(dr.sum(kernel_3d) - 1.0) < 1e-6, "Expected kernel is not normalized!"
    assert max_err < 1e-6, "Convolution result does not match expected kernel!"
    assert dr.allclose(result_np, kernel_3d, atol=1e-6), "Convolution result does not match expected kernel!"


@pytest.mark.parametrize("variant", ["cuda_ad_mono", "llvm_ad_mono"])
def test_convolution_against_scipy_fft(variant):
    mi.set_variant(variant)
    sfft = pytest.importorskip("scipy.fft")

    scalex, scaley, scalez = 1e-3, 1e-3, 1e-3
    resx, resy, resz = 90, 90, 90

    dx, dy, dz = scalex / resx, scaley / resy, scalez / resz
    delta_t = 1
    D = 1e-3
    filter_radius = 45

    z_ax = np.arange(resz, dtype=np.float32) * dz - scalez / 2
    x_ax = np.arange(resx, dtype=np.float32) * dx - scalex / 2
    y_ax = np.arange(resy, dtype=np.float32) * dy - scaley / 2
    Z, Y, X = np.meshgrid(z_ax, y_ax, x_ax, indexing='ij')

    limit  = 0.01e-3
    vol_np = ((np.abs(Z) <= limit) & (np.abs(Y) <= limit) & (np.abs(X) <= limit)).astype(np.float32)

    sigma = np.sqrt(2 * delta_t * D)
    kernel_3d  = np.exp(-(Z**2 + X**2 + Y**2) / (2 * sigma**2)).astype(np.float32)
    kernel_3d /= kernel_3d.sum()
    kernel_3d  = sfft.ifftshift(kernel_3d)

    def fft_convolve_3d(volume: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        vol_f = sfft.rfftn(volume, axes=(0, 1, 2))
        ker_f = sfft.rfftn(kernel, s=volume.shape, axes=(0, 1, 2))
        return sfft.irfftn(vol_f * ker_f, s=volume.shape, axes=(0, 1, 2))

    result_fft_np = fft_convolve_3d(vol_np, kernel_3d)

    vol_drjit = mi.TensorXf(vol_np)
    drjit_conv = make_drjit_conv(dz, dy, dx, D, delta_t, filter_radius, filter_radius, filter_radius, boundary='zero')
    result_drjit = drjit_conv(vol_drjit)
    result_drjit_np = result_drjit.numpy().reshape(resz, resy, resx)

    assert np.allclose(result_drjit_np, result_fft_np, atol=1e-6), "Convolution result does not match expected result from scipy fft!"


@pytest.mark.parametrize("variant", ["cuda_ad_mono", "llvm_ad_mono"])
# The last axis is much smaller than the kernel
@pytest.mark.parametrize("shape", [(40, 30, 20), (40, 30, 3)])
def test_closed_boundary(variant, shape):
    """Nothing passes the edges, like the exact solution of the diffusion equation in a box of glass"""
    mi.set_variant(variant)
    spacing, D, dt = 0.02, 9.6e-4, 1.
    radius = int(np.sqrt(6 * D * dt) / spacing * 3)
    conv = make_drjit_conv(spacing, spacing, spacing, D, dt, radius, radius, radius)

    uniform = conv(dr.ones(mi.TensorXf, (*shape, 1))).numpy()
    assert np.allclose(uniform, 1, atol=1e-5)

    volume = np.random.default_rng(0).random(shape)
    volume[:, :, 0] += 3
    expected = volume
    for axis, n in enumerate(shape):
        # Cosines are the solutions without any flux at the edges
        k = np.arange(n)
        cosines = np.cos(np.pi * k[:, None] * (np.arange(n) + 0.5) / n)
        cosines /= np.linalg.norm(cosines, axis=1, keepdims=True)
        matrix = cosines.T @ np.diag(np.exp(-D * dt * (np.pi * k / (n * spacing))**2)) @ cosines
        expected = np.moveaxis(np.tensordot(matrix, expected, axes=(1, axis)), 0, axis)
    result = conv(mi.TensorXf(volume[..., None].astype(np.float32))).numpy().squeeze()
    assert np.isclose(result.sum(), volume.sum(), rtol=1e-5)
    assert np.allclose(result, expected, atol=2e-3)


@pytest.mark.parametrize("variant", ["cuda_ad_mono", "llvm_ad_mono"])
@pytest.mark.parametrize("boundary", ["zero", "reflect"])
@pytest.mark.parametrize("size", [3, 20])
def test_convolution_gradient(variant, boundary, size):
    """The custom derivatives agree with the ones of Dr.Jit"""
    mi.set_variant(variant)
    spacing, D, dt, radius = 0.02, 9.6e-4, 1., 11
    rng = np.random.default_rng(0)
    volume, weight = [mi.TensorXf(rng.random((12, 8, size, 1)).astype(np.float32)) for _ in range(2)]
    conv = make_drjit_conv(spacing, spacing, spacing, D, dt, radius, radius, radius, boundary=boundary)

    kernel = np.exp(-(np.arange(-radius, radius + 1) * spacing)**2 / (4 * D * dt))
    kernel = [float(k) for k in kernel / kernel.sum()]

    def reference(r):
        for axis in range(3):
            r = dr.convolve(r, kernel, axis=axis, boundary=boundary)
        return r

    results = []
    for f in (conv, reference):
        x = mi.TensorXf(volume)
        dr.enable_grad(x)
        y = f(x)
        dr.backward(dr.sum(dr.square(y) * weight, axis=None))
        z = mi.TensorXf(volume)
        dr.enable_grad(z)
        dr.set_grad(z, weight)
        results.append([dr.detach(y).numpy(), x.grad.numpy(), dr.forward_to(f(z)).numpy()])
    for a, b in zip(*results):
        assert np.allclose(a, b, atol=1e-5)
