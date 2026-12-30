"""The option `psf_analysis`, which simulates the light of single pixels"""
import numpy as np
import pytest

import drtvam
import mitsuba as mi
import reference as simulation
from drtvam.optimize import optimize

LENS = {'aperture_radius': 2., 'focus_distance': 20., 'distance': 20.}
SENSOR = {'scalex': 8., 'scaley': 8., 'scalez': 1.6, 'film': {'resx': 16, 'resy': 16, 'resz': 8}}
CONFIG = {
    'target': {'filename': 'tests/files/box_hole.ply', 'size': 4.},
    'vial': {'type': 'cylindrical', 'r_int': 7., 'r_ext': 8., 'medium': {'ior': 1.48, 'extinction': 0.1}},
    'projector': {'pixel_size': 0.15, 'n_patterns': 40, 'resx': 48, 'resy': 10},
    'sensor': SENSOR,
}
# The first and the last pixel, a value which is not an integer, and a pixel which is there twice
PIXELS = [(0, 0, 0, 1000), (47, 9, 39, 1000), (30, 3, 7, 0.5), (10, 6, 12, 2), (30, 3, 7, 0.25), (24, 5, 20, 300)]


def entries(pixels):
    return [dict(zip(('x', 'y', 'index_pattern', 'intensity'), pixel)) for pixel in pixels]


@pytest.mark.parametrize("variant", ['cuda_ad_mono', 'llvm_ad_mono'])
@pytest.mark.parametrize("projector", ['collimated', 'telecentric', 'lens'])
@pytest.mark.parametrize("pixels", [PIXELS, PIXELS[2:3]])
def test_psf_analysis(variant, projector, pixels, tmp_path, capsys):
    mi.set_variant(variant)
    options = CONFIG['projector'] | {'type': projector} | (LENS if projector != 'collimated' else {})
    dose = np.array(optimize(CONFIG | {'projector': options, 'psf_analysis': entries(pixels), 'output': str(tmp_path)}))[..., 0]
    # The size of the pixel is relevant, so this must not use a single ray
    assert "'psf_analysis'" in capsys.readouterr().out

    patterns = np.zeros((40, 10, 48))
    for x, y, pattern, intensity in pixels:
        patterns[pattern, y, x] += intensity
    grid = (0, 0, 0), (8., 8., 1.6), (16, 16, 8)
    expected = simulation.simulate(CONFIG['vial'], {'distance': 20.} | options, patterns, *grid, samples=5000)
    assert np.linalg.norm(dose - expected) < 0.03 * np.linalg.norm(expected)
    assert np.isclose(dose.sum(), expected.sum(), rtol=1e-2)

    assert np.allclose(np.load(tmp_path / 'patterns.npz')['patterns'], patterns)
    assert np.array_equal(np.load(tmp_path / 'final.npy')[..., 0], dose)
    assert (tmp_path / 'final.exr').exists()


@pytest.mark.parametrize("pixels, message", [
    ([], "at least one pixel"),
    ({'x': 1}, "has to be a list"),
    ([{'x': 1, 'y': 1}], "'psf_analysis\\[0\\]' is not complete. Please add 'index_pattern' and 'intensity'"),
    (entries([(1, 1, 0, 1), (48, 1, 0, 1)]), "'psf_analysis\\[1\\].x' = 48 is not possible. It has to be an integer from 0 to 47"),
    (entries([(1, 10, 0, 1)]), "y' = 10 .* from 0 to 9"),
    (entries([(1, 1, 40, 1)]), "index_pattern' = 40 .* from 0 to 39"),
    (entries([(-1, 1, 0, 1)]), "x' = -1 "),
    (entries([(1.5, 1, 0, 1)]), "x' = 1.5 "),
])
def test_wrong_pixels(pixels, message, tmp_path):
    mi.set_variant('llvm_ad_mono')
    with pytest.raises(ValueError, match=message):
        optimize(CONFIG | {'psf_analysis': pixels, 'output': str(tmp_path)})


def test_number_of_rays(tmp_path, capsys):
    """Many rays by default, but the user can choose a lower number, or the fast mode"""
    mi.set_variant('llvm_ad_mono')
    doses = [np.array(optimize(CONFIG | {'psf_analysis': entries(PIXELS), 'output': str(tmp_path)} | options))
             for options in ({}, {'spp_ref': 8}, {'fast_mode': True})]
    errors = [np.linalg.norm(dose - doses[0]) / np.linalg.norm(doses[0]) for dose in doses]
    assert 0.01 < errors[1] and 0 < errors[2]
    assert np.allclose([dose.sum() for dose in doses], doses[0].sum(), rtol=0.05)
