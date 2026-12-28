"""The notebooks in `tutorials` have to run with the current version"""
import json
import os
import shutil

import pytest

import drtvam
import drjit as dr
import mitsuba as mi

NOTEBOOKS = [os.path.abspath(os.path.join('tutorials', name)) for name in ('01 - Rendering.ipynb', '02 - Optimizing.ipynb')]


@pytest.mark.parametrize("filename", NOTEBOOKS, ids=os.path.basename)
def test_notebook(filename, tmp_path, monkeypatch, capsys):
    if not os.path.exists(filename):
        pytest.skip("The submodule 'tutorials' is not available")
    if not dr.has_backend(dr.JitBackend.CUDA):
        pytest.skip("Too slow on the CPU")
    plt = pytest.importorskip("matplotlib.pyplot")
    plt.switch_backend('Agg')
    mi.set_variant('cuda_ad_mono')

    shutil.copy('docs/src/resources/benchy.ply', tmp_path)
    monkeypatch.chdir(tmp_path)
    with open(filename) as f:
        cells = json.load(f)['cells']
    variables = {}
    for cell in cells:
        if cell['cell_type'] == 'code':
            exec(compile(''.join(cell['source']), os.path.basename(filename), 'exec'), variables)
    plt.close('all')

    if 'Optimizing' in filename:
        from drtvam.utils import iou_loss
        assert iou_loss(variables['vol_final'], variables['target'], threshold=0.88)[0] > 0.99
        assert (tmp_path / 'results' / 'final.exr').exists()
