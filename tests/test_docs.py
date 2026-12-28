"""Every complete configuration of the documentation has to work"""
import glob
import json
import os
import re
import shutil
import subprocess
import textwrap

import pytest

import drtvam
import mitsuba as mi
from drtvam.checks import check_config
from drtvam.config import complete_config
from drtvam.optimize import fast_mode_reasons, load_scene
from drtvam.options import unknown_options

BENCHY = os.path.abspath('docs/src/resources/benchy.ply')

# These figures and times were measured with a configuration which is not ideal, the text explains it
WARNINGS = {
    'performance_tips.rst-0': ["'transmission_only' = false with a low 'spp' = 8"],
    'real_world_example.rst-2': ["do not fit to the voxels", "not wide enough"],
}


def json_blocks(filename):
    with open(filename) as f:
        text = f.read()
    if filename.endswith('.md'):
        blocks = re.findall(r"```json\n(.*?)```", text, re.DOTALL)
    else:
        # All lines which are empty or indented
        blocks = [textwrap.dedent(b) for b in re.findall(r"\.\. code-block:: json\n((?:[ \t]*\n|[ \t]+\S.*\n)+)", text + "\n")]
    return [block.strip() for block in blocks]


FILES = ['README.md'] + sorted(glob.glob('docs/src/**/*.rst', recursive=True))
BLOCKS = [pytest.param(block, id=f"{os.path.basename(name)}-{i}") for name in FILES for i, block in enumerate(json_blocks(name))]
CONFIGS = [block for block in BLOCKS if block.values[0].startswith('{')] + \
    [pytest.param(open(name).read(), id=os.path.basename(name)) for name in sorted(glob.glob('docs/src/resources/*.json'))]


def test_found():
    assert len(CONFIGS) > 10 and len(BLOCKS) > 40


@pytest.mark.parametrize("text", BLOCKS)
def test_syntax(text):
    # Snippets are a part of a configuration
    config = json.loads(text if text.startswith('{') else f"{{{text}}}")
    # There is no option which does not exist
    assert unknown_options(config) == []


@pytest.mark.parametrize("text", CONFIGS)
def test_config(text, request):
    mi.set_variant('llvm_ad_mono')
    config = json.loads(text)
    assert 'target' in config, "Only complete configurations can start with a bracket"
    # The meshes are not in the repository
    config['target']['filename'] = BENCHY
    # The number of patterns is not important here
    config.setdefault('projector', {})['n_patterns'] = 2
    config = complete_config(config)
    scene = mi.load_dict(load_scene(config))

    config['fast_mode'] = not fast_mode_reasons(config, scene) if config.get('fast_mode') is None else config['fast_mode']
    if 'psf_analysis' not in config:
        messages = check_config(config, scene)
        expected = WARNINGS.get(request.node.callspec.id, [])
        assert len(messages) == len(expected) and all(b in a for a, b in zip(messages, expected)), messages


def test_minimal():
    """The first example is the same everywhere, and it uses the fast mode without any further options"""
    with open('docs/src/resources/example_config.json') as f:
        minimal = json.load(f)
    for name in ('README.md', 'docs/src/index.rst', 'docs/src/hello_print.rst', 'docs/src/basic_usage.rst'):
        assert json.loads(next(block for block in json_blocks(name) if block.startswith('{'))) == minimal, name

    mi.set_variant('llvm_ad_mono')
    minimal['target']['filename'] = BENCHY
    config = complete_config(minimal)
    assert fast_mode_reasons(config, mi.load_dict(load_scene(config))) == []
    # The size is mentioned in the documentation
    assert [config['sensor']['film'][key] for key in ('resx', 'resy', 'resz')] == [114, 176, 220]


def test_images():
    """All images and downloads exist, and git does not ignore them"""
    missing = []
    for name in FILES:
        with open(name) as f:
            text = f.read()
        for path in re.findall(r"(?:image|figure):: (\S+)|:download:`[^`]*<(\S+)>`", text):
            path = os.path.normpath(os.path.join(os.path.dirname(name), "".join(path)))
            if not path.startswith("http") and not os.path.exists(path):
                missing.append(f"{name}: {path}")
            if os.path.isdir('.git') and shutil.which('git') and not subprocess.run(['git', 'ls-files', path], capture_output=True).stdout:
                missing.append(f"{name}: {path} is not in git")
    assert missing == []
