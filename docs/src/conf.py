# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import glob
import os
import re
import shutil
#import sys
#sys.path.insert(0, os.path.abspath('../../src/'))

# Copy the notebooks of the submodule. A link does not work, because Sphinx 9 does not find their images then.
here = os.path.dirname(os.path.abspath(__file__))
notebooks = glob.glob(os.path.join(here, '../../tutorials/*.ipynb'))
if not notebooks:
    print("WARNING: The notebooks are missing. Run 'git submodule update --init' to download them.")
if os.path.islink(os.path.join(here, 'tuts')):
    os.unlink(os.path.join(here, 'tuts'))
os.makedirs(os.path.join(here, 'tuts'), exist_ok=True)
for notebook in notebooks:
    shutil.copy2(notebook, os.path.join(here, 'tuts'))

# -- Project information -----------------------------------------------------

project = 'drtvam'
copyright = '2024, Baptiste Nicolet, Felix Wechsler'
author = 'Baptiste Nicolet, Felix Wechsler'

# The full version, including alpha/beta/rc tags
with open(os.path.join(here, '../../pyproject.toml')) as f:
    release = version = re.search(r'^version = "(.*)"', f.read(), re.MULTILINE).group(1)

# The version is shown in the sidebar, because the docs of several versions are online
html_title = f'Dr.TVAM {release}'

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    'nbsphinx',
]

nbsphinx_execute = 'never'

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = []


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = 'furo'

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = []


# -- Numbers of the chapters -------------------------------------------------

# Sphinx starts again with 1 for each part of the menu in index.rst. Add the number of the part, such that "2.3" is the third page of the second part.
def number_parts(app, env):
    from docutils import nodes
    from sphinx import addnodes

    def pages(docname):
        yield docname
        for child in env.toctree_includes.get(docname, []):
            yield from pages(child)

    toctrees = list(env.get_doctree(env.config.root_doc).findall(addnodes.toctree))
    for part, toctree in enumerate(toctrees, 1):
        for docname in {name for file in toctree['includefiles'] for name in pages(file)}:
            # The number is empty for sections which are deeper than the depth of the toctree
            env.toc_secnumbers[docname] = {anchor: (part, *number) if number else number
                                           for anchor, number in env.toc_secnumbers.get(docname, {}).items()}
            for entry in [env.titles[docname], *env.tocs[docname].findall(nodes.reference)]:
                if entry.get('secnumber'):
                    entry['secnumber'] = (part, *entry['secnumber'])
    return []


def setup(app):
    # After the numbers of Sphinx, which have the default priority 500
    app.connect('env-get-updated', number_parts, priority=900)
