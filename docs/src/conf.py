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
import os
import re
#import sys
#sys.path.insert(0, os.path.abspath('../../src/'))

if not os.path.exists('tuts/'):
    os.symlink('../../tutorials/', 'tuts', target_is_directory=True)

# -- Project information -----------------------------------------------------

project = 'drtvam'
copyright = '2024, Baptiste Nicolet, Felix Wechsler'
author = 'Baptiste Nicolet, Felix Wechsler'

# The full version, including alpha/beta/rc tags
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../pyproject.toml')) as f:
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
html_static_path = ['_static']
