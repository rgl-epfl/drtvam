Dr.TVAM
=======

`Dr.TVAM <https://github.com/rgl-epfl/drtvam>`_ calculates the light patterns for `Tomographic Volumetric Additive Manufacturing (TVAM) <https://www.youtube.com/watch?v=w6weg4noMIY>`_:
3D printing in a rotating vial, in under a minute. It simulates the physical light transport with the `Mitsuba 3 <https://github.com/mitsuba-renderer/mitsuba3>`_ renderer, and optimizes the
patterns on the GPU with differentiable (inverse) rendering.

To our knowledge, it is currently the :ref:`fastest <performance_comparison>` and most feature-rich framework for TVAM. If you miss a feature, or if another implementation is faster, please
`open an issue <https://github.com/rgl-epfl/drtvam/issues/new>`_.

.. important::

   Dr.TVAM is strictly for academic, non-commercial use. See the :ref:`license <license>`.

Quickstart
----------

**1. Install** it with ``pip``:

.. code-block:: bash

    pip install drtvam

**2. Describe your print** in a file ``config.json``. Lengths are in mm, and the extinction is in 1/mm. The :download:`benchy.ply <resources/benchy.ply>` has to be in the
same folder:

.. code-block:: json

    {
        "target": {"filename": "benchy.ply", "size": 4},
        "vial": {
            "r_int": 7,
            "r_ext": 8,
            "medium": {"ior": 1.4849, "extinction": 0.054}
        },
        "projector": {"pixel_size": 0.02}
    }

**3. Run** the optimization:

.. code-block:: bash

    drtvam config.json

Everything else has a default. For example, the vial is made of glass with a refractive index of 1.5 (``"ior"`` in ``"vial"``).
After about 5 seconds on an NVIDIA RTX 3060, ``patterns.npz`` contains the patterns for the projector, and ``final.exr`` the simulated dose. The
:ref:`first print <hello_print>` explains all steps and results.

What do you want to do?
-----------------------

.. list-table::
    :widths: 50 50
    :header-rows: 1

    * - I want to ...
      - Page
    * - optimize my first patterns
      - :ref:`hello_print`
    * - use my own vial, resin, projector or object
      - :ref:`config_recipes`
    * - look up an option of the configuration file
      - :ref:`basic_usage`
    * - make it faster, or use less memory
      - :ref:`performance_tips`
    * - understand a warning, or find out why a print fails
      - :ref:`common_mistakes`
    * - see all steps of a real print, from the resin to the patterns
      - :ref:`real_world_examples`
    * - reduce the printing time
      - :ref:`sparsity_tips`
    * - consider oxygen inhibition and diffusion
      - :ref:`oxygen_inhibition`
    * - write my own optimization in Python
      - :ref:`tutorials`

What is supported?
------------------

* Printing in scattering media.
* Printing with arbitrary container geometry (round, square, ...), or occluding objects (e.g. overprinting), with correct handling of the light transport.
* Printing with a variety of projection models (collimated, telecentric, lens), and an arbitrary container motion with the Python API.
* Optimizing patterns for TVAM with our surface-aware discretization.
* Oxygen inhibition and diffusion during the print, see :ref:`oxygen_inhibition`.
* High performance, see :ref:`performance_tips`.

Installation
------------

We recommend installing Dr.TVAM directly with ``pip``:

.. code-block:: bash

    pip install drtvam

Or the current development version:

.. code-block:: bash

    pip install git+https://github.com/rgl-epfl/drtvam

Alternatively, you can clone the repository and install it manually:

.. code-block:: bash

    git clone --recursive https://github.com/rgl-epfl/drtvam.git
    pip install ./drtvam

Requirements
^^^^^^^^^^^^

- ``Python >= 3.9``
- An NVIDIA GPU with driver version ``>= 495.89``
- Alternatively, an Apple Silicon GPU: ``drtvam --backend=metal config.json``
- Alternatively, the CPU with ``LLVM >= 11.1``: ``drtvam --backend=llvm config.json``. The performance is significantly lower than on the GPU.

Documentation of other versions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

This is the documentation of Dr.TVAM |release|. Use the menu in the bottom right corner to select another version. ``latest`` is the development version, and
``stable`` the last release. ``pip show drtvam`` prints the version which you use.

License
-------
Dr.TVAM is strictly for academic use. It is free for this purpose, but it must not be used under any circumstances for commercial purposes. Publications have to contain
the sentence "This work is built on Dr.TVAM". See the :ref:`license page <license>` for a summary and the full text.

Citation
--------

When using Dr.TVAM in academic projects, please cite the associated publications:

.. code-block:: bibtex

    @article{nicolet2024inverse,
        author = {Nicolet, Baptiste and Wechsler, Felix and Madrid-Wolff, Jorge and Moser, Christophe and Jakob, Wenzel},
        title = {Inverse Rendering for Tomographic Volumetric Additive Manufacturing},
        journal = {Transactions on Graphics (Proceedings of SIGGRAPH Asia)},
        volume = {43},
        number = {6},
        year = {2024},
        month = {12},
        doi = {10.1145/3687924}
    }

    @article{wechsler_overprinting_TVAM,
        author = {Wechsler, Felix and Sgarminato, Viola and Rizzo, Riccardo and Nicolet, Baptiste and Jakob, Wenzel and Moser, Christophe},
        title = {Overprinting with tomographic volumetric additive manufacturing},
        journal = {Nature Communications},
        volume = {17},
        year = {2026},
        month = {6},
        doi = {10.1038/s41467-026-73477-3}
    }

See :ref:`references` for all publications with Dr.TVAM, and the repositories with their configuration files.

.. toctree::
    :maxdepth: 1
    :hidden:
    :numbered: 3
    :caption: 1. Getting started

    hello_print
    config_recipes
    basic_usage
    performance_tips
    common_mistakes

.. toctree::
    :maxdepth: 1
    :hidden:
    :numbered: 3
    :caption: 2. Guides

    tutorials
    real_world_example
    energy_dose_estimation
    sparsity_optimization
    oxygen_inhibition
    projector_calibration
    forward_projection

.. toctree::
    :maxdepth: 1
    :hidden:
    :numbered: 1
    :caption: 3. Low-level Python tutorial

    tuts/01 - Rendering
    tuts/02 - Optimizing

.. toctree::
    :maxdepth: 1
    :hidden:
    :numbered: 2
    :caption: 4. Reference

    plugin_doc
    plugin_reference/container
    plugin_reference/projector
    plugin_reference/sensor
    plugin_reference/integrator
    plugin_reference/loss
    plugin_reference/optimizer

.. toctree::
    :maxdepth: 1
    :hidden:
    :numbered: 1
    :caption: 5. About

    references
    license
    release_notes
    release

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
