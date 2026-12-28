.. _tutorials:

Tutorials
=========

Dr.TVAM can be used with the command line tool ``drtvam``, or with its Python API.

Using command line tool ``drtvam``
----------------------------------
Start with the first two, all others are independent of each other.

.. list-table::
    :widths: 35 65
    :header-rows: 1

    * - Tutorial
      - Content
    * - :doc:`hello_print`
      - Your first optimization, and how to read the results
    * - :doc:`real_world_example`
      - A real print: prepare the resin, measure the vial, characterize the projector, and choose the parameters
    * - :doc:`config_recipes`
      - Short recipes for other vials, resins, projectors and objects
    * - :doc:`performance_tips`
      - The fast mode, and what to do if it cannot be used
    * - :doc:`energy_dose_estimation`
      - Calculate the energy dose in J/cm³ from the patterns
    * - :doc:`sparsity_optimization`
      - Reduce the printing time with more efficient patterns
    * - :doc:`oxygen_inhibition`
      - Consider inhibition, diffusion, and an oxygen gradient (the Pandoro effect)
    * - :doc:`projector_calibration`
      - Find the parameters of a telecentric or lens projector, and check them with traced rays
    * - :doc:`forward_projection`
      - Simulate existing patterns under other conditions

Low-level Python tutorial
-------------------------
Dr.TVAM provides a set of abstractions that can be used and extended to fit a wide variety of TVAM printing setups. Two notebooks show how to use them, for advanced users who
want to write their own optimization:

.. list-table::
    :widths: 35 65
    :header-rows: 1

    * - Notebook
      - Content
    * - :doc:`tuts/01 - Rendering`
      - Create a scene, and simulate the dose
    * - :doc:`tuts/02 - Optimizing`
      - Write your own optimization

A configuration file can also be used in Python. The dictionary has the same entries, and the same defaults:

.. code-block:: python

    import mitsuba as mi
    import drtvam
    from drtvam.optimize import optimize

    mi.set_variant("cuda_ad_mono")

    dose = optimize({
        "target": {"filename": "benchy.ply", "size": 4},
        "vial": {"r_int": 7, "r_ext": 8, "medium": {"ior": 1.4849, "extinction": 0.054}},
        "projector": {"pixel_size": 0.02},
        "output": "results"
    })

This is the high-level function behind the command line tool, so you often do not need the low-level interface.

The :ref:`documentation of the plugins <plugin_doc>` describes all classes.
