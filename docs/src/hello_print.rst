.. _hello_print:

Hello Print - First steps
=========================

In this tutorial we optimize the patterns for a 3D Benchy, which is a standard test model in 3D printing. You need three things: Dr.TVAM, a mesh of the object, and a
short file ``config.json`` which describes your print.

.. _hello_print_install:

Installation
---------------
First, install a Python environment (Python, Anaconda, uv, ...), and then the latest version of Dr.TVAM:

.. code-block:: bash

    pip install drtvam

Or the development version from GitHub:

.. code-block:: bash

    pip install git+https://github.com/rgl-epfl/drtvam

**Which hardware?** We recommend an NVIDIA GPU. Something like an RTX 2060, 3060, 4060 or better is sufficient for the first steps. A CPU also works, but it is much
slower. Depending on the target, the resolution and the scattering, an optimization takes seconds to hours on a GPU, and minutes to days on a CPU.

Configuration file
---------------------
Create a new folder with the :download:`3D Benchy <resources/benchy.ply>` and this file ``config.json`` (:download:`download <resources/example_config.json>`):

.. code-block:: json

    {
        "target": {
            "filename": "benchy.ply",
            "size": 4
        },
        "vial": {
            "r_int": 7,
            "r_ext": 8,
            "medium": {
                "ior": 1.4849,
                "extinction": 0.054
            }
        },
        "projector": {
            "pixel_size": 0.02
        }
    }

All lengths are in mm. These are the values which Dr.TVAM cannot know:

.. image:: resources/drawings/cylindrical.svg
  :width: 420

- ``target``: the 3D model, and the length of its longest side. The boat is scaled such that it is 4 mm long, and it is in the center of the vial.
- ``vial``: a round glass vial with an inner radius of 7 mm and an outer radius of 8 mm, so the glass has a thickness of 1 mm.
- ``medium``: the resin in the vial. It has a refractive index (``ior``) of 1.4849, and an extinction coefficient of 0.054 1/mm. It describes how fast the light gets
  weaker in the resin.
- ``projector``: each pixel has a size of 0.02 mm at the vial.

**Everything else has a default:**

- The glass of the vial has a refractive index of 1.5 (``ior`` of the ``vial``, not to be confused with the ``ior`` of the ``medium``). See :ref:`recipe_vial_ior` for other
  materials. The vial is surrounded by air (``ior_surrounding`` is 1).
- The resin absorbs light without scattering (``albedo`` is 0).
- The projector is ``collimated``, which means that it emits parallel rays. It shows 400 patterns with 400 x 400 pixels during one rotation, so the image is 8 mm x 8 mm.
  For other projectors, see :ref:`config_projector`.
- The ``sensor`` is the grid of voxels in which the dose is calculated. A voxel is as large as a pixel, and the volume is 10% larger than the boat.
- The ``loss`` defines the goal of the optimization: the voxels of the object should receive a dose between ``tu`` = 0.95 and 1. All others should stay below
  ``tl`` = 0.8.
- The optimization has 25 steps (``n_steps``), and uses the :ref:`fast mode <fast_mode>`.

.. image:: resources/drawings/collimated.svg
  :width: 480

See :ref:`config_recipes` to change this for your setup.

Optimization
---------------
Run this command in a terminal (Anaconda terminal, PowerShell, or any other where the Python environment is activated):

.. code-block:: bash

    drtvam config.json

Or on an Apple Silicon GPU, or on the CPU (not recommended):

.. code-block:: bash

    drtvam --backend=metal config.json
    drtvam --backend=llvm config.json

On an NVIDIA RTX 3060, it takes about 5 seconds. The first run is slower, because the code for the GPU has to be compiled:

.. code-block:: none

    Automatic size of 'sensor': 114 x 176 x 220 voxels, 2.28 x 3.52 x 4.4
    Using the fast mode.
    Searching the pixels which see the target ...
    10.2 of 64 million pixels see the target (16%). All others are disabled (filter_radon).
    Optimizing patterns...
    100%|██████████████████████████████| 25/25 [00:01<00:00, 16.98it/s, loss=[0.73702455]]
    Rendering final state...
    Pattern efficiency ρ: 4.81% (only the pixels which see the target)
    Total efficiency η:   0.77% (all pixels of the DMD)
    Finding threshold for best IoU ...
    100%|██████████████████████████████| 100/100 [00:00<00:00, 626.08it/s]
    Best IoU: 1.0000
    Best threshold: 0.840404
    Saving files...
    100%|██████████████████████████████| 406/406 [00:00<00:00, 1251.48it/s]
    All files have been written to /home/user/first_print

- **IoU** (intersection over union) compares the printed object with the target. 1 is a perfect print.
- **Best threshold:** the resin has to become solid at this dose to reach this IoU.
- **Pattern efficiency ρ:** how bright the pixels are which see the object, compared to the brightest one. A higher value means a shorter print.
- **Total efficiency η:** the same for all pixels of the DMD, also the dark ones around the object. See :ref:`efficiency`.

If there is a warning, see :ref:`common_mistakes`.

Is the result good?
----------------------
Open ``histogram.png``. It shows how many voxels receive which dose, inside of the object (blue) and outside of it (orange). There should be a gap between both:

.. image:: resources/hello_histogram.png
  :width: 600

If the resin becomes solid at a dose between 0.84 and 0.92, exactly the voxels of the object are printed. This works well for acrylates, for example. The IoU of 1 is the
same information in one number.

Next, look at the dose in 3D. We recommend the viewer `tev <https://github.com/Tom94/tev/>`_ for all ``.exr`` files. This is ``final.exr``. Each small square is one
horizontal slice of the volume:

.. image:: resources/tev_final.png
  :width: 600

With a zoom, one can see that the boat receives a dose above 0.9, and the volume around it less than 0.8:

.. image:: resources/tev_final_zoomed.png
  :width: 600

The patterns look like this. There is a gamma correction to enhance low values:

.. image:: resources/tev_patterns.png
  :width: 600

These screenshots were made with a cube as sensor and with 100 patterns, so your slices are smaller.

Output files
---------------
All files are in the same folder as the configuration file. Use ``-Doutput=another_folder`` to change it.

.. list-table::
    :widths: 35 65
    :header-rows: 1

    * - File
      - Content
    * - ``patterns.npz``, ``patterns_normalized_uint8.npz``
      - The optimized patterns for the projector, as NumPy arrays (angle, y, x). The second one is scaled to 0 ... 255.
    * - ``patterns/0000.exr``, ``0001.exr``, ...
      - The same patterns as images
    * - ``final.exr``, ``final.npy``
      - The simulated dose, a measure of the energy which is absorbed in each voxel. In Python, the order of the axes is (z, y, x).
    * - ``target.exr``, ``target.npy``
      - The voxels of the target. This is what we want to get if we apply the threshold to the dose.
    * - ``histogram.png``, ``histogram.pdf``
      - The histogram from above, with both :ref:`efficiencies <efficiency>`, the IoU, and the :ref:`target dose <energy_dose_estimation>`
    * - ``output_metrics.json``
      - The numbers of the histogram and some more
    * - ``opt_config.json``
      - The configuration including the defaults. Keep it to repeat the optimization.
    * - ``loss.npy``, ``timing.npy``
      - Loss, and time of the calculations on the GPU (ms), for each step

To load the patterns in Python:

.. code-block:: python

    import numpy as np
    patterns = np.load("patterns.npz")["patterns"]  # shape (400, 400, 400)

Next steps
----------
- :ref:`config_recipes`: use your own object, vial, resin and projector.
- :ref:`real_world_examples`: how to measure the values of a real resin, vial and projector.
- :ref:`performance_tips`: what to do for large prints.
