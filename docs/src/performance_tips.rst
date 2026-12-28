.. _performance_tips:

Performance Tips
================

A few options decide whether an optimization takes minutes or seconds. Which ones you can use depends on your setup:

.. list-table::
    :widths: 45 55
    :header-rows: 1

    * - Your setup
      - Recommended options
    * - Collimated projector, no scattering
      - ``"fast_mode": true`` and ``"filter_radon": true``
    * - Lens or telecentric projector, no scattering
      - ``"filter_radon": true``, and the lowest ``spp`` with a good result
    * - Scattering resin
      - ``"filter_radon": true``, and a high ``spp``
    * - Reflections cannot be ignored
      - ``"transmission_only": false``, and ``"filter_radon": true``

Use an NVIDIA GPU if possible. Depending on the parameters, it is 10x-100x faster than the CPU. The GPU is the default, but you can also select the backend:

.. code-block:: bash

    # NVIDIA GPU (default)
    drtvam --backend=cuda path/to/config.json
    # CPU
    drtvam --backend=llvm path/to/config.json

Overview
--------
The following times are for the same benchy with 150 x 150 x 150 voxels, 300 patterns with 200 x 200 pixels, and 40 steps on an NVIDIA RTX 3060.
Each row adds one option to the previous one. The quality is the same for all of them (IoU of 1.0).

.. list-table::
    :widths: 40 20 20 20
    :header-rows: 1

    * - Options
      - Optimization
      - Speedup
      - Full command
    * - :ref:`Start <performance_start>` (``spp`` = 8)
      - 121 s
      - 1x
      - 126 s
    * - \+ :ref:`filter_radon <performance_filter_radon>`
      - 63 s
      - 1.9x
      - 67 s
    * - \+ :ref:`transmission_only <performance_transmission_only>`
      - 42 s
      - 2.9x
      - 46 s
    * - \+ :ref:`spp = 1 and regular_sampling <performance_spp>`
      - 6.7 s
      - 18x
      - 9 s
    * - \+ :ref:`fast_mode <fast_mode>`
      - **0.9 s**
      - **130x**
      - **3.5 s**

*Optimization* is the time of the calculations on the GPU. *Full command* is the time of ``drtvam --backend=cuda path/to/config.json``.
The rest is only a few seconds: the start of Python and Mitsuba, the preparation of each step on the CPU, the plots, and the export.
The first run is slower, because the GPU code is compiled once and then stored.

For larger prints, the optimization dominates. The benchy with 400 x 400 x 400 voxels, 400 patterns with 400 x 400 pixels, and 40 steps:

.. list-table::
    :widths: 40 20 20 20
    :header-rows: 1

    * - Vial
      - Without fast mode
      - With fast mode
      - Speedup
    * - ``cylindrical``
      - 174 s
      - **16 s**
      - 11x
    * - ``index_matched``
      - 185 s
      - **12 s**
      - 15x

Both columns use ``filter_radon``, ``transmission_only``, ``regular_sampling`` and ``spp`` = 1. The times without fast mode are from Dr.TVAM 0.9.0.

.. _performance_start:

Starting point
--------------
This is the configuration file of the first row. All the following sections only show what changes.

.. raw:: html

   <details>
   <summary><a>Show the full configuration</a></summary>

.. code-block:: json

    {
        "vial": {
            "type": "cylindrical",
            "r_int": 7.5,
            "r_ext": 8.0,
            "ior": 1.54,
            "medium": {
                "ior": 1.49,
                "phase": {"type": "rayleigh"},
                "extinction": 0.1,
                "albedo": 0.0
            }
        },
        "projector": {
            "type": "collimated",
            "n_patterns": 300,
            "resx": 200,
            "resy": 200,
            "pixel_size": 20e-3,
            "motion": "circular",
            "distance": 20
        },
        "sensor": {
            "type": "dda",
            "scalex": 3,
            "scaley": 3,
            "scalez": 3,
            "film": {
                "type": "vfilm",
                "resx": 150,
                "resy": 150,
                "resz": 150
            }
        },
        "target": {
            "filename": "benchy.ply",
            "size": 3.0
        },
        "loss": {
            "type": "threshold",
            "tl": 0.7,
            "tu": 0.9
        },
        "transmission_only": false,
        "regular_sampling": false,
        "filter_radon": false,
        "n_steps": 40,
        "spp": 8,
        "spp_ref": 8,
        "spp_grad": 8
    }

.. raw:: html

   </details>

The histogram of the dose, and one of the patterns. All patterns on this page are shown with a gamma correction of 0.5.

.. image:: resources/performance/histogram.png
  :width: 400

.. image:: resources/performance/normal.png
  :width: 200

.. _fast_mode:

Fast mode
---------
**When:** collimated projector and no scattering.

.. code-block:: json

    "fast_mode": true,
    "filter_radon": true

This is a specialized implementation for the most common setup. It sets ``spp``, ``spp_ref`` and ``spp_grad`` to 1, and enables
``regular_sampling`` and ``transmission_only``, so you do not need to specify any of them.

There is always exactly one ray per pixel. Hence, the pixels should have the same size as the voxels, or the voxels should be 2, 3, ... times larger.
Otherwise aliasing can occur, see :ref:`regular_sampling`.

.. image:: resources/performance/histogram_fast_mode.png
  :width: 400

.. image:: resources/performance/fast_mode.png
  :width: 200

**Requirements**

.. list-table::
    :widths: 20 80
    :header-rows: 1

    * - Part
      - Supported
    * - Projector
      - ``collimated`` with a ``circular`` motion
    * - Resin
      - No scattering, i.e. an ``albedo`` of 0
    * - Vial
      - ``index_matched``, ``cylindrical``, ``double_cylindrical`` and ``square``. ``custom`` vials and occlusions have to be transparent,
        with the same cross section for all z.
    * - Sensor
      - ``dda``, not surface-aware, and not higher than the vial
    * - Reflections
      - Ignored, i.e. ``transmission_only`` must not be ``false``

Otherwise, Dr.TVAM stops with an error which lists everything that is not compatible:

.. code-block:: text

    ValueError: 'fast_mode' = true is not compatible with
      - 'transmission_only' = false
      - a projector of the type LensProjector, it has to be 'collimated'
      - a scattering medium, the 'albedo' has to be 0
    Please change these options, or remove 'fast_mode'.

All other options work as usual, for example ``filter_radon``, ``filter_corner``, every ``loss`` and ``optimizer``, ``max_pattern_value``,
``psf_analysis``, and the forward mode.

.. _performance_filter_radon:

Filter Radon
------------
**When:** almost always.

.. code-block:: json

    "filter_radon": true

This disables all pixels whose rays never hit the target. The smaller the target compared to the projected image, the larger the speedup:
if the target is only 3 mm wide but the DMD 20 mm, most of the pixels do not contribute. Often, the speedup is 2-10x.

.. image:: resources/performance/histogram_filter_radon.png
  :width: 400

.. image:: resources/performance/filter_radon.png
  :width: 200

.. _performance_transmission_only:

Transmission only
-----------------
**When:** reflections are weak, for example in round vials. This is the default.

.. code-block:: json

    "transmission_only": true

Only the light which passes through all surfaces is considered, so fewer rays have to be traced.

.. image:: resources/performance/histogram_transmission.png
  :width: 400

.. image:: resources/performance/transmission.png
  :width: 200

.. _performance_spp:

Fewer samples per pixel
-----------------------
**When:** no scattering, and no blurred projection (see the :ref:`lens projector <lens_projector>`).

.. code-block:: json

    "spp": 1,
    "spp_grad": 1,
    "spp_ref": 1,
    "regular_sampling": true

The time is proportional to the number of samples per pixel. There are three of them:

- ``spp`` is used for the dose during the optimization,
- ``spp_grad`` for the gradient,
- ``spp_ref`` only for the final result. A higher value is a good test whether ``spp`` was sufficient.

``regular_sampling`` starts the ray at the center of each pixel instead of a random position. This avoids noise, but it means that there is
always one ray per pixel, no matter which ``spp`` or ``spp_ref`` is used.

.. image:: resources/performance/histogram_low_spp.png
  :width: 400

.. image:: resources/performance/low_spp.png
  :width: 200

.. _regular_sampling:

Avoid stripes
-------------
**When:** you use ``fast_mode`` or ``regular_sampling``, and the pixels do not have the same size as the voxels.

Both use exactly one ray per pixel, so each row of pixels hits only one slice. If a pixel is as large as 0.75 voxels, some slices get one row, and others two. The
optimization compensates for this, and the patterns have **horizontal stripes**. This is a severe problem, because the real dose has the stripes too.

.. image:: resources/performance/sampling.png
  :width: 650

The final result of Dr.TVAM does not show the problem, because it is calculated with the same rays. The real IoU of a cube with a hole (120 x 120 x 6 voxels, cylindrical vial):

.. list-table::
    :widths: 28 24 24 24
    :header-rows: 1

    * - Size of a pixel
      - 0.75 voxels
      - 1 voxel
      - 2 voxels
    * - ``regular_sampling``
      - **0.67**
      - 1.0
      - **0.76**
    * - ``spp`` = 64, without ``regular_sampling``
      - 1.0
      - 1.0
      - 1.0
    * - ``fast_mode``
      - 1.0
      - 1.0
      - 0.999

The same patterns are simulated again with 256 random rays per pixel to calculate these values.

To avoid this:

- Choose the same size for pixels and voxels. ``scalez`` / ``resz`` of the sensor can also be 2, 3, ... times the ``pixel_size``.
- For ``regular_sampling``, also use an even number of rows and slices (``resy`` of the projector, ``resz`` of the sensor), or an odd number for both. Otherwise the
  rows are exactly between two slices, and some slices can get no light at all.
- Otherwise, use a higher ``spp`` without ``fast_mode`` and without ``regular_sampling``.

``fast_mode`` distributes the light of a pixel to all slices which it overlaps, which avoids the horizontal stripes. But there is still only one ray
per pixel. If the pixels are larger than the voxels, some voxels get too little light, and the quality is slightly lower.

**Fine vertical stripes**, including single dark columns, are normal. They also appear with 16 rays per pixel, and are a result of the optimization: many different
patterns lead to almost the same dose, and the optimizer does not prefer smooth ones. They do not reduce the quality of the print.

Smaller problem size
--------------------
If it is still too slow, reduce the size of the problem. In contrast to the previous options, this can reduce the quality, so check the histogram.

.. list-table::
    :widths: 25 20 55
    :header-rows: 1

    * - Option
      - Time
      - Advice
    * - ``n_steps``
      - proportional
      - Reduce it as long as the histogram is still good.
    * - ``n_patterns``
      - proportional
      - We rarely use more than 600, even for high resolution prints. See :ref:`below <performance_background>` for the theoretical limit.
    * - ``resx``, ``resy``, ``resz`` of the sensor
      - roughly proportional to ``resx``
      - A last resort for simple targets, because fine details are lost.

For example, a sensor with 50 x 50 x 50 voxels reduces the optimization from 6.7 s to 1.5 s, and from 0.9 s to 0.2 s with the fast mode:

.. image:: resources/performance/histogram_low_sensor.png
  :width: 400

.. image:: resources/performance/low_sensor.png
  :width: 200

Out of memory?
--------------
The optimizer needs most of the memory, because each step of its history (5 by default) stores two additional copies of all patterns.
So, reduce the history, and use ``filter_radon`` since disabled pixels are not stored:

.. code-block:: json

    "optimizer": {"type": "linear_lbfgs", "m": 2}

.. _performance_background:

Background
----------

Computational cost
~~~~~~~~~~~~~~~~~~
Each ray passes roughly :math:`N` voxels. There is at least one ray for each of the :math:`N \times N` pixels, and this is repeated for :math:`N` angles:

.. math::

   \mathcal{O}(N_x \cdot N_y \cdot \sqrt{N_{s,x} \cdot N_{s,y}}  \cdot N_\text{angles} \cdot \mathrm{spp}) \approx \mathcal{O}(N^4 \cdot \mathrm{spp})

- :math:`N_x`, :math:`N_y`: number of pixels of the projector
- :math:`N_{s,x}`, :math:`N_{s,y}`: number of voxels in the plane of the rays. The square root is their average for volumes which are not quadratic.
- :math:`N_\text{angles}`: number of patterns
- :math:`\mathrm{spp}`: number of samples per pixel

So a two times better resolution in each dimension takes 16 times longer, and a four times better resolution 256 times.

Number of angles
~~~~~~~~~~~~~~~~
There is a theoretical lower bound for the number of angles to reconstruct a target without artifacts. It can be derived from the Nyquist sampling
in CT (the Crowther criterion) and is given by

.. math::

    N_\text{angles} > \pi \cdot N_{s,x}.

In practice, fewer angles are often sufficient, especially if the target is not very complex.

How does the fast mode work?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
- **One row is enough.** A ray never leaves its slice of the volume, and all the rows of a pattern follow the same path. So only one row per
  pattern is traced through the vial, and several slices are processed at once.
- **Round vials** look the same from all angles. A small table stores which rays are close to each position, and it is reused for all patterns.
- **Other vials**, e.g. ``square``: the rays which cross a voxel are stored in a sparse matrix, which is shared by all slices. It needs up to
  2 GB of GPU memory. If it is larger, it is split and calculated again for each iteration, which is slower.

Why not FFTs?
~~~~~~~~~~~~~
FFT based methods are common for CT reconstruction, but they do not fit well to TVAM:

- The samples are not on a regular grid. This requires NFFTs, which provide a smaller speedup than classical FFTs.
- Refraction, reflection and scattering are very hard to describe with FFTs. We are not even aware of such a method for absorption
  (the attenuated Radon transform).
- Dr.TVAM is designed to be flexible, and FFTs would restrict it to a few setups.
