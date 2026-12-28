.. _performance_tips:

Performance Tips
================

**The standard setup is already fast, no options are needed.** This is a collimated projector, a resin without scattering, and a sensor
which is not specified. Dr.TVAM then uses the :ref:`fast mode <fast_mode>`, which is more than 10x faster, and prints

.. code-block:: text

    Using the fast mode.

For example, a benchy with a size of 4 mm, pixels of 0.02 mm and 400 patterns takes about 5 s in total on an NVIDIA RTX 3060. With the fast mode, all pixels which do not see the object are disabled automatically
(:ref:`filter_radon <performance_filter_radon>`), which reduces the time and the memory.

Which options do I need?
------------------------

.. list-table::
    :widths: 40 60
    :header-rows: 1

    * - Your setup
      - Recommended options
    * - Collimated projector, no scattering
      - Nothing, the fast mode and ``filter_radon`` are automatic
    * - Lens or telecentric projector, no scattering
      - ``"filter_radon": true``, and the lowest ``spp`` with a good result (at least 10 if there is an aperture)
    * - Scattering resin
      - ``"filter_radon": true``, and a high ``spp``
    * - Reflections cannot be ignored
      - ``"transmission_only": false``, ``"filter_radon": true``, and an ``spp`` of at least 10
    * - Not enough memory
      - See :ref:`performance_memory`

Use an NVIDIA GPU if possible. Depending on the parameters, it is 10x-100x faster than the CPU. The GPU is the default, but you can also
select the backend:

.. code-block:: bash

    # NVIDIA GPU (default)
    drtvam --backend=cuda path/to/config.json
    # Apple Silicon GPU
    drtvam --backend=metal path/to/config.json
    # CPU
    drtvam --backend=llvm path/to/config.json

.. _fast_mode:

Fast mode
---------
This is a specialized implementation for the most common setup. It is used automatically if ``fast_mode`` is not in the configuration, and if

- the setup is supported (see the table below),
- the configuration does not ask for anything else, e.g. ``"spp": 8``,
- the pixels fit to the voxels: a voxel is as large as 1, 2, 3, ... pixels. This is always the case if the ``sensor`` is not specified.

Otherwise, Dr.TVAM prints all reasons and uses the general implementation:

.. code-block:: text

    The fast mode is not used because of
      - 'spp' = 8
      - different sizes of the pixels and the voxels

What can I do if it is not used?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
    :widths: 45 55
    :header-rows: 1

    * - Reason
      - What to change
    * - ``'spp' = 8`` (or ``spp_ref``, ``spp_grad``)
      - Remove these options. More than one ray per pixel is not needed for a collimated projector without scattering.
    * - ``'regular_sampling' = false``
      - Remove it.
    * - ``'transmission_only' = false``
      - Remove it, if reflections can be ignored.
    * - ``different sizes of the pixels and the voxels``
      - Remove the ``sensor``, then the voxels are as large as the pixels. Or change its size, see :ref:`regular_sampling`.
    * - ``a sensor which is higher than ...``
      - Remove the ``sensor`` or reduce ``scalez``. If the real vial is higher, increase ``height`` of the ``vial`` (default 40, ``square``:
        100).
    * - ``a surface-aware sensor``
      - Remove ``surface_aware``.
    * - ``a sensor of the type ...``
      - Use ``"type": "dda"``, which is the default.
    * - ``a projector of the type LensProjector`` or ``TelecentricProjector``
      - Only ``collimated`` is supported. Do not change it if your real projector has an aperture.
    * - ``a scattering medium``
      - Only possible without scattering (``albedo`` = 0).
    * - ``the shape of ..., its cross section has to be the same for all z``
      - The fast mode calculates the path of the light only once, and uses it for all heights. This is not possible for an occlusion or a custom vial which looks different at another height, for
        example a sphere, a cone or a mesh with a bottom. A vertical cylinder or a prism is fine.
    * - ``the material of ..., it has to be transparent``
      - The fast mode does not calculate shadows, so it does not support occlusions which absorb, reflect or scatter the light.

Do not change the setup only to get the fast mode. The configuration has to describe your real printer.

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
    * - Rays
      - One ray at the center of each pixel, i.e. ``regular_sampling`` must not be ``false``

All other options work as usual, for example ``filter_radon``, ``filter_corner``, every ``loss`` and ``optimizer``, ``max_pattern_value``,
``psf_analysis``, and the forward mode.

.. image:: resources/performance/histogram_fast_mode.png
  :width: 400

.. image:: resources/performance/fast_mode.png
  :width: 200

Force or disable the fast mode
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
    :widths: 30 70
    :header-rows: 1

    * - Option
      - Result
    * - not specified
      - Automatic
    * - ``"fast_mode": true``
      - Always used. ``spp``, ``spp_ref`` and ``spp_grad`` are set to 1.
    * - ``"fast_mode": false``
      - Never used. The defaults are then ``spp`` = 4, ``spp_grad`` = ``spp``, ``spp_ref`` = 2 * ``spp`` and ``regular_sampling`` = false.

You can also use ``-Dfast_mode=false`` in the command line, for example to compare both.

With ``"fast_mode": true``, Dr.TVAM stops with an error which lists everything that is not compatible:

.. code-block:: text

    ValueError: 'fast_mode' = true is not compatible with
      - 'transmission_only' = false
      - a projector of the type LensProjector, it has to be 'collimated'
      - a scattering medium, the 'albedo' has to be 0
    Please change these options, or remove 'fast_mode'.

There is always exactly one ray per pixel. Hence, the pixels should have the same size as the voxels, or the voxels should be 2, 3, ...
times larger. Otherwise aliasing can occur, see :ref:`regular_sampling`. The automatic mode checks this, but ``true`` only prints a warning.

How much faster is each option?
-------------------------------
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

The first four rows need explicit options, because the fast mode would be automatic otherwise, see the sections below.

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

Both columns use ``filter_radon``, ``transmission_only``, ``regular_sampling`` and ``spp`` = 1. The times without fast mode are from Dr.TVAM
0.9.0.

.. _performance_start:

Starting point
--------------
This is the configuration file of the first row. All the following sections only show what changes. The fast mode is off, because
``transmission_only`` is ``false`` and ``spp`` is larger than 1. The ``sensor`` is a cube, so it is larger than the automatic one.

.. raw:: html

   <details>
   <summary><a>Show the full configuration</a></summary>

.. code-block:: json

    {
        "target": {"filename": "benchy.ply", "size": 3},
        "vial": {
            "r_int": 7.5,
            "r_ext": 8,
            "ior": 1.54,
            "medium": {"ior": 1.49, "extinction": 0.1}
        },
        "projector": {"n_patterns": 300, "resx": 200, "resy": 200, "pixel_size": 0.02},
        "sensor": {"scalex": 3, "scaley": 3, "scalez": 3},
        "loss": {"tl": 0.7, "tu": 0.9},
        "n_steps": 40,
        "transmission_only": false,
        "spp": 8,
        "spp_ref": 8
    }

.. raw:: html

   </details>

The histogram of the dose, and one of the patterns. All patterns on this page are shown with a gamma correction of 0.5.

.. image:: resources/performance/histogram.png
  :width: 400

.. image:: resources/performance/normal.png
  :width: 200

.. _performance_filter_radon:

Filter Radon
------------
**When:** always with the :ref:`fast mode <fast_mode>`, where it is the default. **Without the fast mode, enable it yourself**, for example for scattering resins or lens projectors:

.. code-block:: json

    "filter_radon": true

This disables all pixels whose rays never hit the target. In the fast mode, it takes less than a second to find them (0.3 s for 400 patterns with 400 x 400 pixels on an RTX
3060, and 2 s for 1000 patterns with 1024 x 768 pixels). The smaller the target compared to the projected image, the larger the speedup:
if the target is only 3 mm wide but the DMD 20 mm, most of the pixels do not contribute. Often, the speedup is 2-10x. The quality of the print is the same.

Use ``false`` to disable it. It is also off by default if you start with existing patterns (``projector.patterns``) or simulate them (``--forward_mode``), because it would remove their light
in all other pixels.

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
In this example, ``spp`` = 8 still disables the fast mode.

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
    "regular_sampling": true,
    "fast_mode": false

``"fast_mode": false`` is only needed to measure this row. **Without it, these options switch on the fast mode automatically**, which is the last
row of the table.

The time is proportional to the number of samples per pixel. There are three of them:

- ``spp`` is used for the dose during the optimization,
- ``spp_grad`` for the gradient,
- ``spp_ref`` only for the final result.

Usually, you only set ``spp``: by default, ``spp_grad`` has the same value, and ``spp_ref`` is twice as large, see :ref:`config_spp`. To test whether it is sufficient, simulate the final patterns again with a much higher ``spp_ref``.

``regular_sampling`` starts the ray at the center of each pixel instead of a random position. This avoids noise, but it means that there is
always one ray per pixel, no matter which ``spp`` or ``spp_ref`` is used.

.. image:: resources/performance/histogram_low_spp.png
  :width: 400

.. image:: resources/performance/low_spp.png
  :width: 200

.. _regular_sampling:

Avoid stripes
-------------
**When:** you specify the size of the ``sensor``, and use ``"regular_sampling": true`` or ``"fast_mode": true``.

If the ``sensor`` is not specified, the pixels and the voxels always have the same size, and there are no stripes. If you do not specify
``fast_mode``, it is only used if the pixels fit to the voxels.

Both options use exactly one ray per pixel, so each row of pixels hits only one slice. If a pixel is as large as 0.75 voxels, some slices
get one row, and others two. The optimization compensates for this, and the patterns have **horizontal stripes**. This is a severe problem,
because the real dose has the stripes too.

.. image:: resources/performance/sampling.png
  :width: 650

The final result of Dr.TVAM does not show the problem, because it is calculated with the same rays. The real IoU of a cube with a hole (120
x 120 x 6 voxels, cylindrical vial):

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

- Do not specify the ``sensor``, or choose the same size for pixels and voxels. ``scalez`` / ``resz`` of the sensor can also be 2, 3, ...
  times the ``pixel_size``.
- For ``regular_sampling``, also use an even number of rows and slices (``resy`` of the projector, ``resz`` of the sensor), or an odd number
  for both. Otherwise the rows are exactly between two slices, and some slices can get no light at all.
- Otherwise, use a higher ``spp`` without ``fast_mode`` and without ``regular_sampling``.

``fast_mode`` distributes the light of a pixel to all slices which it overlaps, which avoids the horizontal stripes. But there is still only
one ray per pixel. If the pixels are larger than the voxels, some voxels get too little light, and the quality is slightly lower.

**Fine vertical stripes**, including single dark columns, are normal. They also appear with 16 rays per pixel, and are a result of the
optimization: many different patterns lead to almost the same dose, and the optimizer does not prefer smooth ones. They do not reduce the
quality of the print.

Smaller problem size
--------------------
If it is still too slow, reduce the size of the problem. In contrast to the previous options, this can reduce the quality, so check the
histogram.

.. list-table::
    :widths: 25 20 55
    :header-rows: 1

    * - Option
      - Time
      - Advice
    * - ``n_steps``
      - proportional
      - The default is 25. Reduce it as long as the histogram is still good. Difficult prints (scattering, oxygen diffusion) can need more.
    * - ``n_patterns``
      - proportional
      - We rarely use more than 600, even for high resolution prints. See :ref:`below <performance_n_patterns>`.
    * - ``resx``, ``resy``, ``resz`` of the sensor
      - roughly proportional to ``resx``
      - A last resort for simple targets, because fine details are lost.

For example, a sensor with 50 x 50 x 50 voxels reduces the optimization from 6.7 s to 1.5 s, and from 0.9 s to 0.2 s with the fast mode:

.. image:: resources/performance/histogram_low_sensor.png
  :width: 400

.. image:: resources/performance/low_sensor.png
  :width: 200

.. _performance_n_patterns:

How many patterns?
~~~~~~~~~~~~~~~~~~
The default is 400. The time is roughly proportional to it, and fewer are often sufficient. The benchy with a size of 4 mm (200 voxels
per side, 40 steps, fast mode without ``filter_radon``) has an IoU of 1.0 for all of them:

.. list-table::
    :widths: 30 14 14 14 14 14
    :header-rows: 1

    * - ``n_patterns``
      - 100
      - 200
      - 400
      - 600
      - 1000
    * - Time
      - 2.3 s
      - 3.6 s
      - 6.0 s
      - 8.8 s
      - 13.9 s

See the :ref:`background <performance_background>` for the theoretical limit. If you :ref:`limit the brightness of the patterns
<sparsity_tips>`, more patterns help, because the same light can be distributed to more pixels.

.. _performance_memory:

Out of memory?
--------------
Dr.TVAM prints a warning if the optimization needs more than about 8 GB. For example, for a benchy with a size of 4 mm, and 400
patterns with 1024 x 768 pixels, if ``filter_radon`` is disabled:

.. code-block:: text

    Warning: The optimization needs roughly 20 GB of memory, for 315 million active pixels and 4 million voxels. If this is too much, use
    'filter_radon' = true, fewer patterns, a smaller 'm' of the optimizer, or larger pixels and voxels.

A rough rule of thumb is

.. code-block:: text

    memory in bytes = 4 * (active pixels * (2 * m + 6) + 6 * voxels)

- The *active pixels* are the pixels of all patterns, i.e. ``n_patterns * resx * resy``. ``filter_radon`` disables most of them.
- ``m`` is the length of the history of the optimizer (5 by default). Each step of it stores two additional copies of all patterns, which is
  most of the memory. ``adam`` and ``sgd`` do not have such a history, use 2 instead of ``2 * m``.

So use ``filter_radon`` first (the default with the fast mode), since disabled pixels are not stored. The example above needs 5 GB with ``filter_radon``, and
without it, it does not fit on a GPU with 12 GB. If this is not enough, reduce the history:

.. code-block:: json

    "optimizer": {"m": 2}

.. _performance_background:

Background
----------

Computational cost
~~~~~~~~~~~~~~~~~~
Each ray passes roughly :math:`N` voxels. There is at least one ray for each of the :math:`N \times N` pixels, and this is repeated for
:math:`N` angles:

.. math::

   \mathcal{O}(N_x \cdot N_y \cdot \sqrt{N_{s,x} \cdot N_{s,y}}  \cdot N_\text{angles} \cdot \mathrm{spp}) \approx \mathcal{O}(N^4 \cdot \mathrm{spp})

- :math:`N_x`, :math:`N_y`: number of pixels of the projector
- :math:`N_{s,x}`, :math:`N_{s,y}`: number of voxels in the plane of the rays. The square root is their average for volumes which are not
  quadratic.
- :math:`N_\text{angles}`: number of patterns
- :math:`\mathrm{spp}`: number of samples per pixel

So a two times better resolution in each dimension takes 16 times longer, and a four times better resolution 256 times.

Number of angles
~~~~~~~~~~~~~~~~
There is a theoretical lower bound for the number of angles to reconstruct a target without artifacts. It can be derived from the Nyquist
sampling in CT (the Crowther criterion) and is given by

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
