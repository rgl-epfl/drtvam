.. _performance_tips:

Performance Tips
================

**The standard setup is already fast, no options are needed.** This is a collimated projector, a resin without scattering, and a sensor
which is not specified. Dr.TVAM then uses the :ref:`fast mode <fast_mode>`, which is about 5x faster than the general simulation with one ray per pixel, and prints

.. code-block:: text

    Using the fast mode.

For example, a benchy with a size of 4 mm, pixels of 0.02 mm and 400 patterns takes about 4 s in total on an NVIDIA RTX 3060. With the fast mode, all pixels which do not see the object are disabled automatically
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
      - 123 s
      - 1x
      - 129 s
    * - \+ :ref:`filter_radon <performance_filter_radon>`
      - 63 s
      - 2.0x
      - 67 s
    * - \+ :ref:`transmission_only <performance_transmission_only>`
      - 42 s
      - 2.9x
      - 46 s
    * - \+ :ref:`spp = 1 and regular_sampling <performance_spp>`
      - 3.1 s
      - 40x
      - 6 s
    * - \+ :ref:`fast_mode <fast_mode>`
      - **0.6 s**
      - **200x**
      - **3.2 s**

The first four rows need explicit options, because the fast mode would be automatic otherwise, see the sections below.

*Optimization* is the time of the calculations on the GPU. *Full command* is the time of ``drtvam --backend=cuda path/to/config.json``.
The rest is only a few seconds: the start of Python and Mitsuba, the preparation of each step on the CPU, the plots, and the export.
The first run is slower, because the GPU code is compiled once and then stored.

For larger prints, the optimization dominates. The benchy with 400 x 400 x 400 voxels, 400 patterns with 400 x 400 pixels, and 40 steps:

.. list-table::
    :widths: 28 24 24 24
    :header-rows: 1

    * - Vial
      - Dr.TVAM 0.9
      - Dr.TVAM 0.10, without fast mode
      - Dr.TVAM 0.10, with fast mode
    * - ``cylindrical``
      - 174 s
      - 60 s (2.9x)
      - **10 s (17x)**
    * - ``index_matched``
      - 185 s
      - 37 s (5.0x)
      - **8 s (23x)**

All columns use ``filter_radon``, ``transmission_only``, ``regular_sampling`` and ``spp`` = 1. The speedups are relative to Dr.TVAM 0.9. Without the fast mode, version 0.10 is faster
because of the :ref:`ray order <performance_ray_order>`, and because the :ref:`optimizer <optimizer>` needs only two instead of three simulations per step if there are no random rays.

.. _performance_comparison:

Comparison with other software
------------------------------
All of them were measured on the same computer with an NVIDIA RTX 3060. **A complete optimization:** the benchy from above with 400 x 400 x 400 voxels and 40 iterations.

.. list-table::
    :widths: 40 20 20 20
    :header-rows: 1

    * - Software
      - Index matched vial
      - Glass vial
      - Full command
    * - **Dr.TVAM 0.10**, fast mode
      - **9 s**
      - **11 s**
      - **13 s / 16 s**
    * - `SwissVAMyKnife.jl <https://github.com/EPFL-LAPD/SwissVAMyKnife.jl>`_ 0.3 (Julia)
      - 13 s
      - 21 s
      - 28 s / 36 s
    * - Dr.TVAM 0.10, without fast mode
      - 38 s
      - 62 s
      - 44 s / 69 s
    * - Dr.TVAM 0.9
      - 185 s
      - 174 s
      -
    * - `VAMToolbox <https://github.com/computed-axial-lithography/VAMToolbox>`_ 3.0 (Python)
      - 194 s
      -
      -

*Full command* includes the start of the program, the voxelization, the histogram and the export, for both vials. VAMToolbox used the method OSMO with ASTRA 2.6 on the GPU, without absorption. The IoU
of the index matched vial is 1.0 for Dr.TVAM and SwissVAMyKnife.jl, and 0.999 for VAMToolbox.

**A single simulation** and its gradient. The simulation of the dose is a backprojection of the patterns, and its gradient a Radon transform. The volume has 512 x 512 x 100 voxels, and there are 500
angles with 512 x 100 pixels:

.. list-table::
    :widths: 46 18 18 18
    :header-rows: 1

    * - Software
      - Simulation
      - Gradient
      - Physics
    * - **Dr.TVAM 0.10**, index matched
      - 73 ms
      - 100 ms
      - absorption
    * - **Dr.TVAM 0.10**, glass vial
      - 92 ms
      - 71 ms
      - absorption, refraction, Fresnel losses
    * - `RadonKA.jl <https://github.com/roflmaostc/RadonKA.jl>`_ 0.7 (Julia)
      - 34 ms
      - 29 ms
      - straight rays
    * - `torch-radon <https://github.com/carterbox/torch-radon>`_ 4.0 (Python)
      - 63 ms
      - 62 ms
      - straight rays
    * - `ASTRA <https://github.com/astra-toolbox/astra-toolbox>`_ 2.6 (Python)
      - 69 ms
      - 71 ms
      - straight rays
    * - `TIGRE <https://github.com/CERN/TIGRE>`_ 3.4 (Python, MATLAB)
      - 70 ms
      - 104 ms
      - straight rays
    * - `LEAP <https://github.com/LLNL/LEAP>`_ 1.26 (Python)
      - 110 ms
      - 200 ms
      - straight rays

So the fast mode is on the level of the common GPU packages, although it simulates more physics. The numbers of the other packages are from the
`benchmark of RadonKA.jl <https://roflmaostc.github.io/RadonKA.jl/dev/benchmark/>`_, with the data already on the GPU.

An optimization with these packages is often much slower than these numbers, for example because the data are copied between the CPU and the GPU for each iteration, as in the case of VAMToolbox. Hence,
we expect that most other implementations in Python or MATLAB are significantly slower, often 10x, and even 100x if they run on the CPU. If you know a faster one, please
`open an issue <https://github.com/rgl-epfl/drtvam/issues/new>`_.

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

.. _performance_ray_order:

Ray order
---------
**When:** automatic. It speeds up the simulation without the fast mode, mostly if there is only one ray per pixel (``spp`` = 1 or ``regular_sampling``).

A row of the projector illuminates only a few slices of the volume. If the same row of all patterns is traced at once (``slice``), the GPU only writes to a small part of the volume,
which fits into its cache. This changes the speed, but not the result. The speedup of a single simulation on an RTX 3060, compared to one pattern after the other (``pattern``):

.. list-table::
    :widths: 32 14 22 16 16
    :header-rows: 1

    * - Setup
      - Rays per pixel
      - Voxels
      - Simulation
      - Gradient
    * - Collimated, glass vial
      - 1
      - 100 x 100 x 100
      - 1.1x
      - 1.3x
    * - Collimated, glass vial
      - 1
      - 200 x 200 x 200
      - 1.4x
      - 1.6x
    * - Collimated, glass vial
      - 1
      - 400 x 400 x 400
      - 1.6x
      - 1.7x
    * - Collimated, index matched
      - 1
      - 100 x 100 x 100
      - 1.5x
      - 1.3x
    * - Collimated, index matched
      - 1
      - 200 x 200 x 200
      - 2.1x
      - 1.7x
    * - Collimated, index matched
      - 1
      - 400 x 400 x 400
      - 2.7x
      - 1.7x
    * - Collimated, index matched
      - 4
      - 400 x 400 x 400
      - 1.0x
      - 1.4x
    * - Lens
      - 1
      - 400 x 400 x 400
      - 1.8x
      - 1.8x
    * - Lens
      - 4
      - 400 x 400 x 400
      - 1.1x
      - 1.2x
    * - Scattering resin
      - 1
      - 300 x 300 x 300
      - 1.1x
      - 1.0x

With several rays per pixel, there is only a small speedup: they hit the same voxels, so most of the data are already in the cache. Scattered rays leave their slice, so there is almost no speedup
either.

The :ref:`fast mode <fast_mode>` always works like this: it processes 8 or 16 neighbouring slices at once for all patterns, so ``ray_order`` has no effect there.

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

For example, a sensor with 50 x 50 x 50 voxels reduces the optimization from 3.1 s to 1.0 s, and from 0.6 s to 0.14 s with the fast mode (the optimization also converges earlier):

.. image:: resources/performance/histogram_low_sensor.png
  :width: 400

.. image:: resources/performance/low_sensor.png
  :width: 200

.. _performance_n_patterns:

How many patterns?
~~~~~~~~~~~~~~~~~~
The default is 400. The time is roughly proportional to it, and fewer are often sufficient. The benchy with a size of 4 mm (200 voxels
per side, 40 steps, fast mode) has an IoU of 1.0 for all of them:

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
      - 0.7 s
      - 1.0 s
      - 1.7 s
      - 2.4 s
      - 3.8 s

See the :ref:`background <performance_background>` for the theoretical limit. If you :ref:`limit the brightness of the patterns
<sparsity_tips>`, more patterns help, because the same light can be distributed to more pixels.

.. _performance_memory:

Out of memory?
--------------
Dr.TVAM prints a warning if the optimization needs more than about 8 GB. For example, for a benchy with a size of 4 mm, and 400
patterns with 1024 x 768 pixels, if ``filter_radon`` is disabled:

.. code-block:: text

    Warning: The optimization needs roughly 34 GB of memory, for 315 million active pixels and 4 million voxels. If this is too much, use
    'filter_radon' = true, fewer patterns, a smaller 'm' of the optimizer, or larger pixels and voxels. The size of each array is rounded
    up to a power of two, so slightly less than 67, 134 or 268 million pixels or voxels need only half of the memory of slightly more.

A rough rule of thumb is

.. code-block:: text

    memory in bytes = round_up(4 * active pixels) * (2 * m + 6) + round_up(4 * voxels) * 6

- The *active pixels* are the pixels of all patterns, i.e. ``n_patterns * resx * resy``. ``filter_radon`` disables most of them.
- ``m`` is the length of the history of the optimizer (5 by default). Each step of it stores two additional copies of all patterns, which is
  most of the memory. ``adam`` and ``sgd`` do not have such a history, use 2 instead of ``2 * m``.
- ``round_up`` is the next power of two, because Dr.Jit rounds the size of each array. So a small change can halve the memory. For example, 600 patterns
  with 79 million active pixels need 8.6 GB for the patterns and the history, but 500 patterns with 66 million active pixels only 4.3 GB.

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

Why is the fast mode so much faster?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
**In the general case, each ray is independent.** Dr.TVAM traces one ray for each pixel through all surfaces of the vial, and then from voxel to voxel. This is necessary if the rays are scattered, or
start in an aperture, because each of them takes another path. But for a collimated projector without scattering, most of this work is repeated. The fast mode avoids it:

- **The same path for all slices.** A horizontal ray never leaves its slice of the volume, and all rows of a pattern follow the same path. The general case calculates the refraction and the crossed
  voxels again for each row, for example 400 times. The fast mode does it for one row per pattern, and then processes several slices at once. This is the main reason why the gradient is 9x faster.
- **No atomic additions.** In the general case, all rays add their light to the voxels at the same time. The GPU has to coordinate them if they hit the same voxel, which is slow. The fast mode does the
  opposite: each voxel collects the light of all rays which cross it. Then nobody else writes to this voxel. Together with the first point, the simulation is 15x faster.

(300 x 300 x 300 voxels, 360 patterns with 600 x 300 pixels, cylindrical vial.) For the second point, each voxel has to know which rays cross it:

- **Round vials** look the same from all angles. A small table stores which rays are close to each position, and it is reused for all patterns.
- **Other vials**, e.g. ``square``: the rays which cross a voxel are stored in a sparse matrix, which is shared by all slices. It needs up to
  2 GB of GPU memory. If it is larger, it is split and calculated again for each iteration, which is slower.

Packages for the Radon transform like RadonKA.jl use the same ideas. For straight rays it is even simpler, because the rays which cross a voxel can be calculated directly without a table.

Why not FFTs?
~~~~~~~~~~~~~
FFT based methods are common for CT reconstruction, but they do not fit well to TVAM:

- The samples are not on a regular grid. This requires NFFTs, which provide a smaller speedup than classical FFTs.
- Refraction, reflection and scattering are very hard to describe with FFTs. We are not even aware of such a method for absorption
  (the attenuated Radon transform).
- Dr.TVAM is designed to be flexible, and FFTs would restrict it to a few setups.
