.. _oxygen_inhibition:

Oxygen inhibition
=================

The resin does not polymerize before the dissolved oxygen (or another inhibitor) is consumed. By default, Dr.TVAM does not simulate this. It only looks at the
absorbed dose. With a ``physical_model``, it optimizes the polymerization instead.

.. list-table::
    :widths: 60 40
    :header-rows: 1

    * - Your print
      - Recommended model
    * - Same oxygen concentration everywhere, fast print or large features
      - None, or ``inhibitor``. Both lead to almost the same patterns.
    * - The oxygen concentration is not uniform, for example after heating and cooling a hydrogel
      - ``inhibitor`` with ``inhibitor_init``
    * - Oxygen diffuses into the object during the print: long print, fine features
      - ``inhibitor_diffusion``, and ``inhibitor_init`` if required

A typical distance for the diffusion is :math:`\sqrt{2 D t}`. For oxygen in a water-based resin (:math:`D = 9.6 \cdot 10^{-4}` mm²/s), this is 0.14 mm after 10 s, and
0.34 mm after 60 s. If your features are much larger, you do not need the diffusion during the print.

**The Pandoro effect:** heating a thermoreversible hydrogel removes oxygen. While it cools down, oxygen from the air diffuses back through the surface. So there is more
oxygen at the top than at the bottom. The bottom polymerizes too early and the top too late, and the print looks like a truncated cone.

.. image:: resources/oxygen/oxygen_gradient.png
  :width: 850

This is a tube with a height of 5 mm, one hour after cooling. Both patterns are simulated with the same oxygen gradient. The ones which were optimized for
uniform oxygen reach an IoU of 0.72, because the top is missing. With 1.5x more light, it is still only 0.90. The ones which were optimized for the real oxygen reach
0.99. See :ref:`below <oxygen_gradient>` for the configuration.

.. _oxygen_inhibitor:

Without diffusion
-----------------
Add ``"physical_model": {"type": "inhibitor"}``. This is a complete configuration:

.. code-block:: json

    {
        "target": {"filename": "benchy.ply", "size": 4},
        "vial": {
            "r_int": 7,
            "r_ext": 8,
            "medium": {"ior": 1.4849, "extinction": 0.054}
        },
        "projector": {"pixel_size": 0.02},
        "physical_model": {"type": "inhibitor"}
    }

In each voxel, the light first consumes the inhibitor. Only the rest of the dose :math:`d` leads to polymerization :math:`p`. The initial inhibitor is :math:`h_0`, and
:math:`h` is what remains:

.. math::

   q = \min(d, h_0), \qquad h = h_0 - q, \qquad p = d - q

**Units:** all of them are relative to the inhibitor. By default :math:`h_0 = 1` everywhere, so a dose of 1 consumes exactly all of the inhibitor. A dose of 1.4 leads to a
polymerization of 0.4.

.. _oxygen_thresholds:

Thresholds
~~~~~~~~~~
With a ``physical_model``, the default loss is ``threshold_inhibitor`` (see :ref:`threshold_inhibitor_loss`). It has other thresholds than the usual loss, in the same units
as above:

.. list-table::
    :widths: 18 12 30 40
    :header-rows: 1

    * - Key
      - Default
      - Condition
      - Meaning
    * - ``tp``
      - 0.1
      - object: :math:`p - h \geq` ``tp``
      - The inhibitor is consumed, and there is at least this polymerization. A higher value is a safer print, but it needs more light.
    * - ``top``
      - 0.2
      - object: :math:`p \leq` ``top``
      - Upper limit, to avoid overpolymerization. Has to be larger than ``tp``.
    * - ``tinhibitor``
      - 0.2
      - outside: :math:`h - p \geq` ``tinhibitor``
      - There is still at least this inhibitor, so nothing polymerizes. With 0, the inhibitor can be used up completely.

Without diffusion, :math:`p - h = d - h_0`. So for a uniform inhibitor the defaults are the same as a dose above 1.1 and below 1.2 in the object, and below 0.8 outside. This is
why the patterns are almost the same as with the usual loss.

.. _oxygen_options:

All options
~~~~~~~~~~~

.. list-table::
    :widths: 32 18 50
    :header-rows: 1

    * - Key
      - Default
      - Description
    * - ``physical_model.type``
      - **required**
      - ``inhibitor`` or ``inhibitor_diffusion``
    * - ``physical_model.inhibitor_init``
      - 1 everywhere
      - ``.npy`` file with the initial inhibitor, see :ref:`oxygen_gradient`.
    * - ``physical_model.diffusion_coefficient``
      - **required** for ``inhibitor_diffusion``
      - Diffusion coefficient of the inhibitor in mm²/s
    * - ``physical_model.number_time_steps``
      - **required** for ``inhibitor_diffusion``
      - Number of time steps of the print, see :ref:`oxygen_time_steps`.
    * - ``print_time``
      - **required** for ``inhibitor_diffusion``
      - Duration of the real print in s. It is not inside of ``physical_model``.
    * - ``loss.tp``, ``loss.top``, ``loss.tinhibitor``
      - 0.1, 0.2, 0.2
      - See :ref:`oxygen_thresholds`.

The physical models do not work with a ``surface_aware`` sensor. A ``final_sensor`` needs the same number of voxels as the ``sensor``. The fast mode works as usual.

.. _oxygen_diffusion:

With diffusion during the print
-------------------------------

.. code-block:: json

    {
        "target": {"filename": "benchy.ply", "size": 4},
        "vial": {
            "r_int": 7,
            "r_ext": 8,
            "medium": {"ior": 1.4849, "extinction": 0.054}
        },
        "projector": {"pixel_size": 0.02},
        "physical_model": {
            "type": "inhibitor_diffusion",
            "diffusion_coefficient": 9.6e-4,
            "number_time_steps": 10
        },
        "print_time": 10,
        "loss": {"tp": 0.4, "top": 0.8, "tinhibitor": 0}
    }

The print is divided into :math:`N` = ``number_time_steps`` steps with the duration :math:`\Delta t` = ``print_time`` / :math:`N`. Each one gets the same dose
:math:`d / N`. The steps are:

.. math::

   q = \min(d / N, h), \qquad p \leftarrow p + d / N - q, \qquad h \leftarrow G * (h - q)

:math:`G *` is the diffusion, a convolution with a Gaussian with a standard deviation of :math:`\sqrt{2 D \Delta t}`. Only the inhibitor diffuses.

**Units:** ``diffusion_coefficient`` is in mm²/s if all lengths are in mm. Oxygen in a water-based resin has about 9.6e-4 mm²/s (= 9.6e-10 m²/s).

.. warning::

   ``print_time`` is not the same option as ``time``:

   - ``print_time`` is the real duration of the print in seconds. It is only used for the diffusion, and does not change the dose.
   - ``time`` (default 1) only multiplies the dose, and has no influence on the diffusion.

   The patterns are only correct for this ``print_time``. If your print takes much longer, change it and optimize again.

**Size of the sensor:** in the simulation, there is no inhibitor outside of the sensor. So it diffuses out of the box, and the voxels close to the edges polymerize too early.
The automatic sensor considers this: the distance between the target and each side is at least :math:`3 \sqrt{2 D t}`, where :math:`t` is the ``print_time``. This is 0.4 mm
for 10 s, and 0.7 mm for 30 s. If you specify the sensor, make it at least as large.

For example, the benchy with a ``print_time`` of 30 s and the default thresholds has an IoU of 0.91 with the automatic sensor, but only 0.70 if the sensor is 10% larger than
the target.

**Thresholds:** the defaults of the loss are often too strict, because the inhibitor flows from the outside into the object. A higher ``tp`` and ``top``, and a smaller
``tinhibitor`` help. The configuration above:

.. list-table::
    :widths: 20 20 20 20
    :header-rows: 1

    * - ``tp``
      - ``top``
      - ``tinhibitor``
      - IoU
    * - 0.1
      - 0.2
      - 0.2
      - 0.936
    * - 0.4
      - 0.62
      - 0.2
      - 0.964
    * - 0.4
      - 0.8
      - 0
      - **0.996**

The diffusion needs more time. For this example, the optimization takes about 8 s instead of 4 s on an RTX 3060.

.. _oxygen_time_steps:

Number of time steps
~~~~~~~~~~~~~~~~~~~~
A good start is

.. math::

   N \approx \frac{D \cdot t}{2 \cdot \text{voxel size}^2}

which is 12 for the example above. Then, the diffusion of one step is about 2 voxels wide.

- **Not less than about 5:** all light of a step consumes the inhibitor before new inhibitor can diffuse into the voxel.
- **Not more than 10 times this value:** the diffusion of one step is smaller than a voxel, and the calculated diffusion is too weak. Many steps also need more memory.

To check it, simulate the final patterns again with more steps (see :ref:`oxygen_forward`). The patterns above were optimized with 10 steps, and simulated with others:

.. list-table::
    :widths: 40 10 10 10 10 10 10
    :header-rows: 1

    * - ``number_time_steps``
      - 1
      - 2
      - 5
      - 10
      - 20
      - 100
    * - IoU
      - 0.895
      - 0.971
      - 0.991
      - 0.996
      - 0.996
      - 0.989
    * - Error of the polymerization in the object (RMS, compared to 100 steps)
      - 0.37
      - 0.20
      - 0.09
      - 0.05
      - 0.03
      - 0

.. _oxygen_gradient:

Inhomogeneous oxygen
--------------------
Both models can start with a different concentration in each voxel. This is a NumPy file with the shape ``(resz, resy, resx, 1)`` of the sensor. For a profile which only
depends on z, ``(resz, 1, 1, 1)`` is also possible. The first index is the bottom (lowest z).

The values are relative. Choose which concentration should be 1, for example the one after heating. All thresholds are relative to it, too.

**1. Create the profile.** This script calculates how oxygen from the air diffuses into the resin. The surface is always saturated, and the column of resin is assumed to be
very deep:

.. code-block:: python

    # oxygen_profile.py
    import sys
    import numpy as np
    from scipy.special import erfc

    time = float(sys.argv[1])         # contact with air before the print, in s
    resz, voxel_size = 300, 0.02045   # same as the sensor, in mm
    depth = 0.933                     # from the surface of the resin to the top of the sensor, in mm
    D = 9.6e-4                        # diffusion coefficient of oxygen, in mm^2/s
    c_bulk, c_surface = 6.41, 14.62   # after heating, and at the surface, in mg/L

    z = (np.arange(resz) + 0.5) * voxel_size
    distance = depth + resz * voxel_size - z
    c = c_bulk + (c_surface - c_bulk) * erfc(distance / (2 * np.sqrt(D * time)))

    np.save(f"oxygen_{time:.0f}.npy", (c / c_bulk).reshape(resz, 1, 1, 1))

.. code-block:: bash

    python oxygen_profile.py 3600

After one hour, the oxygen is 1.01 at the bottom of the sensor and 1.92 at the top. If you have a measured profile, use ``np.interp`` instead. A simple linear gradient is
``np.linspace(1, 1.5, resz).reshape(resz, 1, 1, 1)``.

**2. Optimize.** The size of the sensor has to be the same as in the script, so specify it. This is the print of the Pandoro paper, in the short form:

.. code-block:: json

    {
        "target": {"filename": "tube_D_3.5mm_d_0.5mm_H_5mm.ply", "size": 5},
        "vial": {
            "r_int": 2.51,
            "r_ext": 3.1818,
            "ior": 1.514,
            "ior_surrounding": 1.33,
            "medium": {"ior": 1.345, "extinction": 0.07368}
        },
        "projector": {"pixel_size": 0.02045},
        "sensor": {"film": {"resx": 250, "resy": 250, "resz": 300}},
        "physical_model": {
            "type": "inhibitor_diffusion",
            "inhibitor_init": "oxygen_3600.npy",
            "diffusion_coefficient": 9.6e-4,
            "number_time_steps": 6
        },
        "print_time": 10.3,
        "loss": {"tp": 0.4, "top": 0.62, "tinhibitor": 0.2},
        "filter_radon": true
    }

.. code-block:: bash

    drtvam pandoro.json -Doutput=real_oxygen

It takes about 25 s on an RTX 3060, and the IoU is 0.99. The mesh is in the folder ``TVAM_config_files`` of the
`repository <https://github.com/EPFL-LAPD/The-Pandoro-Effect-in-Tomographic-Volumetric-Additive-Manufacturing>`_.

Compared to the configuration of the paper, there are only 400 x 400 pixels, which is enough for this vial, and ``weight_sparsity`` is not used because it is deprecated.

.. note::

   ``inhibitor_init`` is relative to the folder in which you run the command, and not to the configuration file.

**The script of the paper**,
`simulate_oxygen.py <https://github.com/EPFL-LAPD/The-Pandoro-Effect-in-Tomographic-Volumetric-Additive-Manufacturing/blob/main/oxygen_simulation/simulate_oxygen.py>`_,
solves the same problem numerically with finite differences:

- A 5 mm x 10 mm cross section of the resin, with 6.41 mg/L oxygen after heating to 40 °C.
- The top is in contact with air, and always has 14.62 mg/L. No oxygen passes the bottom and the walls.
- After the given time, it takes the profile between 2.9 mm and 9.1 mm above the bottom, interpolates it to 300 slices, divides it by 6.41 mg/L, and saves it as
  ``oxygen_vol_<time>.npy``.

The difference to the short script above is less than 0.04, for 30 minutes to 2 hours. Use the numerical one if the resin is not deep compared to
:math:`\sqrt{2 D t}` (2.6 mm after one hour), or as a start for other shapes.

.. _oxygen_forward:

Simulate patterns under other conditions
----------------------------------------
How sensitive is the print to the waiting time? Simulate existing patterns with another oxygen profile. ``--forward_mode`` skips the optimization:

.. code-block:: bash

    # Almost no contact with air, so the oxygen is uniform
    python oxygen_profile.py 1
    drtvam pandoro.json -Doutput=uniform -Dphysical_model.inhibitor_init=oxygen_1.npy

    # What happens if these patterns are used after one hour?
    drtvam pandoro.json --forward_mode --patterns uniform/patterns.npz \
        -Doutput=uniform_after_1h -Dphysical_model.inhibitor_init=oxygen_3600.npy

This is the comparison of the figure at the top. Other useful changes:

- ``-Dtime=1.5``: 1.5 times more dose.
- ``-Dphysical_model.type=inhibitor``: no diffusion during the print.
- ``-Dphysical_model.number_time_steps=20``: more accurate diffusion.
- ``-Dprint_time=30``: a slower print with the same dose.

Always use another ``output``, otherwise the original results are replaced.

Results
-------
In addition to the usual files, the output directory contains:

.. list-table::
    :widths: 38 62
    :header-rows: 1

    * - File
      - Content
    * - ``final_polymerization.npy`` / ``.exr``
      - Polymerization :math:`p`. This is the simulated print.
    * - ``final_inhibitor.npy`` / ``.exr``
      - Remaining inhibitor :math:`h` at the end of the print.
    * - ``final.npy`` / ``.exr``
      - Absorbed dose :math:`d`, as without a physical model.
    * - ``histogram_polymerization.png`` / ``.pdf``
      - The object should be on the right (between ``tp`` and ``top``), and the volume outside at 0.
    * - ``histogram_inhibitor.png`` / ``.pdf``
      - The object should be at 0, and the volume outside above ``tinhibitor``.
    * - ``histogram.png`` / ``.pdf``
      - Absorbed dose. With an oxygen gradient, object and outside can overlap here even for a perfect print, because each height needs another dose.

- The IoU and ``best_threshold`` in the titles of all histograms, and in ``output_metrics.json``, belong to the **polymerization**.
- A ``best_threshold`` of 0 is good. It means that everything with some polymerization belongs to the object.
- The histograms end at 1.2. An initial inhibitor above 1.2 is not visible there, so look at ``final_inhibitor.npy``.
- Do not use ``relative_time`` and ``best_threshold_normalized`` with a physical model. They are calculated with the threshold of the polymerization without the dose for the
  inhibitor, and ``relative_time`` is ``Infinity`` for a threshold of 0. To compare the printing time of two optimizations with the same thresholds, use
  ``max_intensity_pattern``: twice the value needs twice the time.

Limits of the model
-------------------
- The light consumes all of the inhibitor in a voxel before the polymerization starts.
- Only the inhibitor diffuses. The polymerized parts do not slow it down.
- The dose is distributed equally over the time of the print. The order of the angles is not considered.
- No new oxygen enters from the air during the print. The walls of the vial do not stop the diffusion.

Reproduce the paper
-------------------
Rizzo, Wechsler, Zhang and Moser, *Too big, too small, too O₂: the Pandoro effect from oxygen gradients in tomographic volumetric additive manufacturing*, Biofabrication 18
035037 (2026): https://doi.org/10.1088/1758-5090/ae8a84

All configurations, the oxygen simulation and the plots are in the
`repository of the paper <https://github.com/EPFL-LAPD/The-Pandoro-Effect-in-Tomographic-Volumetric-Additive-Manufacturing>`_. It uses Dr.TVAM 0.8.0:

.. code-block:: bash

    pip install drtvam==0.8.0

The paper also shows how to avoid the gradient in the experiment: remove the interface between air and resin, or control the gas above the resin. Please cite it if you use
these models, see :ref:`references`.
