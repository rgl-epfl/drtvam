.. _energy_dose_estimation:

Energy Dose Estimation
======================

**Multiply the** *Target dose* **of the histogram with the power of the projector and the printing time.** This is the average energy per volume
which the object absorbs:

.. math::

   \text{Energy dose} = \text{Target dose} \times \text{Projection power} \times \text{Printing time}

.. list-table::
    :widths: 24 22 54
    :header-rows: 1

    * - Value
      - Unit
      - Where to find it
    * - Target dose
      - 1/m³
      - In the title of ``histogram.png``, or ``numerical_absorbed_dose_per_cubicmeter`` in ``output_metrics.json``
    * - Projection power
      - W
      - Measured, with **all pixels of the simulated region fully on**
    * - Printing time
      - s
      - Total time of the print
    * - Energy dose
      - J/m³
      - Result. 1 J/m³ = 0.001 mJ/cm³

Specific example
----------------

Looking at this histogram (from an older version of Dr.TVAM), we can find the value ``Target dose = 33954 1/m^3``.

In this case, our projector has a size of ``400x400 pixels`` and the total power is ``100mW``. The printing time is ``10s``.

.. image:: resources/histogram_minimal.png
  :width: 600

If we multiply all values, we obtain the theoretically correct volumetric dose in ``J/m^3``:

.. math::

   33954\ \frac{1}{\mathrm{m}^3} \times 0.1\ \mathrm{W} \times 10\ \mathrm{s} = 33954\ \frac{\mathrm{J}}{\mathrm{m}^3} = 34\ \frac{\mathrm{mJ}}{\mathrm{cm}^3}

Important notes
---------------
- **Measure the power of the same region as in your simulation.** If you simulate 1024x768 pixels, turn on all pixels inside of 1024x768,
  and measure the power of this region if it is fully on.
- **All lengths in the configuration have to be in mm**, because the dose is converted to 1/m³.
- **Set the physically correct attenuation coefficient** (``extinction``) in the configuration file.
- If the printing time is too long, see the :ref:`tutorial <sparsity_tips>` to increase the efficiency of your patterns.

Why energy per volume?
----------------------
In 3D printing, people often report an energy dose in ``J/cm^2``, or an intensity in ``W/cm^2``. While this is appropriate for DLP or SLA
printers, it is not appropriate for tomographic or volumetric printing.

The correct energy dose is given by energy per unit volume, which has units of ``J/cm^3``. Of course, the required dose depends heavily on
the used chemistry and the circumstances of the print.

How is it calculated?
---------------------
Given a setup, the printing time, the projection power and a set of patterns, how can we estimate the energy dose?

This cannot be done with a simple analytical equation, as TVAM patterns are designed in such a way that the energy is distributed in a
non-trivial way. Instead, we need the specific physical parameters (attenuation coefficient, projection power, printing time) and the patterns.

In principle, the steps are:

1. For the set of patterns, we know the :ref:`total efficiency <efficiency>` :math:`\eta`. This is the fraction of the available projection power of
   all pixels that is actually projected into the resin. Note that not all of this energy is used for the polymerization of the target, as some light
   is transmitted and some light is absorbed in void voxels.
2. With Dr.TVAM, we know which fraction of the projected energy is absorbed in the object voxels.
3. The product of both is divided by the total volume of the object voxels. This is the *Target dose*: the average absorbed fraction of the
   energy per volume, in ``1/m^3``.
4. Finally, this value is multiplied by the total projector power and the printing time to get the energy dose in ``W * s / m^3 = J/m^3``.

This results in an *average* energy dose of the object voxels. Since the typical TVAM energy dose is not perfectly homogeneous (e.g. 0.9 to
1), some parts can often receive 10% more energy than the average, while other parts receive 10% less.
