.. _real_world_examples:

Real World Examples
===================

This page explains how we print a real boat with a laser based TVAM setup (``collimated``). Only a few values have to be
measured, all other options have defaults:

.. code-block:: json

    {
        "target": {"filename": "benchy.ply", "size": 5},
        "vial": {
            "r_int": 7.6,
            "r_ext": 8.3,
            "ior": 1.58,
            "medium": {"ior": 1.4849, "extinction": 0.054}
        },
        "projector": {
            "pixel_size": 0.01379,
            "n_patterns": 300,
            "resx": 480
        },
        "loss": {"tl": 0.88, "tu": 0.95},
        "n_steps": 30
    }

The optimization takes about 10 s on an NVIDIA RTX 3060, and the simulated print is identical to the target (IoU of 1.0).

.. list-table::
    :widths: 32 26 42
    :header-rows: 1

    * - Value
      - Here
      - How to get it
    * - Refractive index of the resin (``vial.medium.ior``)
      - 1.4849
      - :ref:`Refractometer <real_world_resin>`
    * - Extinction of the resin (``vial.medium.extinction``)
      - 0.054 / mm
      - :ref:`Spectrometer <real_world_resin>`
    * - Radii of the vial (``r_int``, ``r_ext``)
      - 7.6 mm, 8.3 mm
      - :ref:`Caliper <real_world_vial>`
    * - Refractive index of the vial (``vial.ior``)
      - 1.58
      - :ref:`From the material <real_world_vial>`. Optional, 1.5 is the default.
    * - Size of a pixel (``projector.pixel_size``)
      - 0.01379 mm
      - :ref:`Camera at the center of the vial <real_world_dmd>`
    * - Size of the target (``target.size``)
      - 5 mm
      - You choose it

All lengths are in mm, and the extinction is in 1/mm.
This is only one example, for more details and options see :ref:`config_recipes`, the other :doc:`tutorials <tutorials>`, and the
:doc:`plugin documentation <plugin_doc>`.

.. _real_world_resin:

Resin Preparation
-----------------
For the resin, we use the commercial *Sartomer Arkema resin* which mainly consists of *Dipentaerythritol pentaacrylate*. The photoinitiator
is TPO.

1. Pour the resin into a cup.
2. Mix the TPO into IPA, and shake it until the TPO is dissolved.
3. Mix the IPA with the TPO into the resin, for some minutes in a Kurabo Planetary Mixer.

In total, we mix roughly :math:`30\,\mathrm{mg}` of TPO into :math:`40\,\mathrm{mL}` of the resin.

.. image:: resources/container.jpeg
  :width: 400

**Refractive index:** measured with a refractometer, :math:`n_\text{resin} = 1.4849`.

**Extinction:** with a spectrometer, we determine the absorbance at our printing wavelength of :math:`405\,\mathrm{nm}` to be
:math:`A=0.2347` for :math:`1\,\mathrm{cm}`. The absorbance uses the logarithm to the base 10, so we have to convert it:

.. math::

    \mu = \frac{\ln(10)\cdot A}{10\,\mathrm{mm}} \approx 0.05404\,\mathrm{mm}^{-1}

Technically, there is also absorption of the resin itself which does not contribute to the polymerization. We determined it to be
:math:`A=1.92\,\mathrm{m^{-1}}`. So we neglect this effect, and assume that all absorbed light contributes to the polymerization.

.. _real_world_vial:

Glass Vial
----------
We use a simple cylindrical glass vial. With a caliper, we determine

- the outer radius :math:`R_\text{outer} = (8.3\pm0.01)\,\mathrm{mm}`,
- the inner radius :math:`R_\text{inner} = (7.6\pm 0.01)\,\mathrm{mm}`.

The refractive index is roughly :math:`n_\text{vial}=1.58`. This is higher than for most glasses, the default of Dr.TVAM is 1.5. The
influence is small, because the wall is thin: if the patterns are optimized with 1.58, but simulated with 1.5 (see
:ref:`forward_projection`), the IoU is still 1.0.

.. image:: resources/vial.jpeg
  :width: 400

.. _real_world_dmd:

DMD Characterization
--------------------
We have a camera system which images the printing path at the center of the vial.
After our 4f printing optical system, the DMD pixel pitch is :math:`13.79\,\mathrm{\mu m}`. For other projectors, see
:ref:`projector_calibration`.

Selecting a Target
------------------
In this case, we optimize the 3D Benchy (https://3dbenchy.com/) as a printing target. Its longest side is scaled to 5 mm.

.. _real_world_examples_spp:

Specifying Optimization Parameters
----------------------------------
The optimization parameters are in a JSON file, see the top of this page. These are the most important ones:

.. list-table::
    :widths: 18 14 68
    :header-rows: 1

    * - Parameter
      - Required?
      - Meaning
    * - **target**
      - yes
      - The target is a 3D Benchy which is centered and scaled to 5 mm.
    * - **vial**
      - yes
      - The vial is cylindrical (the default ``type``) with an inner radius of 7.6 mm and an outer radius of 8.3 mm. The refractive index
        ``ior`` of the glass is optional.
    * - **medium**
      - yes
      - The medium is the resin with a refractive index of 1.4849 and an extinction coefficient of :math:`0.054\,\mathrm{mm}^{-1}`. The
        ``albedo`` is optional. It is 0 by default, meaning that we assume no scattering.
    * - **projector**
      - only ``pixel_size``
      - The projector is collimated (the default ``type``) with 480 x 400 pixels and a pixel size of :math:`13.79\,\mathrm{\mu m}`. The
        number of angular patterns is 300 (default 400). The ``distance`` to the axis of the vial is irrelevant for an ideal collimated
        projector, so it is not specified. The image is 6.6 mm wide. It has to be wider than the target because of the refraction, see
        :ref:`mistake_projector`.
    * - **sensor**
      - no
      - The sensor records the volumetric absorption of the resin. By default, the voxels are as large as the pixels, and the box is
        slightly larger than the target. Here, these are 208 x 320 x 400 voxels.
    * - **loss**
      - no
      - The loss function is a threshold loss with a lower threshold of 0.88 and an upper threshold of 0.95 (default 0.8 and 0.95). A lower
        ``tl`` leads to more contrast, but the patterns are less efficient, see :ref:`sparsity_tips`.
    * - **n_steps**
      - no
      - The optimization runs for 30 steps (default 25) with the default linear L-BFGS optimizer.
    * - **spp**
      - no
      - The number of rays per pixel. This setup uses the :ref:`fast mode <fast_mode>` with one ray per pixel. If your projector has an
        aperture, or if the resin scatters, you need more of them.
    * - **spp_ref**
      - no
      - The number of rays per pixel for the final rendering (``final.exr`` and ``final.npy``).
    * - **spp_grad**
      - no
      - The number of rays per pixel for the gradient computation.

Only ``spp`` is needed: ``spp_grad`` has the same value by default, and ``spp_ref`` is twice as large, see :ref:`config_spp`. For example, 16 rays per pixel for a projector with an aperture:

.. code-block:: json

    "spp": 16

Launching the Optimization
--------------------------
Open your terminal and launch the optimization with the following command. Of course, adapt the path:

.. code-block:: text

    $ drtvam path/to/config.json
    Automatic size of 'sensor': 208 x 320 x 400 voxels, 2.868 x 4.413 x 5.516
    Using the fast mode.
    Searching the pixels which see the target ...
    25 of 57.6 million pixels see the target (43%).
    Optimizing patterns...
    100%|██████████| 30/30 [00:08<00:00,  3.39it/s, loss=[0.0040765]]
    Rendering final state...
    Pattern efficiency ρ: 5.80% (only the pixels which see the target)
    Total efficiency η:   2.53% (all pixels of the DMD)
    Finding threshold for best IoU ...
    Best IoU: 1.0000
    Best threshold: 0.892929
    Saving files...
    All files have been written to path/to

GPUs with ray tracing cores and more VRAM allow for faster and larger simulations.

Analyzing the Results
---------------------
One standard check after the optimization is to look at ``histogram.png``. The figures below are from an older version of Dr.TVAM with
:ref:`slightly different options <real_world_old_config>`.

.. image:: resources/histogram.png
  :width: 600

The orange part is the histogram of the dose in the void regions, and the blue part is the histogram of the dose in the printed regions.
Both are well separated, which is a good sign for a successful optimization. If the resin solidifies exactly above a dose of 0.914, the
intersection over union (IoU) is 1.0. The :ref:`total efficiency <efficiency>` is :math:`3.6\%`.

By default, we export ``.exr`` images and ``.npy`` files. To view the ``.exr`` files, we recommend `tev <https://github.com/Tom94/tev>`_.

The file ``final.exr`` is also insightful, as it displays the energy distribution in the vial for all slices.
Note that this file is potentially big and requires lots of VRAM or RAM to open.

.. image:: resources/final_exr.png
  :width: 600

The final patterns look like this (reduced size ``.gif``):

.. image:: resources/patterns.gif
   :alt: StreamPlayer
   :align: center

Shorter printing time
---------------------
The patterns are dark except for a few bright pixels, so most of the light is not used. Limit the brightness of the pixels to increase the
:ref:`efficiency <efficiency>`:

.. code-block:: bash

    drtvam path/to/config.json -Dprojector.max_pattern_value=0.2

This increases the pattern efficiency from 5.8% to 26% (the total efficiency from 2.5% to 11.5%), and the IoU is still 1.0. So the print needs around 4.5x less time. See
:ref:`sparsity_tips`.

.. _real_world_old_config:

Configuration of the figures
----------------------------
The figures on this page have been calculated with the following configuration. The old version of Dr.TVAM needed roughly 5 min for it
(4 min 22 s for the 30 steps) on an RTX 3060, and the result was a total efficiency of 3.59%, and an IoU of 1.0 at a threshold of 0.913514.

.. raw:: html

   <details>
   <summary><a>Config file (click to expand)</a></summary>

.. code-block:: json

    {
        "target": {"filename": "benchy.ply", "size": 5},
        "vial": {
            "r_int": 7.6,
            "r_ext": 8.3,
            "ior": 1.58,
            "medium": {"ior": 1.4849, "extinction": 0.054}
        },
        "projector": {"n_patterns": 300, "resx": 400, "resy": 400, "pixel_size": 0.0137},
        "sensor": {
            "scalex": 5,
            "scaley": 5,
            "scalez": 5,
            "film": {"resx": 256, "resy": 256, "resz": 256}
        },
        "loss": {"tl": 0.88, "tu": 0.95},
        "n_steps": 30,
        "spp": 4,
        "spp_ref": 4,
        "spp_grad": 4
    }

.. raw:: html

   </details>

We do not recommend it anymore: the voxels are 1.4 times larger than the pixels, so the :ref:`fast mode <fast_mode>` is not possible, and
the projector is not wide enough for the outermost parts of the boat. Dr.TVAM :ref:`warns <common_mistakes>` about both now.
