.. _config_recipes:

Adapt the configuration
=======================

Each recipe only shows the lines which you add or change in the :ref:`minimal configuration <config_minimal>`:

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

All other options have defaults, see the :ref:`list of all options <basic_usage>`. Lengths are in mm.

.. list-table::
    :widths: 50 50
    :header-rows: 1

    * - I want to ...
      - Options
    * - :ref:`print another object <recipe_target>`
      - ``target``
    * - :ref:`use another vial <recipe_vial>`
      - ``vial.type``, ``ior_surrounding``
    * - :ref:`change the refractive index of the vial <recipe_vial_ior>`
      - ``vial.ior``
    * - :ref:`use a scattering resin <recipe_scattering>`
      - ``albedo``, ``phase``, ``spp``, ``progressive``
    * - :ref:`use an LED or a lens projector <recipe_projector>`
      - ``projector.type``, ``aperture_radius``, ``spp``
    * - :ref:`print around an existing object <recipe_occlusions>`
      - ``vial.occlusions``
    * - :ref:`change the resolution <recipe_resolution>`
      - ``pixel_size``, ``sensor``
    * - :ref:`use only a part of the DMD <recipe_crop>`
      - ``cropx``, ``cropy``
    * - :ref:`get a better contrast or a shorter print <recipe_contrast>`
      - ``tl``, ``tu``, ``max_pattern_value``
    * - :ref:`be more accurate at the surface <recipe_surface>`
      - ``surface_aware``, ``final_sensor``
    * - :ref:`include oxygen inhibition <recipe_inhibition>`
      - ``physical_model``
    * - :ref:`use existing patterns again <recipe_patterns>`
      - ``--forward_mode``, ``projector.patterns``
    * - :ref:`test many values <recipe_loop>`
      - ``-Dkey=value``

.. _recipe_target:

Another object
--------------
Use a ``.ply`` or an ``.obj`` file. ``size`` is the length of the longest side:

.. code-block:: json

    "target": {"filename": "my_object.ply", "size": 6}

**Position:** by default, the object is in the center of the vial. Here, its center is 1 mm away from the axis of rotation, and 1 mm higher:

.. code-block:: json

    "target": {"filename": "my_object.ply", "size": 4, "box_center_x": 1, "box_center_z": 1}

The automatic volume grows, because its center is always the axis of rotation.

**Without scaling:** use the size and the position of the mesh as they are in the file. The file has to be in mm, with the axis of rotation at x = y = 0:

.. code-block:: json

    "target": {"filename": "my_object.ply", "scale_and_center": false}

Check that the projector is large enough: by default, it has 400 x 400 pixels. If it is too small, Dr.TVAM prints a warning. Then increase ``resx`` and ``resy`` of
the ``projector``, see :ref:`mistake_projector`.

.. _recipe_vial:

Another vial
------------
Replace the whole section ``vial``. All types are described in :doc:`plugin_reference/container`.

**Index matching bath:** a round vial in a bath, for example in glycerol. The type stays ``cylindrical``, and ``ior_surrounding`` is the refractive index of the bath:

.. image:: resources/drawings/cylindrical.svg
  :width: 420

.. code-block:: json

    "vial": {
        "r_int": 7,
        "r_ext": 8,
        "ior": 1.52,
        "ior_surrounding": 1.47,
        "medium": {"ior": 1.4849, "extinction": 0.054}
    }

The type ``index_matched`` ignores all surfaces, so it is only an approximation.

**Square cuvette:** ``w_int`` and ``w_ext`` are the inner and the outer width. ``filter_corner`` is optional. It avoids light through the corners, because they are
round in reality, see :ref:`config_filter_corner`:

.. list-table::
    :widths: 57 43
    :header-rows: 1

    * - ``vial``
      - ``filter_corner``
    * - .. image:: resources/drawings/square.svg
          :width: 390
      - .. image:: resources/drawings/filter_corner.svg
          :width: 270

.. code-block:: json

    "vial": {
        "type": "square",
        "w_int": 10,
        "w_ext": 12,
        "medium": {"ior": 1.4849, "extinction": 0.054}
    },
    "filter_corner": {"radius": 0.2}

**Two cylinders:** the resin is between an outer vial and an inner vial. The inner vial is filled with something else, here with water:

.. image:: resources/drawings/double_cylindrical.svg
  :width: 560

.. code-block:: json

    "target": {"filename": "hollow_object.ply", "size": 10},
    "vial": {
        "type": "double_cylindrical",
        "r_int_outer": 7,
        "r_ext_outer": 8,
        "r_int_inner": 2,
        "r_ext_inner": 3,
        "ior_inside_inner": 1.33,
        "medium": {"ior": 1.4849, "extinction": 0.054}
    },
    "projector": {"pixel_size": 0.05}

If you set ``max_depth``, use at least 7: the light passes six surfaces before it reaches the resin behind the inner vial. The default is 8 for this vial.

**Any other shape:** two ``.ply`` meshes for the outer and the inner surface. All normals have to point outwards, and z is the axis of rotation:

.. image:: resources/drawings/custom.svg
  :width: 480

.. code-block:: json

    "vial": {
        "type": "custom",
        "filename_vial_outer": "outer.ply",
        "filename_vial_inner": "inner.ply",
        "medium": {"ior": 1.4849, "extinction": 0.054}
    }

.. _recipe_vial_ior:

Refractive index of the vial
----------------------------
``ior`` of the ``vial`` is the refractive index of its wall. The default is 1.5 for glass:

.. code-block:: json

    "vial": {
        "r_int": 7,
        "r_ext": 8,
        "ior": 1.47,
        "medium": {"ior": 1.4849, "extinction": 0.054}
    }

There are three refractive indices, from the inside to the outside:

.. list-table::
    :widths: 28 22 50
    :header-rows: 1

    * - Key
      - Default
      - Meaning
    * - ``vial.medium.ior``
      - **required**
      - The resin
    * - ``vial.ior``
      - 1.5
      - The wall of the vial. Rough values for visible light: fused silica 1.46, borosilicate glass 1.47, PMMA 1.49, soda-lime glass 1.52, polystyrene 1.59. They are
        slightly higher at 405 nm.
    * - ``vial.ior_surrounding``
      - 1.0 (air)
      - Around the vial, for example an index matching bath

The one of the wall is the least important in a round vial, because the refraction at its two surfaces nearly cancels out if the wall is thin. For the 4 mm benchy, patterns
which are optimized for 1.5 still have an IoU of 1.0 if the real value is between 1.4 and 1.6. The resin and the surrounding medium determine the refraction, so
measure these two more carefully.

.. _recipe_scattering:

Scattering resin
----------------
For example a hydrogel with cells. The extinction is the sum of absorption and scattering, and the albedo is the part of the scattering:

.. code-block:: none

    extinction = absorption + scattering
    albedo     = scattering / extinction

For an absorption of 0.1 / mm and a scattering of 0.2 / mm:

.. code-block:: json

    "vial": {
        "r_int": 7,
        "r_ext": 8,
        "medium": {
            "ior": 1.37,
            "extinction": 0.3,
            "albedo": 0.667,
            "phase": {"type": "hg", "g": 0.9}
        }
    },
    "spp": 16,
    "n_steps": 40,
    "progressive": true,
    "max_depth": 20,
    "max_depth_ref": 40,
    "filter_radon": true

- ``phase`` is the angular distribution. ``hg`` is the Henyey-Greenstein function: ``g`` = 0 is isotropic, and values close to 1 are typical for cells (forward scattering).
- ``spp`` has to be higher, because the directions are random. See :ref:`config_spp`. Increase it until the result does not change. In a small test with a stronger scattering of
  0.4 / mm, the IoU increased from 0.88 (``spp`` = 16) to 0.94 (``spp`` = 64).
- ``progressive`` ignores almost all of the scattering for the first 5 steps, which is a good start for the optimization.
- ``max_depth`` has to be larger than the number of scattering events of a ray. On average, this is scattering * length of the path, here 0.2 / mm * 14 mm = 3, but some
  rays have many more. The surfaces of the vial also count. If the best threshold at the end is larger than 1, ``max_depth`` was probably too low.

The fast mode does not support scattering, so it is switched off automatically and the optimization takes much longer. Start with larger voxels, see
:ref:`recipe_resolution`. The contrast is lower than without scattering, so check the histogram.

Data and code of a print with a high cell density: `paper <https://doi.org/10.1002/advs.79326>`__,
`repository <https://github.com/EPFL-LAPD/Overcoming-scattering-in-high-cell-density-tomographic-volumetric-bioprinting>`__.

.. _recipe_projector:

LED or lens projector
---------------------
The light of an LED is not perfectly parallel, so the image is only sharp in the focal plane.

**Telecentric:** the image has the same size at each distance, for example after a 4f system with an LED:

.. image:: resources/drawings/telecentric.svg
  :width: 760

.. code-block:: json

    "projector": {
        "type": "telecentric",
        "pixel_size": 0.02,
        "aperture_radius": 4,
        "focus_distance": 150,
        "distance": 150
    },
    "spp": 16,
    "filter_radon": true

**Lens:** the image becomes larger with the distance, like for a common video projector. ``pixel_size`` is the size in the focal plane:

.. image:: resources/drawings/single_lens.svg
  :width: 600

.. code-block:: json

    "projector": {
        "type": "lens",
        "pixel_size": 0.02,
        "aperture_radius": 4,
        "focus_distance": 150,
        "distance": 150
    },
    "spp": 16,
    "filter_radon": true

- The figures show a 1:1 imaging, so ``pixel_size`` is the size of a pixel of the DMD. See :ref:`config_projector` for all parameters.
- The numerical aperture is about ``aperture_radius / focus_distance``, here 0.027.
- If ``focus_distance`` and ``distance`` are the same, the focus is at the axis of rotation (without refraction).
- ``spp`` should be at least 10 (see :ref:`config_spp`), because the rays have random positions in the aperture. The fast mode is switched off automatically.

See :ref:`projector_calibration` to measure these values.

.. _recipe_occlusions:

Print around an existing object
-------------------------------
Objects in the resin are called occlusions. By default, they are black and absorb all the light. Export the target and the object from the same CAD
file, and use ``"scale_and_center": false``. Then the positions fit together, because occlusions are never scaled or moved:

.. code-block:: json

    "target": {"filename": "target.ply", "scale_and_center": false},
    "vial": {
        "r_int": 7,
        "r_ext": 8,
        "medium": {"ior": 1.4849, "extinction": 0.054},
        "occlusions": [{"filename": "metal_rod.ply"}]
    }

**Transparent object:** use a ``dielectric`` material. ``int_ior`` is the refractive index of the object, and ``ext_ior`` the one of the resin:

.. code-block:: json

    "vial": {
        "r_int": 7,
        "r_ext": 8,
        "medium": {"ior": 1.4849, "extinction": 0.054},
        "occlusions": [
            {"filename": "plastic_part.ply", "bsdf": {"type": "dielectric", "int_ior": 1.58, "ext_ior": 1.4849}}
        ]
    },
    "max_depth": 10

- The mesh has to be a closed ``.ply`` file, and its normals have to point outwards. It must not intersect the target.
- The fast mode is not used for black objects, and only for transparent objects with the same cross section over the whole height of the sensor.
- Resin which is in the shadow for many angles gets less light. Check the final dose there.

Examples with measured objects: `overprinting paper <https://doi.org/10.1038/s41467-026-73477-3>`__,
`repository <https://github.com/EPFL-LAPD/Overprinting-with-Tomographic-Volumetric-Additive-Manufacturing>`__.

.. _recipe_resolution:

Finer or coarser resolution
---------------------------
``pixel_size`` is a property of your printer. Use the real value, because it determines the size of the print. By default, the voxels have the same size.

**Coarser voxels** are faster and need less memory. A voxel should be 2, 3, ... times larger than a pixel. Specify both the size and the number of voxels, here
for voxels of 0.04 mm:

.. code-block:: json

    "sensor": {
        "scalex": 2.4,
        "scaley": 3.6,
        "scalez": 4.4,
        "film": {"resx": 60, "resy": 90, "resz": 110}
    }

If you only specify the number of voxels, their size is still the size of a pixel, and the volume is too small for the target.

**Finer pixels:** if your optics allow smaller pixels, change ``pixel_size`` and increase the number of pixels, such that the image is still large enough. The sensor is
adapted automatically. Here, the image is still 8 mm wide:

.. code-block:: json

    "projector": {"pixel_size": 0.01, "resx": 800, "resy": 800, "n_patterns": 600},
    "filter_radon": true

A two times better resolution has 8 times more voxels, so read the :ref:`performance tips <performance_tips>` first.

**Finer voxels** than the pixels are possible, but the fast mode is not used then. They do not improve the resolution of the print.

.. _recipe_crop:

Only a part of the DMD
----------------------
There are two options for a DMD with 1920 x 1080 pixels, if the object only needs 400 x 400 of them:

**Small patterns** (recommended): optimize 400 x 400 pixels, which is the default, and place them in the center of the DMD when you upload them. This
needs the least memory.

**Full patterns:** the saved patterns have the size of the DMD, but only the pixels in a rectangle are used:

.. code-block:: json

    "projector": {
        "pixel_size": 0.02,
        "resx": 1920,
        "resy": 1080,
        "cropx": 400,
        "cropy": 400,
        "crop_offset_x": 760,
        "crop_offset_y": 340
    }

The offset is the top left corner of the rectangle. The axis of rotation is always in the center of the full image, so the offsets of a centered rectangle are
(1920 - 400) / 2 = 760 and (1080 - 400) / 2 = 340. With the default offset of 0, the rectangle would be in the corner.

The optimization is as fast as with small patterns, but 400 full patterns need 3.3 GB of memory when they are saved. The :ref:`total efficiency <efficiency>` in the results
is lower, because the black pixels outside of the rectangle are included. The pattern efficiency does not change.

.. _recipe_contrast:

Better contrast or a shorter print
----------------------------------
The thresholds determine the contrast. The dose of the object is optimized to be above ``tu``, and the dose around it below ``tl``. A larger gap between them is more
robust, but the patterns are darker on average, so the print takes longer:

.. code-block:: json

    "loss": {"tl": 0.7, "tu": 0.9}

For a benchy of 4 mm, and 40 steps. The IoU is 1.0 for all of them:

.. list-table::
    :widths: 20 20 30 30
    :header-rows: 1

    * - ``tl``
      - ``tu``
      - Pattern efficiency ρ
      - Gap of the dose
    * - 0.9
      - 0.95
      - 6.4%
      - 0.08
    * - 0.8 (default)
      - 0.95 (default)
      - 4.6%
      - 0.16
    * - 0.8
      - 0.9
      - 5.5%
      - 0.11
    * - 0.7
      - 0.9
      - 2.5%
      - 0.20
    * - 0.6
      - 0.9
      - 1.6%
      - 0.25

*Pattern efficiency* is the mean brightness of the pixels which see the object, divided by the maximum, see :ref:`efficiency`. The printing time is roughly proportional to
1 / efficiency, if the dose is the same.
*Gap* is the difference between the dose of the object (lowest 1%) and of the volume around it (highest 1%).

**Shorter print:** a few very bright pixels reduce the efficiency. ``max_pattern_value`` limits them:

.. code-block:: json

    "projector": {"pixel_size": 0.02, "max_pattern_value": 1.0}

The right value depends on the object and on the resin. Run the optimization once without a limit, and read ``max_intensity_pattern`` in ``output_metrics.json``. Then use for
example half of it, and check that the histogram is still good. For a small plate with a hole, half of the maximum increased the total efficiency from 10% to 21%, with the same IoU
of 1.0. See :ref:`sparsity_tips`.

.. _recipe_surface:

More accurate surface
---------------------
By default, a voxel is either inside or outside of the object. The surface-aware discretization calculates the dose inside and outside of the object separately for each
voxel. This helps if the voxels are large compared to the details of the object.

.. code-block:: json

    "sensor": {"film": {"surface_aware": true}},
    "final_sensor": {},
    "spp": 8,
    "filter_radon": true

``final_sensor`` is required, because the histogram and the metrics need a usual volume. ``{}`` uses the automatic size. The fast mode is switched off automatically.

.. _recipe_inhibition:

Oxygen inhibition
-----------------
Oxygen consumes the first part of the dose. If you want to include it, add a physical model:

.. code-block:: json

    "physical_model": {"type": "inhibitor"}

The loss is changed to ``threshold_inhibitor`` automatically. See :ref:`oxygen_inhibition` for the diffusion of the oxygen and for the thresholds.

.. _recipe_patterns:

Use existing patterns again
---------------------------
**Simulate** existing patterns, for example with another refractive index to see how sensitive the print is:

.. code-block:: bash

    drtvam config.json --forward_mode --patterns=patterns.npz -Dvial.medium.ior=1.48 -Doutput=results/ior_148

See :ref:`forward_projection`.

**Continue** an optimization with the patterns as the starting point. Remove ``n_patterns``, ``resx`` and ``resy``, because the file determines them:

.. code-block:: json

    "projector": {"pixel_size": 0.02, "patterns": "results/test_1/patterns.npz"},
    "n_steps": 20

This path is relative to the folder in which you run the command. ``filter_radon`` is off by default in this case, because it would reset the patterns.

.. _recipe_loop:

Test many values
----------------
Use ``-Dkey=value`` in a loop of the shell, with another output directory for each value:

.. code-block:: bash

    for tl in 0.6 0.7 0.8; do
        drtvam config.json -Dloss.tl=$tl -Doutput=results/tl_$tl
    done

    # Compare the results
    grep -E '"(iou|pattern_efficiency)"' results/*/output_metrics.json

Each output directory contains ``opt_config.json`` with the values which were used.
