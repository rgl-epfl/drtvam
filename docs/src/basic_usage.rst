.. _basic_usage:

Configuration file
==================

Dr.TVAM is controlled by one JSON file. It describes the target, the vial with the resin, and the projector:

.. code-block:: bash

    drtvam path/to/config.json

This page lists all options, so you can search it with Ctrl+F. Most of them have a default, and you only add what is different for your setup.

- First time? Start with the :ref:`first print <hello_print>`.
- For typical changes, for example another vial or a scattering resin, see :ref:`config_recipes`.

.. _config_minimal:

Minimal configuration
---------------------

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

All lengths are in mm, and the extinction is in 1/mm. You can also use another unit of length, if it is the same everywhere.
To try it, download the :download:`benchy <resources/benchy.ply>`.

These values describe your object, your resin and your printer. They have **no default**, because a wrong value leads to patterns which look good in the
simulation, but fail in the print:

.. list-table::
    :widths: 34 66
    :header-rows: 1

    * - Required
      - Why
    * - ``target.filename``, ``target.size``
      - The object, and the length of its longest side. ``size`` is not needed with ``"scale_and_center": false``.
    * - ``vial.r_int``, ``vial.r_ext``
      - The surfaces of the vial refract the light. Other :ref:`types of vials <config_vial>` need other dimensions.
    * - ``vial.medium.ior``
      - Refractive index of the resin, for the refraction. Not needed for an ``index_matched`` vial.
    * - ``vial.medium.extinction``
      - It determines how fast the light gets weaker in the resin.
    * - ``projector.pixel_size``
      - Size of a pixel at the vial. It determines the size of the printed object.
    * - ``aperture_radius``, ``focus_distance`` and ``distance`` of the projector
      - Only for the projectors ``lens`` and ``telecentric``, see :ref:`config_projector`.
    * - ``print_time``, ``diffusion_coefficient`` and ``number_time_steps``
      - Only for the :ref:`physical model <config_physical_model>` ``inhibitor_diffusion``.

**Also check the refractive index of the vial**, ``vial.ior``. It is optional, and the default is 1.5 for glass. See :ref:`recipe_vial_ior` for other materials.

If something is missing, Dr.TVAM stops and lists all missing values:

.. code-block:: text

    ValueError: The configuration is not complete. Please add
      - 'vial.r_ext': outer radius of the vial
      - 'projector.pixel_size': size of a pixel at the vial

If an option does not exist, for example because of a typing error, there is a warning at the start:

.. code-block:: text

    Warning: The option 'filter_radom' does not exist and is ignored. Did you mean 'filter_radon'?
    Warning: The option 'vial.r_int' does not exist for the type 'square' and is ignored.

Entries which start with an underscore are ignored without a warning, so you can use them for comments: ``"_comment": "resin from Monday"``.

.. _config_command_line:

Command line
------------

.. list-table::
    :widths: 40 60
    :header-rows: 1

    * - Command
      - Description
    * - ``drtvam config.json``
      - Optimize the patterns, and save them with the simulated dose.
    * - ``-Dkey=value``
      - Change or add one entry of the configuration. Can be used several times.
    * - ``--backend=cuda``
      - ``cuda`` (NVIDIA GPU, default), ``metal`` (Apple Silicon GPU) or ``llvm`` (CPU). Without an NVIDIA GPU, you have to choose one of the others.
    * - ``--forward_mode --patterns=patterns.npz``
      - Only simulate existing patterns, without an optimization. See :ref:`forward_projection`.
    * - ``--help``
      - List all options.

``-D`` is useful to test values without another file. Nested entries are separated by dots, and it does not matter if they are in the file or not:

.. code-block:: bash

    drtvam config.json -Dn_steps=100 -Dloss.tl=0.7 -Dfast_mode=false -Doutput=results/test_1

A value can be a number, ``true``, ``false`` or a text. Lists and dictionaries, for example ``occlusions``, have to be in the file.

**Output directory:** ``output`` is the folder for the results. The default is the folder of the configuration file. Existing results are replaced, so use
another ``output`` for each run which you want to keep. See :ref:`hello_print` for a description of the files.

**opt_config.json:** this file in the output directory contains the configuration, including the changes with ``-D`` and the most important defaults, e.g. the size of
the sensor. Keep it together with the patterns to be able to repeat the optimization.

**Paths:** the meshes (``*.ply``, ``*.obj``) are relative to the configuration file. ``output``, ``projector.patterns`` and ``inhibitor_init`` are relative to the
folder in which you run the command.

.. _config_target:

Target
------
The object, in the section ``target``.

.. list-table::
    :widths: 22 14 18 46
    :header-rows: 1

    * - Key
      - Type
      - Default
      - Description
    * - ``filename``
      - text
      - **required**
      - Path to the mesh, a ``.ply`` or ``.obj`` file.
    * - ``size``
      - length
      - **required**
      - Length of the longest side after scaling. Not needed if ``scale_and_center`` is ``false``.
    * - ``box_center_x``, ``box_center_y``, ``box_center_z``
      - length
      - 0
      - Position of the center of the object (of its bounding box), after it has been scaled to ``size``. The point (0, 0, 0) is the center of the vial, and z is the
        axis of rotation.
    * - ``scale_and_center``
      - bool
      - ``true``
      - ``false``: use the size and the position of the mesh as they are in the file. ``size`` and ``box_center_*`` are ignored.

.. _config_vial:

Vial and resin
--------------
The container, in the section ``vial``. Choose the ``type`` of your vial:

.. list-table::
    :widths: 32 68
    :header-rows: 1

    * - ``type``
      - Vial
    * - :ref:`cylindrical <config_vial_cylindrical>` (default)
      - Round vial
    * - :ref:`square <config_vial_square>`
      - Cuvette
    * - :ref:`double_cylindrical <config_vial_double>`
      - The resin is between two round vials
    * - :ref:`custom <config_vial_custom>`
      - Any other shape, from two meshes
    * - :ref:`index_matched <config_vial_index_matched>`
      - Idealized round vial without any refraction

.. image:: resources/drawings/side.svg
  :width: 330

The z-axis is the axis of rotation, and (0, 0, 0) is the center of the vial. By default, the target is there. The other figures show the vial from the top. See
:doc:`plugin_reference/container` for the Python classes.

.. _config_vial_cylindrical:

Round vial: cylindrical
~~~~~~~~~~~~~~~~~~~~~~~
The default, so ``type`` is optional.

.. image:: resources/drawings/cylindrical.svg
  :width: 420

.. code-block:: json

    "vial": {
        "type": "cylindrical",
        "r_int": 7,
        "r_ext": 8,
        "ior": 1.5,
        "ior_surrounding": 1.0,
        "medium": {"ior": 1.4849, "extinction": 0.054}
    }

.. list-table::
    :widths: 24 12 18 46
    :header-rows: 1

    * - Key
      - Type
      - Default
      - Description
    * - ``r_int``
      - length
      - **required**
      - Inner radius, i.e. the radius of the resin
    * - ``r_ext``
      - length
      - **required**
      - Outer radius, i.e. including the wall
    * - ``medium``
      - section
      - **required**
      - The :ref:`resin <config_resin>`
    * - ``ior``
      - number
      - 1.5 (glass)
      - Refractive index of the wall. Not to be confused with ``medium.ior`` of the resin. See :ref:`recipe_vial_ior`.
    * - ``ior_surrounding``
      - number
      - 1.0 (air)
      - Refractive index around the vial. Usually it is 1, but not necessarily: use the value of the liquid if the vial is in a bath, for example 1.33 for water.
    * - ``height``
      - length
      - 40, or more for large vials and targets
      - Height of the vial, centered at z = 0.

.. _config_vial_square:

Cuvette: square
~~~~~~~~~~~~~~~
Use it together with ``filter_corner``, because the corners of a real cuvette are round:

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
        "ior": 1.5,
        "ior_surrounding": 1.0,
        "medium": {"ior": 1.4849, "extinction": 0.054}
    },
    "filter_corner": {"radius": 0.2}

.. list-table::
    :widths: 24 12 18 46
    :header-rows: 1

    * - Key
      - Type
      - Default
      - Description
    * - ``w_int``
      - length
      - **required**
      - Inner width. This is the full width, and not half of it like a radius.
    * - ``w_ext``
      - length
      - **required**
      - Outer width, i.e. including both walls
    * - ``medium``
      - section
      - **required**
      - The :ref:`resin <config_resin>`
    * - ``ior``
      - number
      - 1.5 (glass)
      - Refractive index of the wall. Not to be confused with ``medium.ior`` of the resin. See :ref:`recipe_vial_ior`.
    * - ``ior_surrounding``
      - number
      - 1.0 (air)
      - Refractive index around the vial. Usually it is 1, but not necessarily: use the value of the liquid if the vial is in a bath, for example 1.33 for water.
    * - ``height``
      - length
      - 100, or more for large vials and targets
      - Height of the vial, centered at z = 0. The resin fills 90% of it.

**filter_corner:** light through the round corners does not arrive where it is calculated. So this option disables all pixels whose rays hit the vial in the orange circles. It is at the top
level of the configuration, and not a part of ``vial``:

.. list-table::
    :widths: 24 12 18 46
    :header-rows: 1

    * - Key
      - Type
      - Default
      - Description
    * - ``filter_corner.radius``
      - length
      - 0.1
      - Rays which hit the vial closer to a corner than this distance are not used. Use at least the radius of the round corners.
    * - ``filter_corner.dist``
      - length
      - ``w_ext`` / 2
      - Position of the corners: x = ±\ ``dist`` and y = ±\ ``dist``. Usually, you do not need it.

.. _config_vial_double:

Two round vials: double_cylindrical
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The resin is between an outer and an inner vial. The inner vial contains something else, for example air or water.

.. image:: resources/drawings/double_cylindrical.svg
  :width: 560

.. code-block:: json

    "vial": {
        "type": "double_cylindrical",
        "r_int_outer": 7,
        "r_ext_outer": 8,
        "r_int_inner": 2,
        "r_ext_inner": 3,
        "ior_inside_inner": 1.33,
        "ior_outer": 1.5,
        "ior_inner": 1.5,
        "ior_surrounding": 1.0,
        "medium": {"ior": 1.4849, "extinction": 0.054}
    }

.. list-table::
    :widths: 24 12 18 46
    :header-rows: 1

    * - Key
      - Type
      - Default
      - Description
    * - ``r_int_outer``, ``r_ext_outer``
      - length
      - **required**
      - Inner and outer radius of the outer vial
    * - ``r_int_inner``, ``r_ext_inner``
      - length
      - **required**
      - Inner and outer radius of the inner vial
    * - ``ior_inside_inner``
      - number
      - **required**
      - Refractive index of the content of the inner vial, for example 1.33 for water or 1 for air
    * - ``medium``
      - section
      - **required**
      - The :ref:`resin <config_resin>`
    * - ``ior_outer``, ``ior_inner``
      - number
      - 1.5 (glass)
      - Refractive index of the wall of the outer and of the inner vial
    * - ``ior_surrounding``
      - number
      - 1.0 (air)
      - Refractive index around the vial. Usually it is 1, but not necessarily: use the value of the liquid if the vial is in a bath, for example 1.33 for water.
    * - ``height``
      - length
      - 40, or more for large vials and targets
      - Height of the vial, centered at z = 0.

.. _config_vial_custom:

Any other shape: custom
~~~~~~~~~~~~~~~~~~~~~~~
Two meshes describe the outer and the inner surface.

.. image:: resources/drawings/custom.svg
  :width: 480

.. code-block:: json

    "vial": {
        "type": "custom",
        "filename_vial_outer": "outer.ply",
        "filename_vial_inner": "inner.ply",
        "ior": 1.5,
        "ior_surrounding": 1.0,
        "medium": {"ior": 1.4849, "extinction": 0.054}
    }

.. list-table::
    :widths: 24 12 18 46
    :header-rows: 1

    * - Key
      - Type
      - Default
      - Description
    * - ``filename_vial_outer``
      - text
      - **required**
      - ``.ply`` mesh of the outer surface of the wall
    * - ``filename_vial_inner``
      - text
      - **required**
      - ``.ply`` mesh of the inner surface of the wall, i.e. of the resin
    * - ``medium``
      - section
      - **required**
      - The :ref:`resin <config_resin>`
    * - ``ior``
      - number
      - 1.5 (glass)
      - Refractive index of the wall. Not to be confused with ``medium.ior`` of the resin. See :ref:`recipe_vial_ior`.
    * - ``ior_surrounding``
      - number
      - 1.0 (air)
      - Refractive index around the vial. Usually it is 1, but not necessarily: use the value of the liquid if the vial is in a bath, for example 1.33 for water.

The meshes are not scaled or moved, so z has to be the axis of rotation. The normals of both meshes have to point outwards.

.. _config_vial_index_matched:

Without refraction: index_matched
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
An idealized round vial in a perfect index matching bath. The light passes the surface without refraction and reflection.

.. image:: resources/drawings/index_matched.svg
  :width: 420

.. code-block:: json

    "vial": {
        "type": "index_matched",
        "r": 7,
        "medium": {"extinction": 0.054}
    }

.. list-table::
    :widths: 24 12 18 46
    :header-rows: 1

    * - Key
      - Type
      - Default
      - Description
    * - ``r``
      - length
      - **required**
      - Radius of the resin
    * - ``medium``
      - section
      - **required**
      - The :ref:`resin <config_resin>`. ``medium.ior`` is optional and has no influence.
    * - ``height``
      - length
      - 40, or more for large vials and targets
      - Height of the vial, centered at z = 0.

There is no refraction, so ``ior`` and ``ior_surrounding`` have no influence. A real bath is never perfect. For a real print, it is more accurate to use
:ref:`cylindrical <config_vial_cylindrical>` with the refractive index of the bath as ``ior_surrounding``.

.. _config_resin:

Resin: medium
~~~~~~~~~~~~~
In the section ``vial.medium``, the same for all types of vials:

.. list-table::
    :widths: 22 14 18 46
    :header-rows: 1

    * - Key
      - Type
      - Default
      - Description
    * - ``ior``
      - number
      - **required**
      - Refractive index. It has no influence for ``index_matched``, where it is optional.
    * - ``extinction``
      - 1/length
      - **required**
      - Extinction coefficient, the sum of absorption and scattering (natural logarithm, so ln(10) times the absorbance per length).
    * - ``albedo``
      - 0 to 1
      - 0
      - Scattering divided by extinction. 0 means that the resin only absorbs.
    * - ``phase``
      - section
      - none
      - Angular distribution of the scattered light, for example ``{"type": "hg", "g": 0.9}``. **Required if** ``albedo`` **is larger than 0.**

.. _config_occlusions:

Objects in the resin: occlusions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
``vial.occlusions`` is a list for all types of vials. It is empty by default. Each entry has these options:

.. list-table::
    :widths: 22 14 18 46
    :header-rows: 1

    * - Key
      - Type
      - Default
      - Description
    * - ``filename``
      - text
      - **required**
      - ``.ply`` mesh. It is not scaled or moved, (0, 0, 0) is the center of the vial.
    * - ``bsdf``
      - section
      - black
      - Material of the surface. By default, the object absorbs all light. See :ref:`occlusions` for a transparent object.
    * - ``face_normals``
      - bool
      - ``true``
      - Use flat triangles. ``false``: interpolate the normals of the vertices, for smooth surfaces like a lens.

.. _config_projector:

Projector
---------
The projector and its rotation, in the section ``projector``. Choose the ``type`` of your optical system:

.. list-table::
    :widths: 30 70
    :header-rows: 1

    * - ``type``
      - Projector
    * - :ref:`collimated <config_projector_collimated>` (default)
      - Parallel rays, for example a laser
    * - :ref:`telecentric <config_projector_telecentric>`
      - Two lenses (4f system), for example with an LED. The size of the image is the same at each distance.
    * - :ref:`lens <config_projector_lens>`
      - One lens. The image becomes larger with the distance.

**The figures show a 1:1 imaging:** the image in the printing plane has the same size as the DMD, so ``pixel_size`` is the size of a pixel of the DMD. For another imaging, multiply
it with the magnification. The printing plane goes through the axis of rotation. The drawings are from the top, and do not show the refraction of the vial.

**Orientation:** a pattern is always the image in the printing plane, seen from the projector: x goes to the right, and y down (along the negative z-axis). This is the same for all three
types, so a pixel is at the same position for all of them. The real lenses invert the image, as in the drawings. Dr.TVAM does not consider this, so you may have to rotate the patterns by
180 degrees when you upload them to the DMD. Test it once with a pattern which is not symmetric, for example the letter F.

See :ref:`projector` for the Python classes, and :ref:`projector_calibration` to measure the parameters of a real projector.

.. _config_projector_collimated:

Parallel light: collimated
~~~~~~~~~~~~~~~~~~~~~~~~~~
The default, so ``type`` is optional. All rays are parallel, and the image is sharp everywhere.

.. image:: resources/drawings/collimated.svg
  :width: 480

.. code-block:: json

    "projector": {
        "type": "collimated",
        "pixel_size": 0.02
    }

.. list-table::
    :widths: 22 14 18 46
    :header-rows: 1

    * - Key
      - Type
      - Default
      - Description
    * - ``pixel_size``
      - length
      - **required**
      - Size of a pixel in the vial. With a 1:1 imaging, it is the size of a pixel of the DMD.
    * - ``distance``
      - length
      - automatic: outside of the vial
      - Distance to the axis of rotation. It has no influence, as long as it is outside of the vial.

This is the only projector which is supported by the :ref:`fast mode <fast_mode>`.

.. _config_projector_telecentric:

Two lenses: telecentric
~~~~~~~~~~~~~~~~~~~~~~~
The DMD is imaged with two lenses and an aperture between them (double telecentric system, or 4f system). The cones of all pixels are parallel to each other, so the size of the image does
not change with the distance. But the image is only sharp in the focal plane.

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
    "spp": 16

.. list-table::
    :widths: 22 14 18 46
    :header-rows: 1

    * - Key
      - Type
      - Default
      - Description
    * - ``pixel_size``
      - length
      - **required**
      - Size of a pixel in the printing plane. With two lenses with the same focal length f, it is the size of a pixel of the DMD (1:1).
    * - ``aperture_radius``
      - length
      - **required**
      - Radius of the aperture between the lenses. The light cone of a pixel has the same radius at the second lens. A larger one causes more blur out of the focus.
    * - ``focus_distance``
      - length
      - **required**
      - Distance from the second lens to the focal plane, i.e. its focal length f
    * - ``distance``
      - length
      - **required**
      - Distance from the second lens to the axis of rotation. Use the same value as ``focus_distance`` to focus on the axis (without refraction).

The numerical aperture is about ``aperture_radius`` / ``focus_distance``, here 4 / 150 = 0.027.

.. _config_projector_lens:

One lens: lens
~~~~~~~~~~~~~~
The DMD is imaged with a single lens. The image becomes larger with the distance, and it is only sharp in the focal plane. For a 1:1 imaging, both distances are twice the focal length of the
lens.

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
    "spp": 16

.. list-table::
    :widths: 22 14 18 46
    :header-rows: 1

    * - Key
      - Type
      - Default
      - Description
    * - ``pixel_size``
      - length
      - **required**
      - Size of a pixel in the focal plane. With a 1:1 imaging, it is the size of a pixel of the DMD.
    * - ``aperture_radius``
      - length
      - **required**
      - Radius of the lens, or of the aperture at the lens. A larger one causes more blur out of the focus.
    * - ``focus_distance``
      - length
      - **required**
      - Distance from the lens to the focal plane. For a 1:1 imaging, it is 2 f, and not the focal length f.
    * - ``distance``
      - length
      - **required**
      - Distance from the lens to the axis of rotation. Use the same value as ``focus_distance`` to focus on the axis (without refraction).
    * - ``fov``
      - degrees
      - from ``pixel_size``
      - Horizontal field of view. It can be used instead of ``pixel_size``, but we recommend ``pixel_size`` because it can be measured directly.

For ``telecentric`` and ``lens``, ``spp`` should be at least 10 because the rays have random positions in the aperture, see :ref:`config_spp`.

.. _config_projector_all:

Options of all projectors
~~~~~~~~~~~~~~~~~~~~~~~~~
.. list-table::
    :widths: 22 14 18 46
    :header-rows: 1

    * - Key
      - Type
      - Default
      - Description
    * - ``n_patterns``
      - int
      - 400
      - Number of patterns for one rotation of 360 degrees.
    * - ``resx``, ``resy``
      - int
      - 400
      - Number of pixels in the horizontal and in the vertical direction (along the axis of rotation).
    * - ``cropx``, ``cropy``
      - int
      - ``resx``, ``resy``
      - Only optimize a rectangle with this number of pixels. The saved patterns still have the full size.
    * - ``crop_offset_x``, ``crop_offset_y``
      - int
      - 0
      - Position of the top left corner of this rectangle, in pixels.
    * - ``max_pattern_value``
      - number
      - no limit
      - Largest allowed value of a pixel. A lower value leads to brighter patterns after normalization, and hence to a shorter print. See
        :ref:`sparsity_tips`.
    * - ``motion``
      - text
      - ``"circular"``
      - Rotation around z. This is the only motion.
    * - ``clockwise``
      - bool
      - ``false``
      - Direction in which the projector moves around the vial, seen from above. The vial rotates in the opposite direction.
    * - ``tilt``
      - number
      - 0
      - Has no effect at the moment.
    * - ``patterns``
      - text
      - all pixels are 0
      - Start the optimization with these patterns: a ``.npz`` or ``.npy`` file, or a folder with ``.exr`` files. ``n_patterns``, ``resx``, ``resy`` and the
        crop are ignored. Do not combine it with ``filter_corner`` or ``"filter_radon": true``, because both reset the patterns to 0.
    * - ``filter_nonzero``
      - bool
      - ``false``
      - Only together with ``patterns``: pixels which are 0 in the file are never used.

.. _config_sensor:

Sensor
------
The volume in which the dose is calculated, in the section ``sensor``. Everything is optional. By default,

- the voxels are as large as the pixels,
- the volume is 10% larger than the target in each direction (more for ``inhibitor_diffusion``, see :ref:`oxygen_sensor`),
- the number of voxels is even, and the center is always on the axis of rotation. Hence, the volume is larger if you move the target with ``box_center_*``.

The size is printed at the start:

.. code-block:: text

    Automatic size of 'sensor': 114 x 176 x 220 voxels, 2.28 x 3.52 x 4.4

.. list-table::
    :widths: 22 14 18 46
    :header-rows: 1

    * - Key
      - Type
      - Default
      - Description
    * - ``type``
      - text
      - ``"dda"``
      - ``dda`` (exact, recommended), ``ratio`` or ``delta`` (only for scattering). See :ref:`sensor`.
    * - ``scalex``, ``scaley``, ``scalez``
      - length
      - automatic
      - Size of the volume. If only ``film.resx`` is given, ``scalex`` is ``resx * pixel_size``.
    * - ``majorant``
      - 1/length
      - **required**
      - Only for ``ratio``: has to be larger than the extinction of the resin.
    * - ``film.resx``, ``film.resy``, ``film.resz``
      - int
      - automatic
      - Number of voxels. If only ``scalex`` is given, ``resx`` is ``scalex / pixel_size``, rounded to an even number.
    * - ``film.surface_aware``
      - bool
      - ``false``
      - Calculate the dose inside and outside of the object separately in each voxel, see :ref:`film`. It needs a ``final_sensor``. This is an option of
        ``film``, and it is ignored at the top level of the file.
    * - ``film.type``
      - text
      - ``"vfilm"``
      - This is the only type.

``film`` is a section within ``sensor``:

.. code-block:: json

    "sensor": {
        "scalex": 4,
        "scaley": 4,
        "scalez": 5,
        "film": {"resx": 200, "resy": 200, "resz": 250}
    }

The voxels never become larger automatically. For larger voxels, specify both the size and the number of voxels, see :ref:`recipe_resolution`.

**final_sensor** is a second volume with the same options and defaults. If it exists, it is used for the final dose, the histogram and the metrics.
``"final_sensor": {}`` is enough.

.. _config_loss:

Loss
----
The goal of the optimization, in the section ``loss``. A dose of 1 is the maximum for the object.

.. list-table::
    :widths: 22 14 18 46
    :header-rows: 1

    * - Key
      - Type
      - Default
      - Description
    * - ``type``
      - text
      - ``"threshold"``
      - ``threshold``, ``l2`` or ``threshold_inhibitor`` (default if there is a ``physical_model``). See :ref:`loss`.
    * - ``tl``
      - number
      - 0.8
      - ``threshold``: the dose outside of the object should be lower than this value.
    * - ``tu``
      - number
      - 0.95
      - ``threshold``: the dose of the object should be higher than this value. Must be larger than ``tl``.
    * - ``weight_object``, ``weight_void``, ``weight_limit``
      - number
      - 1
      - Weights for the object, for the volume outside, and for doses above 1 in the object.
    * - ``K``
      - int
      - 2
      - Exponent of the error.
    * - ``tp``, ``top``, ``tinhibitor``
      - number
      - 0.1, 0.2, 0.2
      - ``threshold_inhibitor``: thresholds for the polymerization, for too much polymerization, and for the inhibitor. See :ref:`oxygen_inhibition`.
    * - ``reduction``
      - text
      - ``"sum"``
      - ``sum`` or ``mean`` of all voxels.
    * - ``weight_sparsity``
      - number
      - 0
      - Deprecated, use ``projector.max_pattern_value``.
    * - ``M``
      - int
      - 4
      - Exponent for ``weight_sparsity``.

.. _config_optimizer:

Optimizer
---------
The section ``optimizer``. The default is good for almost all cases. See :ref:`optimizer`.

.. list-table::
    :widths: 22 14 18 46
    :header-rows: 1

    * - Key
      - Type
      - Default
      - Description
    * - ``type``
      - text
      - ``"linear_lbfgs"``
      - ``linear_lbfgs``, ``lbfgs`` (slower), ``adam`` or ``sgd``.
    * - ``m``
      - int
      - 5
      - ``linear_lbfgs`` and ``lbfgs``: number of previous steps in the history. A lower value needs less memory.
    * - ``search_it``
      - int
      - 20
      - ``linear_lbfgs`` and ``lbfgs``: maximum number of iterations of the line search.
    * - ``init_alpha``
      - number
      - 1
      - ``linear_lbfgs`` and ``lbfgs``: first step size of the line search. The default is 10 if ``wolfe`` is ``true``.
    * - ``wolfe``
      - bool
      - ``false``
      - ``lbfgs``: use the Wolfe conditions in the line search.
    * - ``lr``
      - number
      - **required**
      - ``adam`` and ``sgd``: step size. The other parameters of these optimizers are in the
        `documentation of Mitsuba <https://mitsuba.readthedocs.io/en/latest/src/api_reference.html#mitsuba.ad.Adam>`_.

.. _config_general:

General options
---------------
These are not in a section, but at the top level of the file.

**Speed and accuracy**

.. list-table::
    :widths: 22 14 18 46
    :header-rows: 1

    * - Key
      - Type
      - Default
      - Description
    * - ``n_steps``
      - int
      - 25
      - Number of steps (iterations) of the optimization. Use more if the histogram is not good yet, for example 40 with oxygen diffusion.
    * - ``fast_mode``
      - bool
      - automatic
      - Much faster method for collimated projectors without scattering, see :ref:`fast_mode`. By default, it is used if the setup is
        compatible, the pixels fit to the voxels, and the options below do not ask for something else. ``true``: stop with an error if it cannot be used. ``false``:
        never use it.
    * - ``filter_radon``
      - bool
      - fast mode: ``true``, otherwise ``false``
      - Disable all pixels whose rays never hit the target. It needs less time and memory, so it is also recommended without the fast mode. By default, it is not used together with
        ``projector.patterns`` and ``--forward_mode``. See :ref:`performance_filter_radon`.
    * - ``spp_filter_radon``
      - int
      - 4
      - Number of rays per pixel to find these pixels. Not used in the fast mode, which finds them directly from the voxels of the target.
    * - ``filter_corner``
      - section
      - none
      - Disable the pixels which hit the corners of a square vial, see :ref:`below <config_filter_corner>`.
    * - ``spp``
      - int
      - 4, fast mode: 1
      - Number of rays per pixel for the dose during the optimization. Usually, this is the only one of the three which you need, see :ref:`config_spp`.
    * - ``spp_grad``
      - int
      - ``spp``
      - Number of rays per pixel for the gradient, see :ref:`config_spp`.
    * - ``spp_ref``
      - int
      - 2 * ``spp``, fast mode: 1
      - Number of rays per pixel for the final dose, see :ref:`config_spp`.
    * - ``regular_sampling``
      - bool
      - ``false``, fast mode: ``true``
      - Use one ray from the center of each pixel instead of random positions. ``spp``, ``spp_grad`` and ``spp_ref`` are ignored. See :ref:`regular_sampling`.
    * - ``ray_order``
      - text
      - ``"auto"``
      - Order in which the rays are traced without the fast mode: ``pattern`` (one pattern after the other), ``slice`` (one row of all patterns after the other) or ``auto`` (``slice`` for more than
        about 100 x 100 x 100 voxels). It only changes the speed, see :ref:`performance_ray_order`.
    * - ``transmission_only``
      - bool
      - ``true``
      - Ignore the light which is reflected by the surfaces of the vial.
    * - ``max_depth``
      - int
      - 6, ``double_cylindrical``: 8, scattering: 10000
      - Maximum number of events of a ray, where an event is a surface or a scattering event. Without scattering, 3 is sufficient for a single vial.
        ``double_cylindrical`` needs at least 7, because the ray passes 6 surfaces before it reaches the resin behind the inner vial. -1: no limit.
        In a scattering resin, light which crosses the vial is scattered at least :math:`\sigma_s \cdot d` times on average (:math:`d` is the size of the resin), and some rays need many more events. So there is
        practically no limit by default. A lower limit is only faster if it is so low that a part of the dose is missing, because ``rr_depth`` stops the weak rays anyway. There is a warning if your value is too small.
    * - ``max_depth_ref``
      - int
      - 16, scattering: 10000
      - The same for the final dose.
    * - ``rr_depth``
      - int
      - 6, ``double_cylindrical``: ``max_depth``
      - After this number of events, weak rays can be stopped randomly ("Russian roulette"). It is disabled if it is not smaller than ``max_depth``.
    * - ``rr_depth_ref``
      - int
      - 8
      - The same for the final dose.
    * - ``progressive``
      - bool
      - ``false``
      - For scattering resins: only use 3 events per ray for the first 5 steps, so the first steps ignore almost all of the scattering.

**Physics and output**

.. list-table::
    :widths: 22 14 18 46
    :header-rows: 1

    * - Key
      - Type
      - Default
      - Description
    * - ``time``
      - seconds
      - 1
      - Exposure time. It only scales the values of the patterns: twice the time needs half of the intensity.
    * - ``final_sensor``
      - section
      - ``sensor``
      - Another volume for the final dose, see :ref:`config_sensor`.
    * - ``physical_model``
      - section
      - none
      - Include an inhibitor like oxygen, see :ref:`below <config_physical_model>`.
    * - ``print_time``
      - seconds
      - none
      - Duration of the print for the diffusion of the inhibitor. **Required** for ``inhibitor_diffusion``, and only used there.
    * - ``psf_analysis``
      - list
      - none
      - Only trace the light of single pixels instead of an optimization, see :ref:`below <config_psf_analysis>`.
    * - ``export_wasserstein_distance``
      - bool
      - ``false``
      - Also save the Wasserstein distance between the doses of the object and the volume outside in ``output_metrics.json``. This is slow for large volumes.
    * - ``output``
      - text
      - folder of the config
      - Folder for all results. It is created if it does not exist.

.. _config_filter_corner:

filter_corner
~~~~~~~~~~~~~
Do not use the pixels whose rays hit the vial close to a corner. This option is mainly for the :ref:`square vial <config_vial_square>`, where it is explained with a drawing:

.. code-block:: json

    "filter_corner": {"radius": 0.2}

Pixels which do not hit the vial are also disabled. For other types of vials, ``dist`` is **required**. ``filter_corner`` can be combined with ``filter_radon``.

.. _config_physical_model:

physical_model
~~~~~~~~~~~~~~
By default, the dose is the absorbed light. A physical model calculates the polymerization from the light and an inhibitor. See :ref:`oxygen_inhibition`.

.. list-table::
    :widths: 22 14 18 46
    :header-rows: 1

    * - Key
      - Type
      - Default
      - Description
    * - ``type``
      - text
      - **required**
      - ``inhibitor``, or ``inhibitor_diffusion`` which includes the diffusion of the inhibitor.
    * - ``diffusion_coefficient``
      - length²/s
      - **required**
      - ``inhibitor_diffusion``: diffusion coefficient of the inhibitor.
    * - ``number_time_steps``
      - int
      - **required**
      - ``inhibitor_diffusion``: number of rotations of the vial during the print, see :ref:`oxygen_time_steps`.
    * - ``inhibitor_init``
      - text
      - 1 everywhere
      - ``.npy`` file with the concentration at the start, as an array of the shape (``resz``, ``resy``, ``resx``, 1) of the sensor.

It cannot be combined with ``surface_aware``, and a ``final_sensor`` needs the same number of voxels as the ``sensor``.

.. _config_psf_analysis:

psf_analysis
~~~~~~~~~~~~
This is a list of pixels. Their light is simulated and saved in ``final.exr``. There is no optimization. It is useful to calibrate a projector, see
:ref:`projector_calibration`.

.. code-block:: json

    "psf_analysis": [
        {"x": 200, "y": 200, "index_pattern": 0, "intensity": 1.0},
        {"x": 300, "y": 200, "index_pattern": 0, "intensity": 1.0}
    ]

All four entries are **required**: ``x`` and ``y`` are the column and the row of the pixel, ``index_pattern`` is the number of the pattern (all of them start at 0), and
``intensity`` is the value of the pixel. If the same pixel is in the list more than once, the values are added.

The rays are distributed over the whole area of each pixel, so the :ref:`fast mode <fast_mode>` is not used. By default, there are 10000 rays per pixel. Increase ``spp_ref`` if the result is
still noisy.

.. _config_spp:

Rays per pixel: spp, spp_grad and spp_ref
-----------------------------------------
**Recommendation: only set** ``spp``. The other two follow automatically: ``spp_grad`` has the same value, and ``spp_ref`` is twice as large.

.. code-block:: json

    "spp": 16

This is the same as ``"spp": 16, "spp_grad": 16, "spp_ref": 32``. If you set them yourself, do not use lower values than ``spp``.

*spp* means *samples per pixel*: the number of rays which are traced for each pixel of each pattern. The rays have random positions in the pixel, random directions in the
aperture of a lens, and are scattered randomly. More rays give less noise, but the time is proportional to them.

.. list-table::
    :widths: 14 40 46
    :header-rows: 1

    * - Key
      - Used for
      - If it is too low
    * - ``spp``
      - The dose in each step of the optimization
      - The loss is noisy, so the optimization does not converge well.
    * - ``spp_grad``
      - The gradient in each step, i.e. how each pixel has to change
      - The patterns are noisy.
    * - ``spp_ref``
      - Only the dose at the end: ``final.exr``, the histogram, the IoU and the threshold
      - The patterns do not change, but the result looks worse than it is.

The final dose is calculated only once, so a higher ``spp_ref`` costs almost no time. A low value is misleading: a small benchy in a scattering resin with
``spp`` = ``spp_grad`` = 16 has a reported IoU of 1.0 with ``spp_ref`` = 16, but only 0.92 with ``spp_ref`` = 1. These are the same patterns.

**Which value?**

.. list-table::
    :widths: 60 40
    :header-rows: 1

    * - Setup
      - ``spp``
    * - Collimated projector without scattering
      - Do not specify it. The :ref:`fast mode <fast_mode>` uses 1 for all three.
    * - Lens or telecentric projector, or ``"transmission_only": false``
      - At least 10
    * - Scattering resin
      - 16 or more

To check if a value is sufficient, simulate the final patterns again with a much higher ``spp_ref``, see :ref:`forward_projection`. If the histogram is the same, it was
sufficient.

If you do not specify ``spp`` and the fast mode is not used, it is 4.

.. _config_complete:

Complete example
----------------
This is the minimal configuration with all common options written out. All values are the defaults, so the result is the same.

.. code-block:: json

    {
        "target": {
            "filename": "benchy.ply",
            "size": 4.0,
            "box_center_x": 0,
            "box_center_y": 0,
            "box_center_z": 0,
            "scale_and_center": true
        },
        "vial": {
            "type": "cylindrical",
            "r_int": 7,
            "r_ext": 8,
            "height": 40,
            "ior": 1.5,
            "ior_surrounding": 1.0,
            "medium": {
                "ior": 1.4849,
                "extinction": 0.054,
                "albedo": 0.0
            }
        },
        "projector": {
            "type": "collimated",
            "n_patterns": 400,
            "resx": 400,
            "resy": 400,
            "pixel_size": 0.02,
            "motion": "circular",
            "clockwise": false,
            "distance": 20
        },
        "sensor": {
            "type": "dda",
            "scalex": 2.28,
            "scaley": 3.52,
            "scalez": 4.4,
            "film": {
                "type": "vfilm",
                "resx": 114,
                "resy": 176,
                "resz": 220,
                "surface_aware": false
            }
        },
        "loss": {
            "type": "threshold",
            "tl": 0.8,
            "tu": 0.95,
            "K": 2,
            "weight_object": 1,
            "weight_void": 1,
            "weight_limit": 1
        },
        "optimizer": {
            "type": "linear_lbfgs",
            "m": 5
        },
        "n_steps": 25,
        "fast_mode": true,
        "filter_radon": true,
        "transmission_only": true,
        "max_depth": 6,
        "time": 1.0
    }

- **target:** the longest side of the benchy is 4 mm, and its center is the center of the vial.
- **vial:** a glass vial in air, with a resin which only absorbs light.
- **projector:** 400 patterns with 400 x 400 pixels. The image is 400 * 0.02 mm = 8 mm wide.
- **sensor:** the voxels have a size of 2.28 mm / 114 = 0.02 mm, the same as the pixels.
- **loss:** the dose is above 0.95 in the object, and below 0.8 outside of it.
- **fast_mode:** there is one ray per pixel, so ``spp`` and ``regular_sampling`` are not needed.

You can download the :download:`minimal configuration <resources/example_config.json>`, and another :download:`complete example <resources/example_config_full.json>` of the
same print, with 100 patterns, 30 steps, and a cube of 200 x 200 x 200 voxels.

Limitations
-----------

The command line is a simple way to run an optimization, so it only supports the options on this page. For more advanced usage, use the Python API and write your
own optimization. See the :ref:`tutorials` section.
