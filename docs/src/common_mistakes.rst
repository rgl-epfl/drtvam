.. _common_mistakes:

Common mistakes
===============

**The easiest solution: do not specify the** ``sensor``. Then Dr.TVAM chooses it automatically, and the first two mistakes cannot happen:

- the voxels are cubes, and exactly as large as the pixels,
- the sensor contains the whole target, and it is 10% larger.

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

More generally, only specify values which you want to change. All other options have reasonable defaults, see :ref:`basic_usage`.

Some configurations run without any error, but the patterns do not work well in a real print. Dr.TVAM checks the configuration before
the optimization, and prints a warning:

.. code-block:: text

    Warning: The target is larger than the sensor in z, so a part of it is ignored.

A warning never stops the optimization. If you know what you do, you can ignore it.

.. list-table::
    :widths: 22 40 38
    :header-rows: 1

    * - Topic
      - What to check
      - Automatic ``sensor``
    * - :ref:`Pixels and voxels <mistake_voxels>`
      - Voxels are cubes, and as large as a pixel (or 2, 3, ... times larger)
      - Always correct
    * - :ref:`Target <mistake_target>`
      - It fits into the sensor and into the vial, and refraction allows light from all angles
      - It always fits into the sensor. Check the vial.
    * - :ref:`Projector <mistake_projector>`
      - It is wide and high enough to illuminate the whole target
      - Please check
    * - :ref:`Number of rays <mistake_spp>`
      - ``spp`` is at least 10 for lenses and for reflections
      - Please check
    * - :ref:`Vial <mistake_vial>`
      - The vial is not ``index_matched``, and occlusions are not in the way
      - Please check
    * - :ref:`Oxygen diffusion <oxygen_sensor>`
      - Only with ``inhibitor_diffusion``: there is enough resin around the target
      - Always correct
    * - :ref:`Memory <mistake_memory>`
      - The optimization fits on the GPU
      - Please check

What does the message mean?
---------------------------

.. list-table::
    :widths: 55 45
    :header-rows: 1

    * - Message
      - Solution
    * - ``The configuration is not complete. Please add ...``
      - :ref:`Add the missing values <mistake_incomplete>`
    * - ``The option ... does not exist and is ignored. Did you mean ...``
      - Correct the name of the option, see the :ref:`list of all options <basic_usage>`
    * - ``The voxels of the sensor are not cubes ...``
      - :ref:`Remove the sensor, or change its size <mistake_voxels>`
    * - ``The pixels of the projector ... do not fit to the voxels of the sensor ...``
      - :ref:`Remove the sensor, or change its size <mistake_voxels>`
    * - ``ALIASING: the pixels and the voxels do not have the same size!``
      - :ref:`Remove the sensor, or change its size <mistake_voxels>`
    * - ``ALIASING: the rows of pixels are exactly between two slices of the sensor!``
      - :ref:`Use an even number of rows and slices <mistake_voxels>`
    * - ``The target is larger than the sensor in ...``
      - :ref:`Remove the sensor, or make it larger <mistake_target>`
    * - ``The sensor is too small in ... for the diffusion of the inhibitor ...``
      - :ref:`Remove the sensor, or make it larger <oxygen_sensor>`
    * - ``The target is not completely within the resin of the vial.``
      - :ref:`Use a smaller target, or move it <mistake_target>`
    * - ``The target has a radius of ... Due to refraction, the light does not reach the outer part ...``
      - :ref:`Use a smaller target, or an index matching bath <mistake_target>`
    * - ``The projector is not wide enough. The target is cut off ...`` or ``The projector is not high enough ...``
      - :ref:`Increase resx or resy, or remove the crop <mistake_projector>`
    * - ``The projector is of the type 'lens' with a low 'spp' ...``
      - :ref:`Increase spp <mistake_spp>`
    * - ``'transmission_only' = false with a low 'spp' ...``
      - :ref:`Increase spp <mistake_spp>`
    * - ``'regular_sampling' always uses one ray per pixel ...``
      - :ref:`Remove regular_sampling, or spp <mistake_spp>`
    * - ``The vial is 'index_matched' ...``
      - :ref:`Use cylindrical with ior_surrounding <mistake_vial>`
    * - ``The vial contains occlusions ...``
      - :ref:`Check their position <mistake_vial>`
    * - ``The optimization needs roughly ... GB of memory ...``
      - :ref:`Use filter_radon, or a smaller problem <mistake_memory>`

``The fast mode is not used because of ...`` is not a mistake. It lists the reasons, see :ref:`fast_mode`.

.. _mistake_incomplete:

Incomplete configuration
------------------------

Values which describe your real printer and resin do not have a default. If one is missing, Dr.TVAM stops and lists all of them:

.. code-block:: text

    ValueError: The configuration is not complete. Please add
      - 'target.size': length of the longest side of the target
      - 'vial.r_ext': outer radius of the vial
      - 'vial.medium.ior': refractive index of the resin
      - 'vial.medium.extinction': extinction coefficient of the resin (absorption and scattering)

Measure these values, do not guess them. A wrong value leads to patterns which look good in the simulation, but fail in the print.
See :ref:`real_world_examples` and :ref:`projector_calibration` for how we measure them.

.. _mistake_voxels:

Pixels and voxels
-----------------

This is only relevant if you specify the ``sensor``.

The size of a voxel is ``scalex / resx`` of the sensor (the same for y and z). The size of a pixel is ``pixel_size`` of the projector.

- **Use the same size for both**, or voxels which are 2, 3, ... times larger than a pixel. Otherwise some slices get more pixel rows than
  others, which can cause :ref:`stripes <regular_sampling>`. This is most important for ``"fast_mode": true`` and ``"regular_sampling":
  true``, because there is only one ray per pixel. Hence, a large ``ALIASING`` warning is printed at the start and at the end of the
  optimization. If you do not specify any of them, Dr.TVAM uses the slower general implementation with several rays per pixel for such a sensor.
- **Use an even number of pixel rows and slices** (``resy`` of the projector, ``resz`` of the sensor), or an odd number for both. Otherwise
  the rows are exactly between two slices. This is only a problem for ``regular_sampling`` without the fast mode.
- **Use cubes as voxels.** Other shapes are possible, but usually it is a typing error in ``scalex``, ``scaley``, ``scalez`` or the resolution.

If you only want to change the size, specify only ``scalex``, ``scaley`` or ``scalez``. The resolution is then chosen such that a voxel is
as large as a pixel. Use an even multiple of ``pixel_size``, because the number of voxels is always even:

.. code-block:: json

    "sensor": {"scalex": 5, "scaley": 5, "scalez": 5}

.. _mistake_target:

Size and position of the target
-------------------------------

- **The sensor has to contain the whole target.** Everything outside of the sensor is ignored in the optimization. This cannot happen if you
  do not specify the ``sensor``.
- **The target has to be within the resin.** This includes ``box_center_x``, ``box_center_y`` and ``box_center_z`` of the target.
- **The radius of the target should be smaller than** ``r_ext / n`` for cylindrical vials, where ``n`` is the refractive index of the resin
  divided by ``ior_surrounding``. Refraction bends the rays towards the center, so even the outermost ray, which just touches the vial,
  passes the axis at this distance. Resin farther outside does not get light from all angles, and its dose is lower.

For example, a vial with ``r_ext`` = 8 mm and a resin with a refractive index of 1.5 has a limit of 8 mm / 1.5 = 5.3 mm. If you need more, use
a vial in an index matching bath and set ``ior_surrounding``.

.. _mistake_projector:

Size of the projector
---------------------

The projector has to illuminate the whole target from each angle. Dr.TVAM checks which pixels see the target, and prints a warning if it is cut off at the edge of the image:

.. code-block:: text

    Warning: The projector is not wide enough. The target is cut off at the left or right edge in 92% of the patterns, so its outer parts only get
    light from the other angles. For simple targets this can be sufficient, so check the final dose. The projector covers x from -6.6 to 6.192, and the target reaches up to 7.071 from the axis of rotation. ...

The outer parts of the target then only get light from some of the angles. For simple targets, the optimization can compensate this, but complex ones can get a lower quality. If possible, increase
``resx`` or ``resy``.

**Cylindrical vials:** the target appears larger from the outside. Hence, the projector has to be ``n`` times wider than the target:

.. code-block:: text

    resx * pixel_size >= 2 * n * (radius of the target)
    resy * pixel_size >= height of the target

The default is 400 x 400 pixels. This is not adapted to the target, so increase ``resx`` and ``resy`` for a larger target or for smaller pixels.
It never has to be wider than the vial, i.e. ``2 * r_ext``.

**Square vials:** the corners of a square target are farther away from the axis than its sides. For example, a cube of 10 mm needs 14.1 mm if it is rotated by 45 degrees, and 15.1 mm with the
refraction of a cuvette with a width of 12.42 mm. So a projector which is as wide as the vial is not always sufficient.

**Crop:** if you use ``cropx`` and ``cropy``, the cropped region has to be large enough. Because of the rotation, the target has to fit on both sides
of the axis of rotation. Usually, a crop is not needed: ``filter_radon`` already disables all pixels which do not see the target.

.. _mistake_spp:

Number of rays
--------------

.. list-table::
    :widths: 45 55
    :header-rows: 1

    * - Setup
      - Recommendation
    * - Collimated projector, no scattering, no reflections
      - Do not specify ``spp``, the :ref:`fast mode <fast_mode>` uses one ray per pixel
    * - ``lens`` or ``telecentric`` projector with an ``aperture_radius``
      - ``spp`` of at least 10, because the rays have to sample the aperture (an LED, for example). The default is 4.
    * - ``"transmission_only": false``
      - ``spp`` of at least 10, because each ray is randomly reflected or transmitted
    * - ``"regular_sampling": true``
      - It always uses one ray per pixel, so ``spp``, ``spp_ref`` and ``spp_grad`` are ignored

Only set ``spp``, then ``spp_grad`` and ``spp_ref`` get a good value automatically. If ``spp_ref`` is lower than ``spp``, the final dose and the IoU look worse than the patterns really are.
See :ref:`config_spp` for an explanation, and the :doc:`performance tips <performance_tips>` for more details.

.. _mistake_vial:

Vial
----

- **Index matching:** a real vial is never perfectly index matched. The type ``index_matched`` ignores all surfaces. It is more accurate to use
  ``cylindrical`` with the refractive index of the bath as ``ior_surrounding``.
- **Occlusions:** the target must not intersect an occlusion. Resin in the shadow of an occlusion gets less light, so check the final dose there.

.. _mistake_memory:

Memory
------

There is a warning if the optimization needs more than about 8 GB of memory. The optimization still starts, but it can stop with an ``out of
memory`` error. If the :ref:`fast mode <fast_mode>` is not used, it is often enough to enable

.. code-block:: json

    "filter_radon": true

With the fast mode, this is already the default. See :ref:`performance_memory` for the rule of thumb and for more options.
