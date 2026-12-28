.. _common_mistakes:

Common mistakes
===============

Some configurations run without any error, but the patterns do not work well in a real print. Dr.TVAM checks the configuration before
the optimization, and prints a warning:

.. code-block:: none

    Warning: The target is larger than the sensor in z, so a part of it is ignored.

A warning never stops the optimization. If you know what you do, you can ignore it.

.. list-table::
    :widths: 28 72
    :header-rows: 1

    * - Topic
      - What to check
    * - :ref:`Pixels and voxels <mistake_voxels>`
      - Voxels are cubes, and as large as a pixel (or 2, 3, ... times larger)
    * - :ref:`Target <mistake_target>`
      - It fits into the sensor and into the vial, and refraction allows light from all angles
    * - :ref:`Projector <mistake_projector>`
      - It is wide and high enough to illuminate the whole target
    * - :ref:`Number of rays <mistake_spp>`
      - ``spp`` is at least 10 for lenses and for reflections
    * - :ref:`Vial <mistake_vial>`
      - The vial is not ``index_matched``, and occlusions are not in the way

.. _mistake_voxels:

Pixels and voxels
-----------------

The size of a voxel is ``scalex / resx`` of the sensor (the same for y and z). The size of a pixel is ``pixel_size`` of the projector.

- **Use the same size for both**, or voxels which are 2, 3, ... times larger than a pixel. Otherwise some slices get more pixel rows than
  others, which can cause :ref:`stripes <regular_sampling>`. This is most important for ``fast_mode`` and ``regular_sampling``, because
  there is only one ray per pixel. Hence, a large ``ALIASING`` warning is printed at the start and at the end of the optimization.
- **Use an even number of pixel rows and slices** (``resy`` of the projector, ``resz`` of the sensor), or an odd number for both. Otherwise the rows are exactly
  between two slices. This is only a problem for ``regular_sampling``.
- **Use cubes as voxels.** Other shapes are possible, but usually it is a typing error in ``scalex``, ``scaley``, ``scalez`` or the resolution.

.. _mistake_target:

Size and position of the target
-------------------------------

- **The sensor has to contain the whole target.** Everything outside of the sensor is ignored in the optimization.
- **The target has to be within the resin.** This includes ``box_center_x``, ``box_center_y`` and ``box_center_z`` of the target.
- **The radius of the target should be smaller than** ``r_ext / n`` for cylindrical vials, where ``n`` is the refractive index of the resin
  divided by ``ior_surrounding``. Refraction bends the rays towards the center, so even the outermost ray, which just touches the vial,
  passes the axis at this distance. Resin farther outside does not get light from all angles, and its dose is lower.

For example, a vial with ``r_ext`` = 8 mm and a resin with a refractive index of 1.5 has a limit of 8 mm / 1.5 = 5.3 mm. If you need more, use
a vial in an index matching bath and set ``ior_surrounding``.

.. _mistake_projector:

Size of the projector
---------------------

The projector has to illuminate the whole target from each angle. In a cylindrical vial, the target appears larger from the outside. Hence, the
projector has to be ``n`` times wider than the target:

.. code-block:: none

    resx * pixel_size >= 2 * n * (radius of the target)
    resy * pixel_size >= height of the target

If you use ``cropx`` and ``cropy``, the cropped region has to be large enough. Because of the rotation, the target has to fit on both sides of the
axis of rotation.

.. _mistake_spp:

Number of rays
--------------

.. list-table::
    :widths: 45 55
    :header-rows: 1

    * - Setup
      - Recommendation
    * - ``lens`` or ``telecentric`` projector with an ``aperture_radius``
      - ``spp`` of at least 10, because the rays have to sample the aperture (an LED, for example)
    * - ``"transmission_only": false``
      - ``spp`` of at least 10, because each ray is randomly reflected or transmitted
    * - ``"regular_sampling": true``
      - It always uses one ray per pixel, so ``spp``, ``spp_ref`` and ``spp_grad`` are ignored

See the :doc:`performance tips <performance_tips>` for more details.

.. _mistake_vial:

Vial
----

- **Index matching:** a real vial is never perfectly index matched. The type ``index_matched`` ignores all surfaces. It is more accurate to use
  ``cylindrical`` with the refractive index of the bath as ``ior_surrounding``.
- **Occlusions:** the target must not intersect an occlusion. Resin in the shadow of an occlusion gets less light, so check the final dose there.
