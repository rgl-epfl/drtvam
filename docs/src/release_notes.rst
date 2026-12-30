Release notes
=============

Being an experimental research framework, Dr.TVAM does not strictly follow the
`Semantic Versioning <https://semver.org/>`_ convention. That said, we will
strive to document breaking API changes in the release notes below.

Dr. TVAM 0.10.0
---------------
*Unreleased*

- **Short configuration files:** only the values of your object, resin, vial and projector are required, everything else has a default. See :ref:`basic_usage`.

  - The ``sensor`` can be omitted. Then, the voxels are as large as the pixels, and the volume is 10% larger than the target. If only the size or the resolution is specified, the other one is calculated.
  - If a required value is missing, the error lists all of them.
  - ``opt_config.json`` in the output directory contains the defaults, too.

- **Breaking change**: some defaults are different. Configurations which specify these options are not affected.

  .. list-table::
      :header-rows: 1

      * - Option
        - Before
        - Now
      * - ``fast_mode``
        - (new)
        - automatic, see below. So without ``spp``, ``spp_ref`` and ``spp_grad`` there is one ray per pixel, instead of 4 (16 for the final dose)
      * - ``spp_ref`` without the fast mode
        - 16
        - 2 * ``spp``
      * - ``n_steps``
        - 40
        - 25
      * - ``filter_radon``
        - ``false``
        - ``true`` with the fast mode, except for existing patterns. Otherwise ``false``
      * - ``projector.n_patterns``
        - 1000
        - 400
      * - ``projector.resx``, ``projector.resy``
        - 256
        - 400
      * - ``loss.tl`` of the thresholded loss
        - 0.9
        - 0.8
      * - ``loss.type`` with a ``physical_model``
        - ``threshold``, which was an error
        - ``threshold_inhibitor``
      * - ``max_depth`` for a ``double_cylindrical`` vial
        - 6, which was too small for the resin behind the inner vial
        - 8
      * - ``target.size``
        - 1
        - required

- Add a fast mode which is more than 15x faster than version 0.9 for collimated projectors and vials without scattering. It is used automatically if the setup is compatible, and if the configuration does not ask for something else (e.g. ``spp`` > 1). ``"fast_mode": false`` disables it, and with ``true`` there is an error if it cannot be used. See :ref:`fast_mode`.
- The documentation is reorganized. New are a :ref:`reference of all options <basic_usage>` with figures of all vials and projectors, :ref:`recipes <config_recipes>`, and a guide for :ref:`oxygen inhibition <oxygen_inhibition>`. All :ref:`publications <references>` are linked with their repositories.
- The documentation contains the :ref:`license <license>`: Dr.TVAM is strictly for academic, non-commercial use.
- Fix the inhibitor which leaked out of the sensor with ``inhibitor_diffusion``. Voxels close to the edges polymerized much too early. Now nothing diffuses through the edges, as if they were made of glass. The automatic sensor is larger with diffusion, and there is a warning if a specified sensor is too small. See :ref:`oxygen_sensor` and `[#85] <https://github.com/rgl-epfl/drtvam/pull/85>`_.
- Fix five problems with scattering resins:

  - The dose was ``NaN`` for strong scattering, if a ray had many scattering events (``max_depth`` around 40 or more with 10 events per mm).
  - The dose was too low in cylindrical and index matched vials. They are open at the top and the bottom, and a scattered ray which did not hit the wall was deleted, although it would have been scattered again. The effect is
    small for strong forward scattering, but large otherwise. With 10 scattering events per mm in a vial with a radius of 2.5 mm, 0.3% of the dose was missing for :math:`g=0.986`, 8% for :math:`g=0.9` and 30% for isotropic scattering.
  - By default, a ray disappeared after 6 events (``max_depth``). So the dose was too low if ``max_depth`` was not specified. With 10 scattering events per mm, 90% of the dose was missing. Now, there is
    practically no limit for scattering resins, and there is a warning if your own ``max_depth`` is too small.
  - With a surface-aware sensor, a part of the dose was assigned to the wrong side of the surface.
  - The gradient with respect to the extinction was ``NaN`` in the first case, and the forward mode of the integrator did not work.
- Update the two Python notebooks. They did not work any more with the current version, and are tested now.
- Two efficiencies: the pattern efficiency :math:`\rho` only considers the pixels which see the object, and the total efficiency :math:`\eta` all pixels of the DMD. **Before, the total efficiency was called pattern efficiency.** ``efficiency`` in ``output_metrics.json`` is still the total efficiency. See :ref:`efficiency`.
- ``filter_corner.dist`` is half of ``w_ext`` by default for square vials.
- The documentation explains ``spp``, ``spp_grad`` and ``spp_ref``. Usually, only ``spp`` is needed, see :ref:`config_spp`.
- ``filter_radon`` is much faster with the fast mode, needs less memory, and prints how many pixels are active. The pixels are determined from the voxels of the target instead of its mesh.
- Faster simulations without the fast mode: the rays are traced in another order. With one ray per pixel and 400 x 400 x 400 voxels, a complete optimization is 1.6x (glass vial) to 2.9x (index matched) faster. With several rays per pixel or scattering, there is almost no difference. It can be changed with ``ray_order``. See :ref:`performance_ray_order` and `[#80] <https://github.com/rgl-epfl/drtvam/pull/80>`_ by ``lnuic``.
- Optimizations without random rays (fast mode, or ``regular_sampling`` with a collimated projector and without scattering) are 1.5x to 1.7x faster with the same result. The optimizer needs two instead of three simulations per step, see :ref:`optimizer`.
- Saving large patterns is faster, and needs less than half of the memory (RAM). With 600 patterns of 768 x 1024 pixels, the program needed 13 to 27 s, and now 6 s. The reason were large copies of the patterns, for which Linux needed many seconds if the free memory was fragmented. The memory of the optimizer is also freed before, so there is no ``out of memory`` error of the GPU anymore after the optimization has finished.
- Add a :ref:`comparison with other software <performance_comparison>`.
- Warnings are yellow and red in the terminal. Set the environment variable ``NO_COLOR=1`` to disable the colors.
- The warning about a projector which is not wide enough is exact for all vials now, because it uses the pixels which see the target. It contains the number of affected patterns.
- Warn about options which do not exist, and suggest the right name. Before, most typing errors were ignored without a message.
- Warn if an optimization probably needs more than 8 GB of memory. A slightly smaller setup can need only half of it, see :ref:`performance_memory`.
- Fix a crash at the end of an optimization, if the ``fov`` of a ``lens`` projector is specified instead of ``pixel_size``.
- ``pixel_size`` can also be an integer, and ``-Dsection.key=value`` also works if the section is not in the configuration file.
- **Requires Mitsuba 3.10 and Dr.Jit 1.6.** Hence, also Python 3.10, and for the GPU an NVIDIA driver of version 535 or newer. In your own scripts, replace ``vertex_positions`` of a mesh by ``positions``.
- With Mitsuba 3.10, ``mi.render`` returns the content of the film. Hence, call ``integrator.render(scene, spp=...)`` directly for the ``radon`` and the ``corner`` integrator, because their result is not a volume.
- Fix rays which got stuck in one row of voxels, if they enter the volume exactly on a grid line.
- ``true`` and ``false`` can be used for overrides in the command line, for example ``-Dfast_mode=true``. Before, ``false`` was interpreted as a non-empty string and hence as true.
- Reorganize the :doc:`performance tips <performance_tips>`.
- Many new tests, which compare the simulation with analytic results and with an independent simulation: refraction, total reflection, occlusions, transparent objects, reflections, and projectors with a large aperture. Each length is also tested with a 10x smaller and a 10x larger value. The simulation is correct for all of them, but the tests found some other problems, which are fixed now:

  - ``psf_analysis``: only a few rays per pixel were used by default, so the result was very noisy, and with the fast mode a pixel had no width. Now, 10000 rays are the default. ``patterns.npz`` was wrong if a pixel was in the list twice, and a negative position selected another pixel.
  - The program crashed if no light reached the sensor.
  - The resin of large vials or targets, for example with micrometers as unit, was only 40 high by default. Now, the default ``height`` is adapted to them.
  - The dose of surface-aware sensors was wrong if a part of the target was outside of the resin, for example within a transparent occlusion. In this case, ``filter_radon`` also kept too many pixels.
  - A low absorption (less than 0.001 per voxel) had rounding errors.
- Values which are not possible lead to an error with an explanation, for example an inner radius which is larger than the outer one, or a projector inside of the vial. The same applies to a target which is smaller than a voxel. There is also a warning if the resin absorbs too much light. See :ref:`common_mistakes`.
- Faster export: all files are written in parallel in the background, ``patterns.npz`` is compressed with all CPU cores, and the histogram is calculated on the GPU. The command still waits until all files are complete, and prints a message.
- ``save_vol`` also works for volumes without an axis for the channels.
- ``fast_mode`` distributes the light of a pixel to all slices which it overlaps. This avoids horizontal stripes if the pixels do not fit to the voxels. See :ref:`regular_sampling` and `[#18] <https://github.com/rgl-epfl/drtvam/issues/18>`_.
- Warn about common mistakes in the configuration, for example if the target does not fit into the sensor, or if the projector is not wide enough. There is a large warning if the pixels do not fit to the voxels and there is only one ray per pixel (``fast_mode`` or ``regular_sampling``). See :ref:`common_mistakes` and `[#76] <https://github.com/rgl-epfl/drtvam/issues/76>`_.
- Add a new optional parameter ``projector.max_pattern_value`` to set an upper bound on the pattern intensity. It can help reduce sparsity and increase energy efficiency of the patterns. See `[#79] <https://github.com/rgl-epfl/drtvam/pull/79>`_.
- The loss option ``weight_sparsity`` is deprecated and now raises a warning. Use ``projector.max_pattern_value`` instead. See `[#79] <https://github.com/rgl-epfl/drtvam/pull/79>`_.
- Standard LBFGS optimizer is now available and a few related bugs are fixed. See `[#79] <https://github.com/rgl-epfl/drtvam/pull/79>`_.
- **Breaking change**: ``"optimizer": {"type": "lbfgs"}`` now selects the standard L-BFGS optimizer, which can be slower. Previously it selected linear L-BFGS. Use ``"type": "linear_lbfgs"`` (or omit the optimizer, as it is the default) to keep the old behavior. Optimizer parameters from the config are now passed to the optimizer, and unknown optimizer types raise an error. See `[#79] <https://github.com/rgl-epfl/drtvam/pull/79>`_.
-  Small fix in `filter_radon` for attenuation and reflections. See `[#84] <https://github.com/rgl-epfl/drtvam/pull/84>`_.
- `resx` and `resy` were swapped in the volumetric film. See `[#83] <https://github.com/rgl-epfl/drtvam/pull/83>`_.
- Energy was not preserved when rays entered a medium. Now we use `mi.BSDFContext(mi.TransportMode.Importance)`. See `[#81] <https://github.com/rgl-epfl/drtvam/pull/81>`_.
  The dose in the resin is larger by the square of its refractive index than before, for example 2.25 times for 1.5. The distribution of the dose is the same.

Dr. TVAM 0.9.0
--------------
*August 11, 2026*

- Upgrade to Mitsuba 3.9.1 and Dr.Jit 1.5.0 which led to 21% performance gains in optimization.
- Introduction of Metal backend following Mitsuba. Now it's possible to run optimization on Apple Silicon GPUs. See `[#75] <https://github.com/rgl-epfl/drtvam/pull/75>`_

Dr. TVAM 0.8.1
--------------
*May 06, 2026*

- Fix some bugs and add more documentation

Dr. TVAM 0.8.0
--------------
*April 07, 2026*

- Add more flexible way to include a physical model. See `[#69] <https://github.com/rgl-epfl/drtvam/pull/69>`_
- No documentation added yet but one example how to use it, is given here: https://github.com/EPFL-LAPD/The-Pandoro-Effect-in-Tomographic-Volumetric-Additive-Manufacturing

Dr. TVAM 0.7.0
--------------
*January 17, 2026*

- Export target dose to histogram. It calculates how much energy is deposit with the optimized patterns. See `[#67] <https://github.com/rgl-epfl/drtvam/pull/67>`_
- Add more documentation about performance tips


Dr. TVAM 0.6.0
--------------
*November 19, 2025*

- Option to disable scaling of the `target.ply` with `scale_and_center=false`. Default is `true` as before. See `[this commit] <https://github.com/rgl-epfl/drtvam/commit/30dcf2b83013f0c0904bc58a72afe8e7025f928f>`_
- Introduce a `output_metrics.json` which provides some numerical metrics to judge final optimization quality. `[#54] <https://github.com/rgl-epfl/drtvam/pull/54>`_
- Apply `max_depth`,`rr_depth` also to radon integrator (important for `filter_radon`). See `[#56] <https://github.com/rgl-epfl/drtvam/pull/56>`_
- Add vial option `surrounding_ior` to specifiy a medium around the vial (such as water index around a glass vial). `[#58] <https://github.com/rgl-epfl/drtvam/pull/58>`_



Dr. TVAM 0.5.0
--------------
*August 13, 2025*

- Introduce support for Mitusba 3.7.0 `[#50] <https://github.com/rgl-epfl/drtvam/pull/50>`_

Dr. TVAM 0.4.0
--------------
*August 6, 2025*

- Change the intensity normalization of lens projector `[#47] <https://github.com/rgl-epfl/drtvam/pull/47>`_. It uses now the same normalization as the telecentric and collimated projectors.
- Introduce forward mode to just project patterns instead of optimizing `[#46] <https://github.com/rgl-epfl/drtvam/pull/46>`_. For example: ``drtvam new_conditions/config.json --forward_mode --patterns old_conditions/patterns.npz``

Dr.TVAM 0.3.1
-------------
*August 4, 2025*

- Add `telecentric` imaging system as projector `[#39] <https://github.com/rgl-epfl/drtvam/pull/39>`_
- Add option to trace single pixels `[#39] <https://github.com/rgl-epfl/drtvam/pull/39>`_


Dr.TVAM 0.3.0
-------------
*July 11, 2025*

- Make occlusions more generic `[#27] <https://github.com/rgl-epfl/drtvam/pull/27>`_
- Introduce a generic cuvette via meshes `[#30] <https://github.com/rgl-epfl/drtvam/pull/30>`_
- Add option to move target file `[#26] <https://github.com/rgl-epfl/drtvam/pull/26>`_
- Minor fixes for surface aware discretization
- Some fixes for filter radon
- Improved histogram export
- Add double cyclindrical vials `[#37] <https://github.com/rgl-epfl/drtvam/pull/37>`_ 

Dr.TVAM 0.2.0
-------------
*March 7, 2025*

- Fixes to surface-aware discretization `[a3c6430] <https://github.com/rgl-epfl/drtvam/commit/a3c64302f78b3694fd65dd7cc683f852c2a8cb33>`_
- Adds a sparsity loss and weights to all loss terms `[b1f9c33] <https://github.com/rgl-epfl/drtvam/commit/b1f9c33a5d319157972711f224451cbab4a9beb1>`_
- Improved documentation `[29e055d] <https://github.com/rgl-epfl/drtvam/commit/29e055db98ee1ca18a4d051a61f403c64696fe19>`_

Dr.TVAM 0.1.0
-------------
*November 26, 2024*

- Initial release
