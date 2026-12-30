.. _integrator:

Integrators
===========

The integrator is the element that implements the *rendering* operation, i.e.
the forward simulation of the TVAM process. It starts light paths on the
projector, and computes their propagation in the scene until they reach the
sensor, and it then accumulates absorption on the sensor's film.

The command line selects the integrator automatically. Its parameters are
:ref:`general options <config_general>` of the configuration file. ``print_time``
is called ``time`` there, and ``sample_time`` and ``target_id`` are only
available in the Python API.

Volume integrator (``volumeintegrator``)
----------------------------------------

The main integrator that should be used to model the TVAM process and for
optimization is the ``volumeintegrator``. It is a custom integrator that is
specifically designed to compute the absorption map in the volumetric film. 

It can be loaded as a Mitsuba plugin:

.. code-block:: python

    integrator = mi.load_dict({
        'type': 'volumeintegrator',
        'print_time': 20.0,
    })

It takes the following parameters:

.. list-table::
    :widths: 18 14 18 50
    :header-rows: 1

    * - Key
      - Type
      - Default
      - Description

    * - ``sample_time``
      - ``bool``
      - ``False``
      - Flag that specifies if the time dimension should be sampled
        stochastically or not. If ``True``, the integrator will generate samples
        from each projector pixel at random angles, which allows to account for
        motion blur. Otherwise, each path will start at the discrete angles
        determined by the number of patterns in one rotation.

    * - ``regular_sampling``
      - ``bool``
      - ``False``
      - Whether light paths should start from the center of each projector pixel
        or not. By default, paths start from a random position within one pixel.

    * - ``ray_order``
      - ``str``
      - ``'auto'``
      - Order in which paths are traced: ``'pattern'`` (pattern by pattern),
        ``'slice'`` (projector row by row, all patterns of a row together) or
        ``'auto'``. Slice order keeps the dose writes of a projector in the GPU
        cache, which is faster for dose volumes that do not fit in it if there is
        only one path per pixel. ``'auto'``
        uses slice order when the dose volume is larger than
        ``ray_order_min_mb`` (4 MB by default). See :ref:`performance_ray_order`.

    * - ``print_time``
      - ``float``
      - 1.0
      - Total printing time, in seconds. This defines the total exposure time.

    * - ``target_id``
      - ``str``
      - ``'target'``
      - The ID of the target shape for an optimization. This is useful in
        certain cases where it is necessary during the rendering phase to know
        if the shape that a light path is interacting with is the target or not.

    * - ``transmission_only``
      - ``bool``
      - ``True``
      - Flag that specifies if the integrator should only evaluate the
        transmission component of the BSDF at each interaction. This allows to
        force all paths to enter the medium while still correctly accounting for
        attenuation at the interfaces.

    * - ``max_depth``
      - ``int``
      - 6
      - Maximum number of events (surfaces of the vial, or scattering) of a light
        path. ``-1`` means that there is no limit. The final dose of the command line
        uses ``max_depth_ref``, which is 16 by default.

    * - ``rr_depth``
      - ``int``
      - 5
      - After this number of events, paths can be stopped stochastically using
        "Russian Roulette". In the configuration file, the default is 6 and hence
        disabled. The final dose uses ``rr_depth_ref``, which is 8 by default.


Fast volume integrator (``fastvolumeintegrator``)
-------------------------------------------------

This integrator provides the same result as the volume integrator with
``regular_sampling`` and ``transmission_only``, but it is about 5x faster. It
only supports collimated projectors, and vials without scattering whose cross
section is the same for all z. The conditions are listed in :ref:`fast_mode`.
An error is raised if the scene is not supported.

.. code-block:: python

    integrator = mi.load_dict({
        'type': 'fastvolumeintegrator',
        'print_time': 20.0,
    })

It accepts the same parameters as the volume integrator, except that
``regular_sampling`` is enabled by default. There is one ray at the center
of each pixel. With ``'split_rows': True``, the light of a pixel is distributed to all
slices which it overlaps. The dose can only be differentiated
with respect to the patterns, but not e.g. the extinction of the medium.
To check if a scene is supported, use

.. code-block:: python

    from drtvam.integrators.fast import fast_mode_issues

    # List of everything which is not compatible
    fast_mode_issues(scene, sensor, integrator)

Radon integrator (``radon``)
----------------------------

For convenience, we also provide an integrator that computes the Radon transform
of the target object. It accepts the same parameters as the volume integrator.

.. warning::
   This integrator is a *forward-only* integrator, and cannot be used for
   optimization. It is only useful to compute the Radon transform of a shape.

It is used for the option ``filter_radon``, see :ref:`performance_filter_radon`.

Corner integrator (``corner``)
------------------------------

This integrator finds the pixels whose rays hit a square vial close to one of its
corners. It returns an image for each pattern, which is 0 for these pixels and for
pixels which do not hit the vial. It is used for the option ``filter_corner``, see
:ref:`config_filter_corner`. In addition to the parameters above, it takes:

.. list-table::
    :widths: 18 14 18 50
    :header-rows: 1

    * - Key
      - Type
      - Default
      - Description

    * - ``dist``
      - ``float``
      - **required**
      - The corners are at x = ±\ ``dist`` and y = ±\ ``dist``, i.e. half of the
        outer width of the vial.

    * - ``radius``
      - ``float``
      - 0.1
      - Distance to a corner, below which a ray is not used.

It is also a *forward-only* integrator.
