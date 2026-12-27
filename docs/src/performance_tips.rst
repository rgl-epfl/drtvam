.. _performance_tips:


Performance Tips
================

In principle, optimizing TVAM patterns has a computational complexity cost of 

.. math::

   \mathcal{O}(N_x \cdot N_y \cdot \sqrt{N_{s,x} \cdot N_{s,y}}  \cdot N_\text{angles} \cdot \mathrm{spp}) \approx \mathcal{O}(N^4 \cdot \mathrm{spp})


where :math:`N_x`, :math:`N_y` are the number of pixels vertically and horizontally on the detector.
:math:`N_{s,x}`, :math:`N_{s,y}` are the number of voxels in the 3D printed object space  in each spatial dimension.
:math:`N_\text{angles}` is the number of projection angles, and :math:`\mathrm{spp}` is the number of samples per pixel used to render each projection.
The :math:`\sqrt{}` is required as the discretized volume can have rectangular shape and then the average amount of steps each ray needs to perform is proportional to :math:`\sqrt{}`.
The qualitative reasoning is, there is roughly NxN pixels on the projector. Each ray needs to be propagated N steps through the voxel volume. And then this needs to be done for N angles. If we shoot more than 1 ray per pixel, we multiply with the ``spp``.


Since all these parameters need to be sufficiently high to get good quality prints, the total computation time can be significant. 
For example, to obtain a two times better resolution in each dimension, the computation time increases by a factor of 16.
For a factor of 4 increase in resolution, the computation time increases by a factor of 512!



In practice, however, several optimizations can be used to significantly reduce the computation time.

If you use a collimated projector and a resin without scattering, set ``"fast_mode": true`` first. It is around 10x faster than the general implementation, see :ref:`fast_mode`.

For all other setups, we would definitely recommend to try our ``filter_radon``, ``transmission_only``, and reducing ``spp`` first, as they usually provide the largest speedup with minimal impact on quality.
It is a good idea to try each of these optimizations one by one, and check the impact on both performance and quality on the patterns

Also, we definitely recommend to use a CUDA enabled NVIDIA GPU to run Dr.TVAM, as the performance on CPU is significantly lower. It can be up to 10x-100x faster on an GPU depending on the parameters.

Note, all patterns shown below have a gamma correction of 0.5 applied to enhance visibility.

Simple Example
----------------
Let's consider this benchy example. 
On Ubuntu 24.04 and a NVIDIA RTX 3060 GPU, the following configuration file will run in about 2min15s.

.. raw:: html

   <details>
   <summary><a>Simple example</a></summary>

.. code-block:: json

    {
        "vial": {
            "type": "cylindrical",
            "r_int": 7.5,
            "r_ext": 8.0,
            "ior": 1.54,
            "medium": {
                "ior": 1.49,
                "phase": {"type": "rayleigh"},
                "extinction": 0.1,
                "albedo": 0.0
            }
        },
        "projector": {
            "type": "collimated",
            "n_patterns": 300,
            "resx": 200,
            "resy": 200,
            "pixel_size": 20e-3,
            "motion": "circular",
            "distance": 20
        },
        "sensor": {
            "type": "dda",
            "scalex": 3,
            "scaley": 3,
            "scalez": 3,
            "film": {
                "type": "vfilm",
                "resx": 150,
                "resy": 150,
                "resz": 150
            }
        },
        "target": {
            "filename": "benchy.ply",
            "size": 3.0
        },
        "loss": {
            "type": "threshold",
            "tl": 0.7,
            "tu": 0.9
        },
        "transmission_only": false,
        "regular_sampling": false,
        "filter_radon": false,
        "n_steps": 40,
        "spp": 8,
        "spp_ref": 8,
        "spp_grad": 8 
    }


.. raw:: html

   </details>


.. image:: resources/performance/histogram.png
  :width: 400
   
.. image:: resources/performance/normal.png
  :width: 200

Apply Filter Radon 
------------------
``filter_radon`` checks which pixels are actually contributing to the final image, and only renders those. That means, pixels which do not intersect the target at any angle are not rendered at all. This can significantly reduce the number of rays that need to be traced, especially for targets which do not fill the DMD entirely. Let's try it for the benchy example above.
So that means also, if the target is only 3mm but your DMD is 20mm wide, a lot of pixels will not contribute to the final image. The speedup can be often 2-10x or more, depending on the target size and shape.
In this case, since our DMD is quite small, the new configuration file will run in about 1min05s.

.. raw:: html

   <details>
   <summary><a>Simple example</a></summary>

.. code-block:: json

    {
        "vial": {
            "type": "cylindrical",
            "r_int": 7.5,
            "r_ext": 8.0,
            "ior": 1.54,
            "medium": {
                "ior": 1.49,
                "phase": {"type": "rayleigh"},
                "extinction": 0.1,
                "albedo": 0.0
            }
        },
        "projector": {
            "type": "collimated",
            "n_patterns": 300,
            "resx": 200,
            "resy": 200,
            "pixel_size": 20e-3,
            "motion": "circular",
            "distance": 20
        },
        "sensor": {
            "type": "dda",
            "scalex": 3,
            "scaley": 3,
            "scalez": 3,
            "film": {
                "type": "vfilm",
                "resx": 150,
                "resy": 150,
                "resz": 150
            }
        },
        "target": {
            "filename": "benchy.ply",
            "size": 3.0
        },
        "loss": {
            "type": "threshold",
            "tl": 0.7,
            "tu": 0.9
        },
        "transmission_only": false,
        "regular_sampling": false,
        "filter_radon": true,
        "n_steps": 40,
        "spp": 8,
        "spp_ref": 8,
        "spp_grad": 8 
    }


.. raw:: html

   </details>

.. image:: resources/performance/histogram_filter_radon.png
  :width: 400

.. image:: resources/performance/filter_radon.png
  :width: 200

Sample Transmission Only
------------------------
For a round vial, as in this case, backreflected light is minimal. Therefore, we can enable
``transmission_only`` to only consider light that goes straight through the target. This will further reduce the number of rays that need to be traced, and the new configuration file will run in about 0m44s.


.. raw:: html

   <details>
   <summary><a>Simple example</a></summary>

.. code-block:: json

    {
        "vial": {
            "type": "cylindrical",
            "r_int": 7.5,
            "r_ext": 8.0,
            "ior": 1.54,
            "medium": {
                "ior": 1.49,
                "phase": {"type": "rayleigh"},
                "extinction": 0.1,
                "albedo": 0.0
            }
        },
        "projector": {
            "type": "collimated",
            "n_patterns": 300,
            "resx": 200,
            "resy": 200,
            "pixel_size": 20e-3,
            "motion": "circular",
            "distance": 20
        },
        "sensor": {
            "type": "dda",
            "scalex": 3,
            "scaley": 3,
            "scalez": 3,
            "film": {
                "type": "vfilm",
                "resx": 150,
                "resy": 150,
                "resz": 150
            }
        },
        "target": {
            "filename": "benchy.ply",
            "size": 3.0
        },
        "loss": {
            "type": "threshold",
            "tl": 0.7,
            "tu": 0.9
        },
        "transmission_only": true,
        "regular_sampling": false,
        "filter_radon": true,
        "n_steps": 40,
        "spp": 8,
        "spp_ref": 8,
        "spp_grad": 8 
    }


.. raw:: html

   </details>


.. image:: resources/performance/histogram_transmission.png
  :width: 400

.. image:: resources/performance/transmission.png
  :width: 200

Reducing spp
----------------
Finally, we can try to reduce the number of samples per pixel (spp) used during the optimization. In the case of no scattering or no blurred projection (for example :ref:`real lens projector <lens_projector>`), choosing a ``spp`` of 1 is often sufficient to get good results. We also need to reduce ``spp_grad`` to 1, which is the number of samples per pixel used to compute the gradient during optimization.
Since we use ``spp_ref`` only for the final reference rendering, we can keep them at 8 to check if the optimization is converging correctly.
We can also turn on ``regular_sampling`` which samples a ray from the center position of each pixel, instead of randomly sampling within the pixel area. This reduces variance and can help convergence when using low ``spp``.
With this we could reduce the rendering time to about 0m08s


.. raw:: html

   <details>
   <summary><a>Simple example</a></summary>

.. code-block:: json

    {
        "vial": {
            "type": "cylindrical",
            "r_int": 7.5,
            "r_ext": 8.0,
            "ior": 1.54,
            "medium": {
                "ior": 1.49,
                "phase": {"type": "rayleigh"},
                "extinction": 0.1,
                "albedo": 0.0
            }
        },
        "projector": {
            "type": "collimated",
            "n_patterns": 300,
            "resx": 200,
            "resy": 200,
            "pixel_size": 20e-3,
            "motion": "circular",
            "distance": 20
        },
        "sensor": {
            "type": "dda",
            "scalex": 3,
            "scaley": 3,
            "scalez": 3,
            "film": {
                "type": "vfilm",
                "resx": 150,
                "resy": 150,
                "resz": 150
            }
        },
        "target": {
            "filename": "benchy.ply",
            "size": 3.0
        },
        "loss": {
            "type": "threshold",
            "tl": 0.7,
            "tu": 0.9
        },
        "transmission_only": true,
        "regular_sampling": true,
        "filter_radon": true,
        "n_steps": 40,
        "spp": 1,
        "spp_ref": 8,
        "spp_grad": 1 
    }


.. raw:: html

   </details>



.. image:: resources/performance/histogram_low_spp.png
  :width: 400


.. image:: resources/performance/low_spp.png
  :width: 200


.. _fast_mode:

Fast mode
---------
For the most common setup, there is a specialized implementation which is around 10x faster. It has to be enabled explicitly:

.. code-block:: json

    "fast_mode": true

This sets ``spp``, ``spp_ref`` and ``spp_grad`` to 1, and enables ``regular_sampling`` and ``transmission_only``. So you do not need to specify any of them.
We recommend to combine it with ``filter_radon``. For the example above, the optimization takes around 1s instead of 7s, and the full command including the export of all results takes 6s instead of 11s.

.. raw:: html

   <details>
   <summary><a>Simple example</a></summary>

.. code-block:: json

    {
        "vial": {
            "type": "cylindrical",
            "r_int": 7.5,
            "r_ext": 8.0,
            "ior": 1.54,
            "medium": {
                "ior": 1.49,
                "phase": {"type": "rayleigh"},
                "extinction": 0.1,
                "albedo": 0.0
            }
        },
        "projector": {
            "type": "collimated",
            "n_patterns": 300,
            "resx": 200,
            "resy": 200,
            "pixel_size": 20e-3,
            "motion": "circular",
            "distance": 20
        },
        "sensor": {
            "type": "dda",
            "scalex": 3,
            "scaley": 3,
            "scalez": 3,
            "film": {
                "type": "vfilm",
                "resx": 150,
                "resy": 150,
                "resz": 150
            }
        },
        "target": {
            "filename": "benchy.ply",
            "size": 3.0
        },
        "loss": {
            "type": "threshold",
            "tl": 0.7,
            "tu": 0.9
        },
        "fast_mode": true,
        "filter_radon": true,
        "n_steps": 40
    }


.. raw:: html

   </details>


.. image:: resources/performance/histogram_fast_mode.png
  :width: 400


.. image:: resources/performance/fast_mode.png
  :width: 200


The fast mode only works if

- the projector is ``collimated``, and its motion is ``circular``.
- the resin does not scatter, i.e. the ``albedo`` is 0.
- reflections can be ignored, i.e. ``transmission_only`` is not set to ``false``.
- the cross section of the vial is the same for all z. That is the case for ``index_matched``, ``cylindrical``, ``double_cylindrical``
  and ``square``. ``custom`` vials and occlusions are supported if they are extruded along z and transparent.
- the sensor is of type ``dda``, not surface-aware, and not higher than the vial.

Otherwise, Dr.TVAM stops with an error which lists everything that is not compatible, for example:

.. code-block:: text

    ValueError: 'fast_mode' = true is not compatible with
      - 'transmission_only' = false
      - a projector of the type LensProjector, it has to be 'collimated'
      - a scattering medium, the 'albedo' has to be 0
    Please change these options, or remove 'fast_mode'.

All other options can be used as usual, for example ``filter_radon``, ``filter_corner``, every ``loss`` and ``optimizer``, ``max_pattern_value``,
``psf_analysis``, and the forward mode.

How does it work? In this case, a ray never leaves its slice of the volume, and all the rows of a pattern follow the same path. So
only one row per pattern has to be traced through the vial. If the vial is round, all patterns have the same paths, only rotated.
Then, a small table is sufficient to find the rays which cross a voxel. For other vials (e.g. ``square``), these rays are stored in a
sparse matrix which is shared by all slices. The matrix needs up to 2 GB of GPU memory. If it is larger, it is split and calculated
again for each iteration, which is slower.

If you run out of memory, reduce the history of the optimizer, for example with ``"optimizer": {"type": "linear_lbfgs", "m": 2}``.
Each step of the history (5 by default) stores two additional copies of all patterns.

Reducing sensor resolution
--------------------------
As a last resort, if your printing quality is expected to be suboptimal anway or your target is very simple, you can also simply reduce the sampling of the object space to a low value.
For example, setting the sensor resolution to 50x50x50 will further reduce the rendering time to about 0m02s.

.. raw:: html

   <details>
   <summary><a>Simple example</a></summary>

.. code-block:: json

    {
        "vial": {
            "type": "cylindrical",
            "r_int": 7.5,
            "r_ext": 8.0,
            "ior": 1.54,
            "medium": {
                "ior": 1.49,
                "phase": {"type": "rayleigh"},
                "extinction": 0.1,
                "albedo": 0.0
            }
        },
        "projector": {
            "type": "collimated",
            "n_patterns": 300,
            "resx": 200,
            "resy": 200,
            "pixel_size": 20e-3,
            "motion": "circular",
            "distance": 20
        },
        "sensor": {
            "type": "dda",
            "scalex": 3,
            "scaley": 3,
            "scalez": 3,
            "film": {
                "type": "vfilm",
                "resx": 50,
                "resy": 50,
                "resz": 50
            }
        },
        "target": {
            "filename": "benchy.ply",
            "size": 3.0
        },
        "loss": {
            "type": "threshold",
            "tl": 0.7,
            "tu": 0.9
        },
        "transmission_only": true,
        "regular_sampling": true,
        "filter_radon": true,
        "n_steps": 40,
        "spp": 1,
        "spp_ref": 8,
        "spp_grad": 1 
    }


.. raw:: html

   </details>


.. image:: resources/performance/histogram_low_sensor.png
  :width: 400


.. image:: resources/performance/low_sensor.png
  :width: 200


Tuning iteration count
-----------------------
You can be also more aggressive in reducing the number of optimization iterations (n_steps). 
Just choose a value that provides a good trade-off between quality and performance for your specific setup by checking the histogram for different values.


Tuning number of angles
----------------------
Another parameter to tune is the number of projection angles (``n_patterns``). There is a theoretical lower bound on the number of angles required to reconstruct a target without artifacts which can be derived from Nyquist sampling in CT because of angular rotation (the Crowther criterion). It can be adapted and is given by 

.. math::

    N_\text{angles} > \pi \cdot N_{x,s}. 

However, in practice, you can often get away with less angles, especially if your target is not very complex. For our prints we rarely use more than 600 angles, even for high resolution prints.

Radical different approach?
---------------------------
What about FFT based methods as in CT reconstruction? 
First, in CT reconstruction, the community uses NFFT methods which provide less speed-up that classical FFT, because the sampling is not uniform in x-y but instead depending on the radius.
Second, in TVAM, we have a complex light transport with refraction, reflection and potentially scattering. This makes it very hard to use FFT based methods.
Even absorption makes the light transport non-trivial to model with FFT methods (we are not aware of methods to model the attenuated Radon transform with FFTs).
Finally, Dr.TVAM is designed to be flexible and extensible, allowing users to easily adapt it to their specific TVAM setups and requirements. This flexibility is not achievable with FFT based methods.
