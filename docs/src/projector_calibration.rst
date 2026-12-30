.. _projector_calibration:

Projector Calibration
=====================
This tutorial describes how you can calibrate a ``telecentric``, ``collimated`` and ``lens`` (perspective) projector.

**Only the** ``collimated`` **projector is trivial. For the others, compare the measured and the simulated light of single pixels** in a
vial, and adapt the parameters until both agree:

.. list-table::
    :widths: 18 40 42
    :header-rows: 1

    * - Projector
      - Parameters
      - How to calibrate it
    * - ``collimated``
      - ``pixel_size``
      - :ref:`Measure it <calibrate_collimated>` with a detector or a ruler
    * - ``telecentric``
      - ``pixel_size``, ``aperture_radius``, ``focus_distance``, ``distance``
      - :ref:`Measure the pixel size <calibrate_telecentric>`, and compare the light of single pixels
    * - ``lens``
      - ``pixel_size``, ``aperture_radius``, ``focus_distance``, ``distance``
      - :ref:`Compare the light of single pixels <calibrate_lens>`

These parameters do not have default values, because a wrong value leads to patterns which fail in a real print.

.. _psf_analysis:

Trace single projector pixels
-----------------------------
Dr.TVAM has the option to trace single pixels instead of doing an optimization. Add a ``psf_analysis`` section to the configuration, and run
``drtvam config.json``:

.. code-block:: json

    "psf_analysis": [
        {"x": 500, "y": 500, "index_pattern": 0, "intensity": 1000},
        {"x": 400, "y": 500, "index_pattern": 0, "intensity": 1000}
    ],
    "spp_ref": 8000

.. list-table::
    :widths: 25 75
    :header-rows: 1

    * - Key
      - Meaning
    * - ``x``, ``y``
      - Coordinates of the pixel
    * - ``index_pattern``
      - Which pattern to use, i.e. which angle. All three start at 0.
    * - ``intensity``
      - Intensity of the pixel
    * - ``spp_ref``
      - Number of rays per pixel, 10000 by default

Only the pixels of this list are traced. The resulting intensity is written in ``final.exr`` and ``final.npy``.

The following example shows single pixels for each of the systems ``collimated``, ``telecentric`` and ``lens``.
The pixel size in object space is each 0.01 mm, and the resolution of the projector is 1000x1000 pixels.
The qualitative difference between the three projector types is shown in the figure below.

- In the ``collimated`` case, all rays are parallel and do not diverge.
- In the ``telecentric`` case, the central rays of all pixels are parallel. But the light of each pixel is a cone, which depends on the
  aperture radius and the focus distance.
- In the ``lens`` case, the light of each pixel is also a cone, and the central rays are not parallel either.

.. list-table::
   :widths: 33 33 33
   :align: center

   * - .. figure:: resources/collimated_rays.png
          :width: 300
          :align: center

          ``collimated`` projector 

     - .. figure:: resources/telecentric_rays.png
          :width: 300
          :align: center

          ``telecentric`` projector 

     - .. figure:: resources/lens_rays.png
          :width: 300
          :align: center

          ``lens`` projector

.. raw:: html

   <details>
   <summary><a>Config file to trace single rays collimated (click to expand)</a></summary>

.. code-block:: json

    {
        "target": {"filename": "benchy.ply", "size": 4},
        "vial": {
            "r_int": 16.363,
            "r_ext": 17.354,
            "ior": 1.0,
            "medium": {"ior": 1.0, "extinction": 0.11512925464970229}
        },
        "projector": {"type": "collimated", "n_patterns": 1, "resx": 1000, "resy": 1000, "pixel_size": 0.01},
        "sensor": {
            "scalex": 10,
            "scaley": 10,
            "scalez": 10,
            "film": {"resx": 256, "resy": 256, "resz": 1}
        },
        "psf_analysis": [
            {"x": 500, "y": 500, "index_pattern": 0, "intensity": 1000},
            {"x": 400, "y": 500, "index_pattern": 0, "intensity": 1000},
            {"x": 300, "y": 500, "index_pattern": 0, "intensity": 1000},
            {"x": 200, "y": 500, "index_pattern": 0, "intensity": 1000},
            {"x": 100, "y": 500, "index_pattern": 0, "intensity": 1000},
            {"x": 0, "y": 500, "index_pattern": 0, "intensity": 1000},
            {"x": 600, "y": 500, "index_pattern": 0, "intensity": 1000},
            {"x": 700, "y": 500, "index_pattern": 0, "intensity": 1000},
            {"x": 800, "y": 500, "index_pattern": 0, "intensity": 1000},
            {"x": 900, "y": 500, "index_pattern": 0, "intensity": 1000}
        ],
        "spp_ref": 8000
    }

.. raw:: html

   </details>

For the other two, replace the ``projector``. Everything else is the same. The ``telecentric`` projector:

.. code-block:: json

    "projector": {
        "type": "telecentric",
        "n_patterns": 1,
        "resx": 1000,
        "resy": 1000,
        "pixel_size": 0.01,
        "distance": 50,
        "focus_distance": 50,
        "aperture_radius": 2
    }

The ``lens`` projector:

.. code-block:: json

    "projector": {
        "type": "lens",
        "n_patterns": 1,
        "resx": 1000,
        "resy": 1000,
        "pixel_size": 0.01,
        "distance": 50,
        "focus_distance": 50,
        "aperture_radius": 2
    }

Some remarks:

- **Sensor:** the resolution of the output is defined by the sensor. Here, it has 256x256 voxels with a size of 0.039 mm. There is only one
  slice (``resz`` = 1), which contains the light of the full height, so all values of the ``sensor`` have to be specified. Dr.TVAM warns
  that the voxels are not cubes, which is intended here.
- **Warnings about** ``spp``: ignore them, because only ``spp_ref`` is used for single pixels.
- **Refraction:** the refractive index of the vial and the medium is 1.0, so the rays are not refracted and travel in a straight line, as
  expected in air.
- **Absorption:** the rays are attenuated by the extinction coefficient of the medium, which is set to 0.115 / mm.
- **Target:** it is irrelevant for this example, but it is required to run the simulation.
- **Number of rays:** we shoot a total of 8000 rays per pixel, as defined by the ``spp_ref`` parameter. More rays make the results more accurate.
  In an optimization, such high values for the ``spp`` parameters result in very long optimizations.
  So values around 100 (``spp=100``, the others :ref:`follow automatically <config_spp>`) are more realistic and sufficient for most applications.

.. _calibrate_lens:

Calibration of a real ``lens`` projector
----------------------------------------
This example shows how to calibrate a :ref:`real lens projector <lens_projector>` setup.
The parameters for such a projector are ``pixel_size``, ``aperture_radius``, ``focus_distance`` and ``distance``, and the number of pixels ``resx`` and ``resy``.

A sketch of the parameters is given in this figure. With a 1:1 imaging, ``focus_distance`` is twice the focal length of the lens:

.. image:: resources/drawings/single_lens.svg
  :width: 600

The steps are:

1. Fill a vial with resin and a fluorescent dye, project single pixels, and take an image from the top or the bottom.
2. Simulate the same pixels with ``psf_analysis``.
3. Overlay both images, and change the parameters until they agree. This needs a couple of iterations.

Parameters
~~~~~~~~~~
The challenge in the calibration is to find the parameters ``aperture_radius``, ``focus_distance`` and ``distance``.

- ``pixel_size`` is the size of a pixel in the focal plane. Project an image with a known number of pixels, and measure its width with a ruler or a detector.
- ``aperture_radius`` is the radius of the aperture, which describes how large the light cone is going to be. Note that this is an abstract,
  conceptualized projector. So the aperture radius is not the physical aperture of a lens, but rather a parameter that describes the light
  cone of the projector, which also depends on your illumination source.
- ``focus_distance`` is roughly the distance from the lens to the focal plane, which is the plane where the rays are focused.

Instead of ``pixel_size``, the field of view ``fov`` in degrees can be specified. We do not recommend it, because it also depends on ``focus_distance`` and ``resx``. So it is intertwined with
the other parameters. See the :ref:`lens projector <lens_projector>` for the relation between them:

.. image:: resources/setup_lens_rays.png
  :width: 600

Simulation
~~~~~~~~~~
The following configuration file generates the traces of single pixels through a cylindrical vial filled with a medium.

.. raw:: html

   <details>
   <summary><a>Config file lens projector (click to expand)</a></summary>

.. code-block:: json

    {
        "target": {"filename": "benchy.ply", "size": 4},
        "vial": {
            "r_int": 6.363,
            "r_ext": 7.354,
            "ior": 1.54,
            "medium": {"ior": 1.4847, "extinction": 0.11512925464970229}
        },
        "projector": {
            "type": "lens",
            "n_patterns": 1,
            "resx": 740,
            "resy": 700,
            "pixel_size": 0.019984,
            "aperture_radius": 2.1,
            "focus_distance": 152,
            "distance": 150
        },
        "sensor": {
            "scalex": 18.90,
            "scaley": 18.90,
            "scalez": 18.90,
            "film": {"resx": 1000, "resy": 1000, "resz": 1}
        },
        "psf_analysis": [
            {"x": 370, "y": 350, "index_pattern": 0, "intensity": 1},
            {"x": 270, "y": 350, "index_pattern": 0, "intensity": 1},
            {"x": 170, "y": 350, "index_pattern": 0, "intensity": 1},
            {"x": 470, "y": 350, "index_pattern": 0, "intensity": 1},
            {"x": 570, "y": 350, "index_pattern": 0, "intensity": 1},
            {"x": 670, "y": 350, "index_pattern": 0, "intensity": 1},
            {"x": 70, "y": 350, "index_pattern": 0, "intensity": 1}
        ],
        "spp_ref": 8000
    }

.. raw:: html

   </details>

Running ``drtvam config_psf.json`` generates the traces of the rays through the vial. The output in ``final.exr`` should look like this:

.. image:: resources/psf_simulation.png
    :width: 600

Experiment
~~~~~~~~~~
In the experiment, we capture similar traces through a glass vial filled with a medium. To make the trace visible, we use a fluorescent dye
in the medium.

- It is important to determine the pixel size of the experimental camera in the focal plane (your imaging system might not be telecentric).
- The projected pixels in the real setup should hit the vial as close as possible to the vertical end of the vial. Otherwise, there is
  geometric distortion in the image because of the refractive index mismatch between the medium and the air.

Comparison
~~~~~~~~~~
We then overlay the experimental image with the simulated traces to find the best fit.
The strategy is to rotate and move (do not scale) the setup image over the simulated traces until the best fit is found. Then we save the
experimental image as a new picture. The following Python script overlays the experimental image with the simulated traces.

.. raw:: html

   <details>
   <summary><a>Helper script to overlay experimental image with simulated traces (click to expand)</a></summary>

.. code-block:: python

    import matplotlib.pyplot as plt
    import numpy as np
    import imageio
    
    # last dimension is singleton and has no meaning
    img = np.load('final.npy')[:, :, :, 0]
    
    img_from_top = np.sum(img, axis=0)
    
    # here we should load our reference images from the real setups
    # load setup.bmp
    img_from_top_setup = imageio.imread('setup.bmp')
    
    
    # plot the images and also make another row with overlay images
    # top with setup each. Overlay in matplotlib with alpha and colors
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 3, 1)
    plt.imshow(img_from_top)
    plt.title('Image from Top')
    plt.subplot(1, 3, 2)
    plt.imshow(img_from_top_setup, alpha=0.5, cmap='gray')
    plt.title('Image from Setup')
    
    # overlay
    plt.subplot(1, 3, 3)
    plt.imshow(img_from_top_setup, cmap='gray')
    plt.imshow(img_from_top, alpha=0.5, cmap='jet')
    plt.title('Overlay Image')
    
    plt.tight_layout()
    plt.show()


.. raw:: html
   
   </details>

By tweaking the parameters in the config file and running ``drtvam config_psf.json; python overlay.py``, we can find the best fit of the
simulated traces to the experimental image in a couple of iterations. The resulting image is shown in the figure below.

.. image:: resources/psf_calibration.png
    :width: 900

.. _calibrate_collimated:

Calibration of a ``collimated`` projector
-----------------------------------------

.. image:: resources/drawings/collimated.svg
  :width: 480

The calibration of a collimated projector is trivial, as the only required property is the ``pixel_size`` of the projector in the image plane.
This can be easily measured with a detector or ruler. The ``distance`` is not needed, because it has no influence.

.. _calibrate_telecentric:

Calibration of a ``telecentric`` projector
------------------------------------------

.. image:: resources/drawings/telecentric.svg
  :width: 760

The calibration of a telecentric projector is more work than the ``collimated`` projector, but less than the ``lens`` projector.
In addition to the ``pixel_size``, the ``distance``, ``aperture_radius`` and ``focus_distance`` are required. These can be easily inferred from
an experimentally captured image from the top (or bottom) through a vial filled with a medium.
