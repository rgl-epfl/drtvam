.. _forward_projection:


Forward projection only
=======================
You can optimize patterns under certain conditions, and then simulate the same patterns under different conditions. No optimization is done:

.. code-block:: bash

    drtvam --forward_mode --patterns no_absorption/patterns.npz absorption/config.json

- ``--patterns`` are the existing patterns, i.e. ``patterns.npz`` of a previous optimization.
- ``absorption/config.json`` contains the new conditions. The results (such as ``final.exr``) are saved in its directory.
- ``n_patterns``, ``resx`` and ``resy`` have to be the same in both configurations.

Use it to check how sensitive a print is, for example if the extinction, the refractive index, or the calibration of the projector is not
known exactly. In the following example, patterns for a resin with almost no absorption are used for a resin with a high absorption. The
boat is destroyed.

Normal optimization
-------------------

As always, we can optimize patterns with ``drtvam no_absorption/config.json``. The extinction is only 0.01 / mm:

.. raw:: html

   <details>
   <summary><a>Config file no_absorption/config.json (click to expand)</a></summary>

.. code-block:: json

    {
        "target": {"filename": "../benchy.ply", "size": 7},
        "vial": {
            "r_int": 5,
            "r_ext": 5.5,
            "ior": 1.58,
            "medium": {"ior": 1.4849, "extinction": 0.01}
        },
        "projector": {"n_patterns": 100, "resx": 240, "resy": 200, "pixel_size": 0.04},
        "loss": {"tl": 0.80, "tu": 0.94},
        "n_steps": 30
    }

.. raw:: html

   </details>


The resulting ``final.exr`` (after thresholding) looks like this:


.. image:: resources/not_absorptive.png
  :width: 400

This looks like a good dose to produce a boat. The IoU is 1.0.


Forward projection
------------------
Using the existing patterns, we can now simulate a real print (forward projection only) under new conditions.
In this case, we want to simulate the same patterns but with a higher absorption. Only the ``extinction`` is different, 0.4 / mm instead of
0.01 / mm:

.. raw:: html

   <details>
   <summary><a>Config file absorption/config.json (click to expand)</a></summary>

.. code-block:: json

    {
        "target": {"filename": "../benchy.ply", "size": 7},
        "vial": {
            "r_int": 5,
            "r_ext": 5.5,
            "ior": 1.58,
            "medium": {"ior": 1.4849, "extinction": 0.4}
        },
        "projector": {"n_patterns": 100, "resx": 240, "resy": 200, "pixel_size": 0.04},
        "loss": {"tl": 0.80, "tu": 0.94},
        "n_steps": 30
    }

.. raw:: html

   </details>

Call

.. code-block:: bash

    drtvam --forward_mode --patterns no_absorption/patterns.npz absorption/config.json

This command uses the patterns from ``no_absorption/patterns.npz``, but projects them under the conditions defined in ``absorption/config.json``.
The resulting files (such as ``final.exr``) are saved in the ``absorption/`` directory, but they are based on the patterns optimized for the
lower absorption.

The resulting ``final.exr`` (after thresholding) looks like this:

.. image:: resources/absorptive.png
  :width: 400

We can see that the boat is not well preserved, as the resin is more absorptive and the patterns are not optimized for this condition. Even
with the best possible threshold, the IoU is only 0.78.
This example also demonstrates that a simulation without attenuation is not suited for real conditions with absorptive resins.

The figures have been calculated with an older version of Dr.TVAM, 200 x 200 pixels, and a ``sensor`` of 7.2 x 7.2 x 7.2 mm with 128 x 128 x
128 voxels.

Hints
-----
- If the dose is much higher or lower than before, the *Best IoU* in the output is not useful, because only thresholds between 0 and 1.3 are
  tested. In the example, the best threshold is around 5.6, because the resin absorbs much more light. Use ``final.npy`` and ``target.npy``
  to test other thresholds.
- The final projection used for ``final.exr`` does not use ``spp``, ``max_depth`` and ``rr_depth``, but instead ``spp_ref``,
  ``max_depth_ref`` and ``rr_depth_ref``. During the optimization itself, we always use ``spp``, ``max_depth`` and ``rr_depth``.
- With ``-Dspp_ref=64``, the same patterns are simulated with 64 random rays per pixel instead of the :ref:`fast mode <fast_mode>`. This is
  an independent test of the patterns.
- The new conditions can also be specified in the command line, for example

  .. code-block:: bash

      drtvam --forward_mode --patterns no_absorption/patterns.npz no_absorption/config.json -Dvial.medium.extinction=0.4 -Doutput=absorption
