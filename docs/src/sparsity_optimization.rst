.. _sparsity_tips:


Tips to reduce experimental printing time (sparsity optimization)
=================================================================

**Limit the brightness of the pixels with** ``max_pattern_value``. The print needs several times less light, and the quality is almost the same:

.. code-block:: json

    "projector": {"pixel_size": 0.02, "max_pattern_value": 0.2}

or in the command line:

.. code-block:: bash

    drtvam config.json -Dprojector.max_pattern_value=0.2

For example, a benchy with a size of 4 mm and the default options (400 patterns, ``tl`` = 0.8, ``tu`` = 0.95, extinction of 0.054 / mm) and 40 steps:

.. list-table::
    :widths: 24 20 16 20 20
    :header-rows: 1

    * - ``max_pattern_value``
      - Pattern efficiency
      - IoU
      - Gap in the histogram
      - Printing time
    * - no limit (the maximum is 0.79)
      - 0.7%
      - 1.0
      - 0.16
      - 1x
    * - 0.4
      - 1.5%
      - 1.0
      - 0.16
      - 2.0x shorter
    * - **0.2**
      - **2.9%**
      - **1.0**
      - **0.15**
      - **4.1x shorter**
    * - 0.1
      - 5.9%
      - 1.0
      - 0.12
      - 8.5x shorter

The *gap* is the distance between the dose of the object and the void (between the 1% and the 99% percentile). A larger gap makes the print
more tolerant to errors.

Which value should I use?
-------------------------

1. Run the optimization once without a limit, and look for ``max_intensity_pattern`` in ``output_metrics.json``.
2. Set ``max_pattern_value`` to a quarter of it.
3. If the histogram is still good, use half of the value. Stop if the gap in the histogram gets too small for your resin.

The value depends on the setup, so it cannot be copied from another print. The brightness is proportional to the inverse of the number of
patterns: with 100 instead of 400 patterns, the maximum is 3.2 instead of 0.79, and a limit of 0.2 is too low (IoU of 0.985).
The dose scales with the ``extinction`` of the resin, so a lower extinction needs brighter pixels.

After each step of the optimization, all pattern values are clipped to ``[0, max_pattern_value]``. So the total dose has to be distributed
to more pixels and angles.

Other options which help:

- **Increase the lower threshold** ``tl``. The contrast is lower, but the patterns are more efficient, see :ref:`below <sparsity_thresholds>`.
- **More patterns**, together with ``max_pattern_value``.
- ``weight_sparsity`` is the old way. It is :ref:`deprecated <sparsity_weight>`.

Why does the printing time depend on the patterns?
--------------------------------------------------
In TVAM, the printing time depends heavily on the optimized patterns.
This is because the DMD has a certain power per pixel available. If there is a single very bright pixel in the set of patterns, all other
pixels are dimmed relative to this pixel. Hence, we desire patterns which are more homogeneous in brightness and do not have very bright spots.
In mathematical terms, this means that we want to reduce the sparsity of the patterns (i.e. remove the bright spots).

We use two metrics to evaluate the patterns:

.. list-table::
    :widths: 25 25 50
    :header-rows: 1

    * - Metric
      - In ``output_metrics.json``
      - Meaning
    * - Pattern energy efficiency
      - ``efficiency``
      - How much of the available light is projected
    * - Normalized threshold
      - ``best_threshold_normalized``
      - How much dose the resin gets if the brightest pixel has a value of 1

**Pattern energy efficiency** is the ratio of the projected intensity and the total available intensity of the DMD.
The total available intensity is 1 times the number of pixels of all patterns (horizontal times vertical times angles).
The projected intensity is the sum of all pattern values divided by the maximum pattern value.

.. math::

   \text{Pattern Energy Efficiency} = \frac{\frac{\sum_{p \in \text{patterns}} p}{\text{max}(p)}}{N_{\text{pixels}}}

This metric is good to evaluate how much energy is projected. However, the efficiency is also higher if wasteful intensity is projected into
the void.

**Normalized threshold** is the best threshold (for example 0.9) divided by the maximum pixel value of the patterns.
It is an abstract quantity which depends on many parameters, so the absolute value has no meaning. But if you only compare different
patterns of the same setup, it indicates the reduction of the printing time. ``relative_time`` in ``output_metrics.json`` is its inverse,
and hence proportional to the printing time.

Simple example with low efficiency
----------------------------------
This example has a very low ``tl`` of 0.6, i.e. a high contrast.
We can see that the patterns are very sparse and have bright spots. This leads to a low energy efficiency of only 0.94%.

.. raw:: html

   <details>
   <summary><a>Simple example (example_config.json)</a></summary>

.. code-block:: json

    {
        "target": {"filename": "benchy.ply", "size": 3},
        "vial": {
            "r_int": 7.5,
            "r_ext": 8,
            "ior": 1.54,
            "medium": {"ior": 1.49, "extinction": 0.1}
        },
        "projector": {"n_patterns": 300, "resx": 200, "resy": 200, "pixel_size": 0.02},
        "sensor": {"scalex": 3, "scaley": 3, "scalez": 3},
        "loss": {"tl": 0.6, "tu": 0.9},
        "filter_radon": true,
        "n_steps": 40
    }

.. raw:: html

   </details>


.. image:: resources/sparsity/histogram_sparsity_0.0.png
  :width: 400

.. image:: resources/sparsity/patterns_sparsity_0.0.png
  :width: 300

The same example with ``max_pattern_value``, calculated with Dr.TVAM 0.10:

.. list-table::
    :widths: 28 24 18 18 22
    :header-rows: 1

    * - ``max_pattern_value``
      - Pattern efficiency
      - IoU
      - Gap
      - Normalized threshold
    * - no limit (the maximum is 1.2)
      - 0.0096
      - 1.0
      - 0.27
      - 0.63
    * - 1
      - 0.0117
      - 1.0
      - 0.27
      - 0.76
    * - 0.5
      - 0.0234
      - 1.0
      - 0.27
      - 1.52
    * - 0.3
      - 0.0391
      - 1.0
      - 0.26
      - 2.50
    * - 0.2
      - 0.0590
      - 1.0
      - 0.22
      - 3.74
    * - 0.15
      - 0.0795
      - 1.0
      - 0.20
      - 4.99
    * - 0.1
      - 0.1230
      - 0.9999
      - 0.15
      - 7.49
    * - 0.07
      - 0.1849
      - 0.998
      - 0.11
      - 10.5
    * - 0.05
      - 0.2638
      - 0.965
      - 0.03
      - 14.7

So a limit of 0.1 needs 12x less light than no limit. A limit of 0.05 is too low, because the dose of the object and the void overlap.

.. _sparsity_thresholds:

Simple example with different thresholds
----------------------------------------
Another way to reduce the sparsity of the patterns is to increase the lower threshold ``tl``, which unfortunately decreases the contrast.
In this case, ``tl`` = 0.8 instead of 0.6 already has a better energy efficiency of 4.22%.

We can run the command:

.. code-block:: bash

   drtvam -Dloss.tl=0.8 example_config.json


.. image:: resources/sparsity/histogram_tl_0.8.png
  :width: 400

.. image:: resources/sparsity/patterns_tl_0.8.png
  :width: 300

The benchy with a size of 4 mm from the top of this page, without a limit:

.. list-table::
    :widths: 20 20 20 20 20
    :header-rows: 1

    * - ``tl``
      - ``tu``
      - Pattern efficiency
      - Gap in the histogram
      - Printing time
    * - 0.9
      - 0.95
      - 1.0%
      - 0.08
      - 0.7x
    * - 0.8
      - 0.9
      - 0.9%
      - 0.11
      - 0.8x
    * - 0.8 (default)
      - 0.95 (default)
      - 0.7%
      - 0.16
      - 1x
    * - 0.7
      - 0.9
      - 0.4%
      - 0.20
      - 1.8x
    * - 0.6
      - 0.9
      - 0.25%
      - 0.25
      - 2.5x

So a larger gap costs efficiency. ``max_pattern_value`` is usually the better option, because it reduces the printing time with almost the
same gap.

.. _sparsity_weight:

Variation of sparsity weight (deprecated)
-----------------------------------------

.. warning::

   ``weight_sparsity`` is deprecated, and will be removed in a future version. It still works, but there is a warning. Use
   ``projector.max_pattern_value`` instead. In the simple example, ``max_pattern_value`` = 0.15 has the same gap (0.20) and the same IoU
   (1.0) as ``weight_sparsity`` = 5 with the current version, but it needs 1.8x less light.

The :ref:`ThresholdedLoss <thresholded-loss>` can add a sparsity loss term to the loss function. Its influence is controlled by
``weight_sparsity``. The following results are from an older version of Dr.TVAM. The absolute values of the normalized threshold are
different in the current one, so do not compare them with the table above.

weight_sparsity=0.1
~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   drtvam -Dloss.weight_sparsity=0.1 example_config.json

.. image:: resources/sparsity/histogram_sparsity_0.1.png
  :width: 400

.. image:: resources/sparsity/patterns_sparsity_0.1.png
  :width: 300


weight_sparsity=0.5
~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   drtvam -Dloss.weight_sparsity=0.5 example_config.json

.. image:: resources/sparsity/histogram_sparsity_0.5.png
    :width: 400

.. image:: resources/sparsity/patterns_sparsity_0.5.png
    :width: 300


weight_sparsity=1.0
~~~~~~~~~~~~~~~~~~~~
.. code-block:: bash

   drtvam -Dloss.weight_sparsity=1.0 example_config.json

.. image:: resources/sparsity/histogram_sparsity_1.0.png
    :width: 400

.. image:: resources/sparsity/patterns_sparsity_1.0.png
    :width: 300

weight_sparsity=5.0
~~~~~~~~~~~~~~~~~~~~
.. code-block:: bash

   drtvam -Dloss.weight_sparsity=5.0 example_config.json

.. image:: resources/sparsity/histogram_sparsity_5.0.png
    :width: 400

.. image:: resources/sparsity/patterns_sparsity_5.0.png
    :width: 300


weight_sparsity=10.0
~~~~~~~~~~~~~~~~~~~~~
.. code-block:: bash

   drtvam -Dloss.weight_sparsity=10.0 example_config.json

.. image:: resources/sparsity/histogram_sparsity_10.0.png
    :width: 400

.. image:: resources/sparsity/patterns_sparsity_10.0.png
    :width: 300

weight_sparsity=40.0
~~~~~~~~~~~~~~~~~~~~~
.. code-block:: bash

   drtvam -Dloss.weight_sparsity=40.0 example_config.json

.. image:: resources/sparsity/histogram_sparsity_40.0.png
    :width: 400

.. image:: resources/sparsity/patterns_sparsity_40.0.png
    :width: 300


Overall results
~~~~~~~~~~~~~~~
As we can see, increasing the sparsity weight improves the energy efficiency and the normalized threshold significantly. The higher the
sparsity weight, the more homogeneous the patterns become.
In this scenario, the sparsity weight of 5.0 is a good trade-off between histogram separation and sparsity.
Only for high values like 10.0 or 40.0, the pattern quality degrades slightly (IoU of 0.995 and 0.943).
If we decide to go with the value of 5.0, we see almost a 10x increase of the normalized threshold compared to no sparsity regularization.
That means the final print will require 10x less laser power (or printing time), since the patterns are more efficient in converting that
laser power to absorbed dose.

+------------------+------+-----------------+------------------------+
| weight_sparsity  | tl   | pattern energy  | normalized threshold   |
|                  |      | efficiency      |                        |
+==================+======+=================+========================+
| 0.0              | 0.6  | 0.0094          | 0.274                  |
+------------------+------+-----------------+------------------------+
| 0.1              | 0.6  | 0.0373          | 1.026                  |
+------------------+------+-----------------+------------------------+
| 0.5              | 0.6  | 0.0568          | 1.546                  |
+------------------+------+-----------------+------------------------+
| 1.0              | 0.6  | 0.0688          | 1.842                  |
+------------------+------+-----------------+------------------------+
| 5.0              | 0.6  | 0.1059          | 2.723                  |
+------------------+------+-----------------+------------------------+
| 10.0             | 0.6  | 0.1264          | 3.256                  |
+------------------+------+-----------------+------------------------+
| 40.0             | 0.6  | 0.1701          | 4.418                  |
+------------------+------+-----------------+------------------------+
| 0.0              | 0.8  | 0.0422          | 1.121                  |
+------------------+------+-----------------+------------------------+

What else?
----------
- ``weight_void`` or ``weight_object`` of the loss can be adjusted to influence the pattern contrast. Of course, more contrast is desirable,
  but it also leads to sparser patterns. So there is always a trade-off to find.
- If you still use ``weight_sparsity``, one can also try to play with the power ``M`` of the sparsity term (4 by default).
