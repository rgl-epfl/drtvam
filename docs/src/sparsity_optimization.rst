.. _sparsity_tips:

Shorter printing time (sparsity optimization)
=============================================

Often, a few pixels of the patterns are much brighter than all others. The brightest pixel uses the full power of the projector, so all other pixels
are dark, and the print takes long.

The solution is to limit the brightness with ``max_pattern_value``:

.. code-block:: json

    "projector": {"pixel_size": 0.02, "max_pattern_value": 0.1}

or in the command line:

.. code-block:: bash

    drtvam config.json -Dprojector.max_pattern_value=0.1

After each step of the optimization, all pixels which are brighter than this value are set to it. The next steps distribute the missing light to other pixels and
angles.

Example
-------
This is the benchy from :ref:`hello_print`. The left image is always the same pattern, and the top of the colorbar is the brightest pixel of all patterns.

**No limit:** the brightest pixel is 0.78. Most of the pattern is almost black.

.. image:: resources/sparsity/limit_none.png
    :width: 700
    :alt: Pattern and histogram without a limit

**Limit of 0.2:** the pattern is brighter, and the histogram is almost the same.

.. image:: resources/sparsity/limit_0.2.png
    :width: 700
    :alt: Pattern and histogram with a limit of 0.2

**Limit of 0.1:** even brighter. The gap between the object and the empty volume is smaller, but they are still separated.

.. image:: resources/sparsity/limit_0.1.png
    :width: 700
    :alt: Pattern and histogram with a limit of 0.1

**Limit of 0.05:** too low. The object and the empty volume overlap, so the print has errors.

.. image:: resources/sparsity/limit_0.05.png
    :width: 700
    :alt: Pattern and histogram with a limit of 0.05

.. list-table::
    :widths: 25 25 25 25
    :header-rows: 1

    * - ``max_pattern_value``
      - Pattern efficiency ρ
      - Printing time
      - IoU
    * - no limit (0.78)
      - 4.7%
      - 1x
      - 1.0
    * - 0.2
      - 19%
      - 3.9x shorter
      - 1.0
    * - 0.1
      - 39%
      - 8.2x shorter
      - 1.0
    * - 0.05
      - 84%
      - 16x shorter
      - 0.987

Which value should I use?
-------------------------
1. Run the optimization without a limit, and look for ``max_intensity_pattern`` in ``output_metrics.json``.
2. Use a quarter of it as ``max_pattern_value``.
3. Reduce it further, as long as the gap in the histogram is large enough for your resin.

The value is different for each setup, for example for another resin or number of patterns.

A higher ``tl`` of the loss also makes the patterns more efficient, but the gap in the histogram gets smaller. The old option ``weight_sparsity`` is deprecated.

.. _efficiency:

What is the efficiency?
-----------------------
The mean brightness of the pixels, divided by the brightest pixel of all patterns. 100% means that all pixels have the maximum brightness all the time.

- **Pattern efficiency ρ** only considers the pixels which see the object. Use it to compare patterns.
- **Total efficiency η** considers all pixels of the DMD, also the dark ones around the object. It is needed for the :ref:`energy dose <energy_dose_estimation>`.

Both are in the title of ``histogram.png`` and in ``output_metrics.json``. There, ``relative_time`` is proportional to the printing time, so you can compare
different patterns of the same setup.
