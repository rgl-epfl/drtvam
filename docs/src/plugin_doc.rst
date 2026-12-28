.. _plugin_doc:

Overview of the plugins
=======================

Dr.TVAM extends the Mitsuba 3 framework with a few *plugins* that are specific
to the TVAM problem setting. In particular, we use custom plugins to define the
printing medium and its container, the projection system and its motion, the
volumetric sensor, and the integrator that computes the absorption map. Other
parts of Dr.TVAM directly use Mitsuba 3 plugins without modifications. In
particular we use the `shape
<https://mitsuba.readthedocs.io/en/stable/src/generated/plugins_shapes.html>`_
and `BSDF
<https://mitsuba.readthedocs.io/en/stable/src/generated/plugins_bsdfs.html>`_
plugins as they are to define the different surfaces and materials in the
printing setup. Please refer to the Mitsuba 3 documentation for more information
on these plugins.

For the custom plugins, we provide a detailed reference in the following
sections.

In the configuration file of the command line, almost all parameters have a default.
See :ref:`basic_usage` for one page with all options. In the reference below, the column
*Default* also tells which values are **required**. For the containers, the projectors and
the sensors, it refers to the configuration file. In the Python API, you have to specify
some more values, for example the ``type`` and the ``motion`` of a projector.

Plugins
-------

- :doc:`plugin_reference/container`
- :doc:`plugin_reference/projector`
- :doc:`plugin_reference/sensor`
- :doc:`plugin_reference/integrator`
- :doc:`plugin_reference/loss`
- :doc:`plugin_reference/optimizer`

Own plugins
-----------

In Python, you can register your own container, motion of the projector, or loss. Then, its name can be used as the ``type`` of the vial, as the ``motion`` of the
projector, or as the ``type`` of the loss:

.. code-block:: python

    import drtvam

    drtvam.register_geometry('my_vial', MyVial)    # Subclass of drtvam.geometry.Container
    drtvam.register_motion('my_motion', MyMotion)  # Subclass of drtvam.motion.Motion
    drtvam.register_loss('my_loss', MyLoss)        # Subclass of drtvam.loss.Loss
