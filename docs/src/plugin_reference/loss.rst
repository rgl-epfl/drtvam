.. _loss:

Loss function
===================

Loss functions are a central element of any inverse problem formulation. We
define ours as children of the base ``Loss`` class, which provides a common
interface to evaluate the loss. The ``Loss`` class overrides the ``__call__``
method, which allows to call it as if it were a regular function:

.. code-block:: python

    loss_fn = L2Loss({'reduction': 'sum'})
    loss = loss_fn(y, target, patterns)

As for other plugins, the loss parameters are passed as a dictionary to the
constructor of the loss class. In the configuration file, they are in the
section ``loss``:

.. code-block:: json

    "loss": {"type": "threshold", "tl": 0.8, "tu": 0.95}

The following parameters are common to all loss functions: 

.. list-table::
    :widths: 18 14 18 50
    :header-rows: 1

    * - Key
      - Type
      - Default
      - Description

    * - ``reduction``
      - ``str``
      - ``"sum"``
      - Most objective functions compute a loss *per voxel*, which is then
        aggregated over the entire volume. The ``reduction`` parameter specifies
        how the per-voxel losses are aggregated. Possible values are ``sum`` and
        ``mean``.

Reference value
---------------

The reference expected by the loss object differs depending on the choice of
discretization (see :ref:`film`). In the case of binary discretization, the
reference is a single channel binary mask, while in the case of surface-aware
discretization, the reference is a 2-channel tensor, containing the fractional
volumes of the "inside" and "outside" sub-regions of each voxel. For both cases,
the first 3 dimensions of the reference tensor should match the resolution of
the film.

Supported objective functions
-----------------------------

L2 Loss (``L2Loss``)
^^^^^^^^^^^^^^^^^^^^

In the configuration file: ``"type": "l2"``.

This loss function computes the squared error between the predicted and target
values.
It requires no additional parameter. We do not recommend using this loss as 
the ``ThresholdedLoss`` provides better results and allows for finer control.


.. _thresholded-loss:

Thresholded loss (``ThresholdedLoss``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In the configuration file: ``"type": "threshold"``. This is the default.

This loss function uses two thresholds to penalize different parts of the
predicted volume:

* Non-object voxels whose recorded dose is *higher* than a lower threshold
  ``tl`` are penalized
* object voxels whose recorded dose is *lower* than an upper threshold ``tu >
  tl`` are penalized. 
* Finally, object voxels whose recorded dose is *higher* than ``1.0`` are also
  penalized, to avoid some regions being overexposed. 
* Additionally, a sparsity loss can be added to increase the overall energy 
  efficiency of the patterns. We prefer homogenous patterns without 
  spiking values since those reduce the overall energy of the patterns.

With ``'sum'`` reduction, its full expression is:


.. math::

   L = w_{\text{object}} \cdot \sum_{i\in\text{Object}} \operatorname{ReLU}\left(t_u - v_i\right)^K + w_{\text{void}} \cdot \sum_{i\notin\text{Object}} \operatorname{ReLU}\left(v_i - t_l\right)^K\\ + w_{\text{limit}}\cdot \sum_{i\in\text{Object}} \operatorname{ReLU}\left(v_i - 1\right)^K + w_{\text{sparsity}} \cdot \sum_{p \in \text{patterns}} p^M
   
where :math:`v_i` is the intensity value at voxel :math:`i`.
This objective function was introduced by Wechsler et al. `[2024]
<https://opg.optica.org/oe/fulltext.cfm?uri=oe-32-8-14705&id=548744>`_.

It takes the following additional parameters. See :ref:`recipe_contrast` for the
effect of the thresholds:

.. list-table::
    :widths: 18 14 18 50
    :header-rows: 1

    * - Key
      - Type
      - Default
      - Description

    * - ``K``
      - ``int``
      - 2
      - The power to which to raise the error.
    
    * - ``M``
      - ``int``
      - 4
      - The power to which to raise the pattern values in the sparsity term.

    * - ``tl``
      - ``float``
      - 0.8
      - The lower threshold, in ``[0, 1]``. It has to be lower than ``tu``.

    * - ``tu``
      - ``float``
      - 0.95
      - The upper threshold, in ``[0, 1]``.

    * - ``weight_object``
      - ``float``
      - 1
      - Weight of the object term.

    * - ``weight_void``
      - ``float``
      - 1
      - Weight of the void term.

    * - ``weight_limit``
      - ``float``
      - 1
      - Weight of the overpolymerization term.

    * - ``weight_sparsity``
      - ``float``
      - 0
      - Weight of the sparsity term. *Deprecated*: setting
        it raises a warning and it will be removed in a future version. Use
        :ref:`projector.max_pattern_value <projector>` instead to increase the
        energy efficiency of the patterns.

.. _threshold_inhibitor_loss:

Thresholded loss with inhibitor (``ThresholdedInhibitorLoss``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In the configuration file: ``"type": "threshold_inhibitor"``. This is the
default if there is a ``physical_model``, see :ref:`oxygen_inhibition`.

It compares the polymerization :math:`p` with the remaining inhibitor :math:`h`
of each voxel:

* In the object, the polymerization should be higher than the inhibitor by at
  least ``tp``, and not higher than ``top``.
* Outside of the object, the inhibitor should be higher than the polymerization
  by at least ``tinhibitor``.

.. math::

   L = w_{\text{object}} \cdot \sum_{i\in\text{Object}} \operatorname{ReLU}\left(t_p - p_i + h_i\right)^K + w_{\text{void}} \cdot \sum_{i\notin\text{Object}} \operatorname{ReLU}\left(t_\text{inhibitor} - h_i + p_i\right)^K\\ + w_{\text{limit}}\cdot \sum_{i\in\text{Object}} \operatorname{ReLU}\left(p_i - t_{op}\right)^K + w_{\text{sparsity}} \cdot \sum_{q \in \text{patterns}} q^M

It cannot be used with the surface-aware discretization. It takes the following
additional parameters:

.. list-table::
    :widths: 18 14 18 50
    :header-rows: 1

    * - Key
      - Type
      - Default
      - Description

    * - ``tp``
      - ``float``
      - 0.1
      - Threshold for the polymerization in the object.

    * - ``top``
      - ``float``
      - 0.2
      - Limit for the polymerization in the object (overpolymerization).

    * - ``tinhibitor``
      - ``float``
      - 0.2
      - Threshold for the inhibitor outside of the object.

    * - ``K``, ``M``, ``weight_object``, ``weight_void``, ``weight_limit``, ``weight_sparsity``
      - 
      - 
      - The same as for the thresholded loss.
