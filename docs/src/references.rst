.. _references:

Publications
============

Dr.TVAM has been used and verified in the following publications.

**Which one to cite?** If you use Dr.TVAM, please cite :ref:`Inverse Rendering for TVAM <paper_inverse_rendering>`. If you print onto or around
existing parts, please also cite :ref:`Overprinting with TVAM <paper_overprinting>`.

**Config files:** the repositories contain the config files of the papers, which are good starting points for your own prints. New versions of
Dr.TVAM have different defaults, so an old config can give a different result. To reproduce a paper, install the version which is
given in the README of its repository, for example ``pip install drtvam==0.8.0``.


2026
----

Overcoming Scattering in High-Cell-Density Tomographic Volumetric Bioprinting Using Computational Light Optimization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Qianyi Zhang, Felix Wechsler, Viola Sgarminato, Christophe Moser, Riccardo Rizzo. *Advanced Science* (2026), e79326.

`Paper <https://doi.org/10.1002/advs.79326>`__ | `arXiv <https://arxiv.org/abs/2608.05347>`__ | `Config files <https://github.com/EPFL-LAPD/Overcoming-scattering-in-high-cell-density-tomographic-volumetric-bioprinting>`__

Dr.TVAM optimized the patterns for resins which scatter the light because of their high cell density, up to 4.1 x 10\ :sup:`7` cells/mL in
combination with refractive index matching.

.. raw:: html

   <details>
   <summary><a>BibTeX (click to expand)</a></summary>

.. code-block:: bibtex

    @article{Zhang_2026,
      title = {Overcoming Scattering in High-Cell-Density Tomographic Volumetric Bioprinting Using Computational Light Optimization},
      author = {Zhang, Qianyi and Wechsler, Felix and Sgarminato, Viola and Moser, Christophe and Rizzo, Riccardo},
      journal = {Advanced Science},
      publisher = {Wiley},
      year = {2026},
      month = dec,
      issn = {2198-3844},
      doi = {10.1002/advs.79326},
      url = {https://doi.org/10.1002/advs.79326}
    }

.. raw:: html

   </details>

Tomographic Printing in a Chip: A Versatile Platform for Biomimetic 3D Organ-on-Chip
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Riccardo Rizzo, Viola Sgarminato, Felix Wechsler, Christophe Moser. *Advanced Healthcare Materials* 15(33), e71504 (2026).

`Paper <https://doi.org/10.1002/adhm.71504>`__ | `bioRxiv <https://www.biorxiv.org/content/10.64898/2026.02.26.708161.full>`__ | `Config files <https://github.com/EPFL-LAPD/Tomographic-Printing-in-a-Chip-A-Versatile-Platform-for-Biomimetic-3D-Organ-on-Chip>`__

Dr.TVAM optimized the patterns to print 3D channels directly inside of custom-designed, preassembled microfluidic chips.

.. raw:: html

   <details>
   <summary><a>BibTeX (click to expand)</a></summary>

.. code-block:: bibtex

    @article{TVAM_in_a_chip,
      title = {Tomographic Printing in a Chip: A Versatile Platform for Biomimetic 3D Organ-on-Chip},
      author = {Rizzo, Riccardo and Sgarminato, Viola and Wechsler, Felix and Moser, Christophe},
      journal = {Advanced Healthcare Materials},
      publisher = {Wiley},
      volume = {15},
      number = {33},
      pages = {e71504},
      year = {2026},
      month = aug,
      issn = {2192-2659},
      doi = {10.1002/adhm.71504},
      url = {https://doi.org/10.1002/adhm.71504},
      keywords = {bioprinting, microfluidics, organ-on-chip, photochemistry, tomographic, TVAM, volumetric printing}
    }

.. raw:: html

   </details>

Antagonistic Dual-Wavelength Tomographic Volumetric Additive Manufacturing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Quinten Thijssen, Felix Wechsler, Antonio J. Ortega, Joshua A. Carroll, Christophe Moser, Sandra Van Vlierberghe, Christopher Barner-Kowollik. *ChemRxiv* (2026).

`Preprint <https://doi.org/10.26434/chemrxiv.15006647/v1>`__ | `PDF <https://chemrxiv.org/doi/pdf/10.26434/chemrxiv.15006647/v1>`__ | `Code and config files <https://github.com/EPFL-LAPD/Antagonistic-Dual-Wavelength-Tomographic-Volumetric-Additive-Manufacturing>`__

Dr.TVAM optimized the patterns for two wavelengths: 405 nm starts the polymerization, and 365 nm releases an inhibitor which suppresses the
background dose.

.. raw:: html

   <details>
   <summary><a>BibTeX (click to expand)</a></summary>

.. code-block:: bibtex

    @article{antagonistic_TVAM,
      title = {Antagonistic Dual-Wavelength Tomographic Volumetric Additive Manufacturing},
      author = {Thijssen, Quinten and Wechsler, Felix and Ortega, Antonio J. and Carroll, Joshua A. and Moser, Christophe
                and Van Vlierberghe, Sandra and Barner-Kowollik, Christopher},
      journal = {ChemRxiv},
      volume = {2026},
      number = {0728},
      year = {2026},
      month = jul,
      doi = {10.26434/chemrxiv.15006647/v1},
      url = {https://doi.org/10.26434/chemrxiv.15006647/v1}
    }

.. raw:: html

   </details>

Too Big, Too Small, Too O₂: The Pandoro Effect from Oxygen Gradients in Tomographic Volumetric Additive Manufacturing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Riccardo Rizzo, Felix Wechsler, Qianyi Zhang, Christophe Moser. *Biofabrication* 18(3), 035037 (2026).

`Paper <https://doi.org/10.1088/1758-5090/ae8a84>`__ | `arXiv <https://arxiv.org/abs/2604.06313>`__ | `Code and config files <https://github.com/EPFL-LAPD/The-Pandoro-Effect-in-Tomographic-Volumetric-Additive-Manufacturing>`__

Dr.TVAM was extended with a model for the consumption and diffusion of oxygen, and optimized patterns which compensate for a vertical oxygen
gradient in the vial.

.. raw:: html

   <details>
   <summary><a>BibTeX (click to expand)</a></summary>

.. code-block:: bibtex

    @article{pandoro_TVAM,
      title = {Too big, too small, too {O$_2$}: the {Pandoro} effect from oxygen gradients in tomographic volumetric additive manufacturing},
      author = {Rizzo, Riccardo and Wechsler, Felix and Zhang, Qianyi and Moser, Christophe},
      journal = {Biofabrication},
      publisher = {IOP Publishing},
      volume = {18},
      number = {3},
      pages = {035037},
      year = {2026},
      month = jul,
      doi = {10.1088/1758-5090/ae8a84},
      url = {https://doi.org/10.1088/1758-5090/ae8a84},
      abstract = {Tomographic volumetric additive manufacturing (TVAM) enables rapid, layerless biofabrication; however, its application to
                  thermoreversible hydrogels is often compromised by complex photochemical kinetics such as inhibitor effects
                  including varying concentration and diffusion. In this study, we identify and characterize a recurrent printing
                  artifact-termed the Pandoro effect-manifesting as a truncated-cone distortion caused by premature
                  polymerization at the vial bottom and inhibition at the top. We demonstrate that this phenomenon originates
                  from a vertical oxygen gradient driven by the thermal cycling of resin preparation: heating depletes dissolved
                  oxygen, while subsequent cooling induces diffusion-limited re-oxygenation from the air–resin interface. To
                  mitigate this, we present a multi-tiered strategy. First, we introduce a coupled ray-optical and photochemical
                  optimization model that rigorously accounts for spatially heterogeneous inhibitor concentrations. Unlike
                  conventional threshold-based approaches, this differentiable framework explicitly simulates the spatiotemporal
                  reaction-diffusion dynamics of oxygen depletion, allowing the inverse solver to predictively compensate for
                  local inhibition gradients. Complementing this algorithmic correction, we validate two process-based
                  interventions: the elimination of the air–resin interface and the control of headspace atmosphere. We
                  demonstrate that these strategies effectively suppress the Pandoro effect and are compatible with cell-laden
                  resins. This work establishes guidelines for reproducible volumetric bioprinting and expands our open-source
                  Dr.TVAM platform with inhibition-aware polymerization modeling capabilities.}
    }

.. raw:: html

   </details>

.. _paper_overprinting:

Overprinting with Tomographic Volumetric Additive Manufacturing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Felix Wechsler, Viola Sgarminato, Riccardo Rizzo, Baptiste Nicolet, Wenzel Jakob, Christophe Moser. *Nature Communications* 17, 7312 (2026).

`Paper <https://doi.org/10.1038/s41467-026-73477-3>`__ | `arXiv <https://arxiv.org/abs/2507.13842>`__ | `Config files <https://github.com/EPFL-LAPD/Overprinting-with-Tomographic-Volumetric-Additive-Manufacturing>`__

Dr.TVAM optimized the patterns to print onto or around existing parts which absorb, refract, reflect or scatter the light, in round and
square vials, for laser and LED projectors.

.. raw:: html

   <details>
   <summary><a>BibTeX (click to expand)</a></summary>

.. code-block:: bibtex

    @article{wechsler_overprinting_TVAM,
      title = {Overprinting with tomographic volumetric additive manufacturing},
      author = {Wechsler, Felix and Sgarminato, Viola and Rizzo, Riccardo and Nicolet, Baptiste and Jakob, Wenzel and Moser, Christophe},
      journal = {Nature Communications},
      publisher = {Nature Publishing Group},
      volume = {17},
      number = {1},
      pages = {7312},
      year = {2026},
      month = jun,
      issn = {2041-1723},
      doi = {10.1038/s41467-026-73477-3},
      url = {https://www.nature.com/articles/s41467-026-73477-3},
      rights = {2026 The Author(s)},
      language = {en}
    }

.. raw:: html

   </details>

A unified multiscale 3D printer combining single-photon Tomographic Volumetric Additive Manufacturing and Two-Photon Polymerization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Buse Unlu, Felix Wechsler, Ye Pu, Christophe Moser. *arXiv*:2601.13457 (2026).

`Preprint <https://arxiv.org/abs/2601.13457>`__ | `Config files <https://github.com/EPFL-LAPD/A-unified-multiscale-3D-printer-combining-single-photon-TVAM-and-Two-Photon-Polymerization>`__

Dr.TVAM optimized the patterns for millimeter-scale structures which are overprinted on a glass rod, before two-photon polymerization adds
the fine details.

.. raw:: html

   <details>
   <summary><a>BibTeX (click to expand)</a></summary>

.. code-block:: bibtex

    @misc{unlu2026unifiedmultiscale3dprinter,
      title = {A unified multiscale 3D printer combining single-photon Tomographic Volumetric Additive Manufacturing and Two-Photon Polymerization},
      author = {Unlu, Buse and Wechsler, Felix and Pu, Ye and Moser, Christophe},
      year = {2026},
      eprint = {2601.13457},
      archivePrefix = {arXiv},
      primaryClass = {physics.optics},
      url = {https://arxiv.org/abs/2601.13457}
    }

.. raw:: html

   </details>


2024
----

.. _paper_inverse_rendering:

Inverse Rendering for Tomographic Volumetric Additive Manufacturing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Baptiste Nicolet, Felix Wechsler, Jorge Madrid-Wolff, Christophe Moser, Wenzel Jakob. *ACM Transactions on Graphics* (Proceedings of SIGGRAPH Asia) 43(6), article 228 (2024).

`Paper <https://doi.org/10.1145/3687924>`__ | `PDF <https://rgl.s3.eu-central-1.amazonaws.com/media/papers/Nicolet2024Inverse.pdf>`__ | `Project page <https://rgl.epfl.ch/publications/Nicolet2024Inverse>`__ | `Code <https://github.com/rgl-epfl/drtvam>`__

This paper introduces Dr.TVAM: the patterns are optimized with physically based differentiable rendering, including scattering resins, vials
which are not round, and a surface-aware discretization.

.. raw:: html

   <details>
   <summary><a>BibTeX (click to expand)</a></summary>

.. code-block:: bibtex

    @article{nicolet2024inverse,
      title = {Inverse Rendering for Tomographic Volumetric Additive Manufacturing},
      author = {Nicolet, Baptiste and Wechsler, Felix and Madrid-Wolff, Jorge and Moser, Christophe and Jakob, Wenzel},
      journal = {ACM Transactions on Graphics (Proceedings of SIGGRAPH Asia)},
      publisher = {Association for Computing Machinery},
      address = {New York, NY, USA},
      volume = {43},
      number = {6},
      articleno = {228},
      numpages = {17},
      year = {2024},
      month = dec,
      issn = {0730-0301},
      doi = {10.1145/3687924},
      url = {https://doi.org/10.1145/3687924},
      keywords = {inverse rendering, differentiable rendering, additive manufacturing, scattering},
      abstract = {Tomographic Volumetric Additive Manufacturing (TVAM) is an emerging 3D printing technology that can create complex objects in
                  under a minute. The key idea is to project intense light patterns onto a rotating vial of photo-sensitive
                  resin, causing polymerization where the cumulative dose of these patterns reaches the polymerization threshold.
                  We formulate the pattern calculation as an inverse light transport problem and solve it via physically based
                  differentiable rendering. In doing so, we address longstanding limitations of prior work by accurately modeling
                  and correcting for scattering in composite resins, printing in non-symmetric vials, and supporting unusual
                  printing geometries. We also introduce an improved discretization scheme that exploits the ray tracing
                  operation to mitigate resolution-related artifacts in prints. We demonstrate the benefits of our method in
                  real-world experiments, where our computed patterns produce prints with an improved fidelity.}
    }

.. raw:: html

   </details>
