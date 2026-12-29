<h1 align="center"><a href="https://drtvam.readthedocs.io/en/latest/">Dr.TVAM</a></h1>

<p align="center">
  <a href="https://rgl.epfl.ch/publications/Nicolet2024Inverse">
    <img src="https://rgl.s3.eu-central-1.amazonaws.com/media/images/papers/Nicolet2024Inverse_teaser_1.png" alt="Dr.TVAM: printing with optimized light patterns" width="100%">
  </a>
</p>

<p align="center">
  <a href="https://drtvam.readthedocs.io/en/latest/"><img src="https://img.shields.io/badge/Docs-Page-blue?style=flat-square" alt="Documentation"></a>
  <a href="https://rgl.s3.eu-central-1.amazonaws.com/media/papers/Nicolet2024Inverse.pdf"><img src="https://img.shields.io/badge/Paper-PDF-red?style=flat-square" alt="Paper PDF"></a>
  <a href="https://rgl.epfl.ch/publications/Nicolet2024Inverse"><img src="https://img.shields.io/badge/Project-Page-blue?style=flat-square" alt="Project page"></a>
  <a href="https://rgl-ci.epfl.ch/viewType.html?buildTypeId=DrTVAM_LinuxAmd64gcc9&guest=1"><img src="https://rgl-ci.epfl.ch/app/rest/builds/buildType(id:DrTVAM_LinuxAmd64gcc9)/statusIcon.svg" alt="CI status"></a>
</p>

Dr.TVAM calculates the light patterns for [Tomographic Volumetric Additive Manufacturing (TVAM)](https://www.youtube.com/watch?v=w6weg4noMIY): 3D printing in a rotating vial, in under a minute.
It simulates the physical light transport with the [Mitsuba renderer](https://www.mitsuba-renderer.org/) and optimizes the patterns on the GPU with differentiable rendering.

**To our knowledge, Dr.TVAM is currently the [fastest](#speed) and most [feature-rich](#what-it-can-do) framework for TVAM.**
If you miss a feature, or if another implementation is faster, please [open an issue](https://github.com/rgl-epfl/drtvam/issues/new).

It is free, but **strictly for [academic, non-commercial use](#license)**.

> **Online workshop in spring 2027:** after the first one in 2026, there will be another one. [Sign up here](https://forms.office.com/e/3E0SeYUR1X?origin=lprLink) to receive the details.

## Quickstart

```bash
pip install drtvam
```

Save this as `config.json`, and put [benchy.ply](https://github.com/rgl-epfl/drtvam/raw/main/docs/src/resources/benchy.ply) into the same folder (all lengths in mm, extinction in 1/mm):

```json
{
    "target": {"filename": "benchy.ply", "size": 4},
    "vial": {
        "r_int": 7,
        "r_ext": 8,
        "medium": {"ior": 1.4849, "extinction": 0.054}
    },
    "projector": {"pixel_size": 0.02}
}
```

```bash
drtvam config.json
```

Everything else has a default, for example the refractive index of the vial (`"ior": 1.5` in `"vial"`, for glass).
This takes about 5 s on an NVIDIA RTX 3060. The results are in the same folder:

| File | Content |
| --- | --- |
| `patterns.npz` | The patterns for your projector |
| `final.exr` | The simulated dose in the vial |
| `histogram.png` | The dose inside and outside of the target. The two should not overlap. |

This short configuration needs Dr.TVAM 0.10.0 or newer. Next steps: [your first print](https://drtvam.readthedocs.io/en/latest/hello_print.html),
[adapt the configuration](https://drtvam.readthedocs.io/en/latest/config_recipes.html), [all options](https://drtvam.readthedocs.io/en/latest/basic_usage.html).

**Other hardware**

| Hardware | Command |
| --- | --- |
| NVIDIA GPU (default), with [RT cores](https://developer.nvidia.com/rtx/ray-tracing) if available | `drtvam config.json` |
| Apple Silicon GPU | `drtvam --backend=metal config.json` |
| CPU, multi-threaded | `drtvam --backend=llvm config.json` |

**Development version**

```bash
pip install git+https://github.com/rgl-epfl/drtvam
```

## What it can do

- **[Scattering resins](https://drtvam.readthedocs.io/en/latest/plugin_reference/container.html)**, for example with cells or particles
- **[Any vial](https://drtvam.readthedocs.io/en/latest/plugin_reference/container.html)**: round, square, double cylindrical, or your own mesh, with refraction and reflections
- **[Overprinting](https://drtvam.readthedocs.io/en/latest/plugin_reference/container.html#occlusions)** onto or around existing parts which absorb, refract, reflect or scatter the light
- **[Collimated, telecentric and lens projectors](https://drtvam.readthedocs.io/en/latest/plugin_reference/projector.html)**, for lasers and LEDs, and your own [motion of the container](https://drtvam.readthedocs.io/en/latest/plugin_reference/projector.html#motion-models) in Python
- **[Surface-aware discretization](https://drtvam.readthedocs.io/en/latest/basic_usage.html)** for fine details with fewer voxels
- **[Oxygen inhibition and diffusion](https://drtvam.readthedocs.io/en/latest/oxygen_inhibition.html)** during the print
- **[Fast mode](https://drtvam.readthedocs.io/en/latest/performance_tips.html#fast-mode)**: more than 10x faster than Dr.TVAM 0.9 for collimated projectors without scattering, used automatically
- **[Python API](https://drtvam.readthedocs.io/en/latest/tutorials.html)** to build your own TVAM setups, with Jupyter notebooks

## Speed

A benchy with 400 x 400 x 400 voxels, 400 patterns with 400 x 400 pixels, and 40 iterations on an NVIDIA RTX 3060 (2020, 12 GB):

| Software | Index matched vial | Glass vial with refraction | Full command |
| --- | --- | --- | --- |
| **Dr.TVAM 0.10** (fast mode) | **13 s** | **17 s** | **19 s / 24 s** |
| [SwissVAMyKnife.jl](https://github.com/EPFL-LAPD/SwissVAMyKnife.jl) 0.3 (Julia) | 13 s | 21 s | 28 s / 36 s |
| Dr.TVAM 0.10, without fast mode | 64 s | 103 s | 71 s / 113 s |
| Dr.TVAM 0.9 | 185 s | 174 s | |
| [VAMToolbox](https://github.com/computed-axial-lithography/VAMToolbox) 3.0 (Python, with ASTRA on the GPU) | 194 s, without absorption | | |

**The fast mode is as fast as the common GPU packages for the Radon transform** (ASTRA, torch-radon, TIGRE), although they use a simplified physical model with straight rays and without absorption.
One simulation of the dose (500 angles, 512 x 512 x 100 voxels) takes 73 ms, and 92 ms with the refraction of a glass vial. The backprojection of the other packages takes 63 to 70 ms.
See the [benchmark](https://drtvam.readthedocs.io/en/latest/performance_tips.html#comparison-with-other-software) for all numbers.

So we expect that most other implementations in Python or MATLAB are significantly slower, often 10x, and even 100x if they run on the CPU.

See the [performance tips](https://drtvam.readthedocs.io/en/latest/performance_tips.html) for your setup.

<details>
<summary>Older benchmarks, also with scattering and a server GPU (May 2025, development version of Dr.TVAM 0.3.0, without fast mode)</summary>

Hardware:

- **RTX 3060 12 GB (2020)**: entry-level consumer GPU
- **L40S 48 GB (2022)**: professional GPU, used primarily in server clusters

Setup: a benchy with a size of 10 mm, pixel size of 25 µm, 400 x 400 pixels on the DMD, 400 angles, 40 iterations with the gradient-based L-BFGS optimizer.

| Configuration | Rays per pixel | Time (RTX 3060) | Time (L40S) |
| --- | --- | --- | --- |
| Julia, based on the Radon transform | 1 | 3 min 17 s | |
| Dr.TVAM index matched | 1 | 2 min 2 s | 20 s |
| Dr.TVAM cylindrical | 1 | 2 min 10 s | 23 s |
| Dr.TVAM square | 1 | 2 min 15 s | 20 s |
| Dr.TVAM cylindrical, scattering | 16 | 1 h 40 min | 14 min 10 s |
| Dr.TVAM square, scattering | 16 | 1 h 40 min | 14 min 20 s |
| Dr.TVAM square, scattering (surface-aware loss, black pixels disabled) | 16 | 25 min | 3 min 45 s |

</details>

## Videos

<a href="https://www.youtube.com/watch?v=w6weg4noMIY"><img src="https://raw.githubusercontent.com/rgl-epfl/drtvam/main/docs/src/resources/video_teaser.png" alt="Teaser video on YouTube" width="400"></a>

- [Inverse Rendering for Tomographic Volumetric Additive Manufacturing](https://www.youtube.com/watch?v=w6weg4noMIY) (SIGGRAPH Asia 2024)
- Overprinting of a perfusion system with a [straight](https://www.youtube.com/watch?v=hcGiqgsrHJw), a [helical](https://www.youtube.com/watch?v=hzufPDL6bAw) and [branched channels](https://www.youtube.com/watch?v=ePuIFgeUbNk)

## Help and documentation

- **Documentation:** [drtvam.readthedocs.io](https://drtvam.readthedocs.io/en/latest/), including [common mistakes](https://drtvam.readthedocs.io/en/latest/common_mistakes.html)
- **Questions or problems:** [open an issue](https://github.com/rgl-epfl/drtvam/issues/new), we are happy to help
- **Changes:** [release notes](https://github.com/rgl-epfl/drtvam/blob/main/docs/src/release_notes.rst)

## License

**Dr.TVAM is strictly for academic, non-commercial use.** It is free for this purpose, any commercial use is not allowed.
Publications have to contain the sentence "This work is built on Dr.TVAM", and it must not be distributed to others without a written permission of EPFL. See the [LICENSE](https://github.com/rgl-epfl/drtvam/blob/main/LICENSE) for the full terms.

## Publications

If you use Dr.TVAM in academic work, please cite **Inverse Rendering for Tomographic Volumetric Additive Manufacturing** (2024, last entry).
If you print onto or around existing parts, please also cite **Overprinting with Tomographic Volumetric Additive Manufacturing** (2026).

The repositories contain the config files of the papers, which are good starting points. Click on a paper for the links and the BibTeX entry:

<details>
<summary><b>Overcoming Scattering in High-Cell-Density Tomographic Volumetric Bioprinting Using Computational Light Optimization</b>, Advanced Science (2026)</summary>

Qianyi Zhang, Felix Wechsler, Viola Sgarminato, Christophe Moser, Riccardo Rizzo. Advanced Science (2026), e79326.

[Paper](https://doi.org/10.1002/advs.79326) · [arXiv](https://arxiv.org/abs/2608.05347) · [Config files](https://github.com/EPFL-LAPD/Overcoming-scattering-in-high-cell-density-tomographic-volumetric-bioprinting)

```bibtex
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
```

</details>

<details>
<summary><b>Tomographic Printing in a Chip: A Versatile Platform for Biomimetic 3D Organ-on-Chip</b>, Advanced Healthcare Materials (2026)</summary>

Riccardo Rizzo, Viola Sgarminato, Felix Wechsler, Christophe Moser. Advanced Healthcare Materials 15(33), e71504 (2026).

[Paper](https://doi.org/10.1002/adhm.71504) · [bioRxiv](https://www.biorxiv.org/content/10.64898/2026.02.26.708161.full) · [Config files](https://github.com/EPFL-LAPD/Tomographic-Printing-in-a-Chip-A-Versatile-Platform-for-Biomimetic-3D-Organ-on-Chip)

```bibtex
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
```

</details>

<details>
<summary><b>Antagonistic Dual-Wavelength Tomographic Volumetric Additive Manufacturing</b>, ChemRxiv (2026)</summary>

Quinten Thijssen, Felix Wechsler, Antonio J. Ortega, Joshua A. Carroll, Christophe Moser, Sandra Van Vlierberghe, Christopher Barner-Kowollik. ChemRxiv (2026).

[Preprint](https://doi.org/10.26434/chemrxiv.15006647/v1) · [PDF](https://chemrxiv.org/doi/pdf/10.26434/chemrxiv.15006647/v1) · [Code and config files](https://github.com/EPFL-LAPD/Antagonistic-Dual-Wavelength-Tomographic-Volumetric-Additive-Manufacturing)

```bibtex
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
```

</details>

<details>
<summary><b>Too Big, Too Small, Too O₂: The Pandoro Effect from Oxygen Gradients in Tomographic Volumetric Additive Manufacturing</b>, Biofabrication (2026)</summary>

Riccardo Rizzo, Felix Wechsler, Qianyi Zhang, Christophe Moser. Biofabrication 18(3), 035037 (2026).

[Paper](https://doi.org/10.1088/1758-5090/ae8a84) · [arXiv](https://arxiv.org/abs/2604.06313) · [Code and config files](https://github.com/EPFL-LAPD/The-Pandoro-Effect-in-Tomographic-Volumetric-Additive-Manufacturing)

```bibtex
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
  url = {https://doi.org/10.1088/1758-5090/ae8a84}
}
```

</details>

<details>
<summary><b>Overprinting with Tomographic Volumetric Additive Manufacturing</b>, Nature Communications (2026)</summary>

Felix Wechsler, Viola Sgarminato, Riccardo Rizzo, Baptiste Nicolet, Wenzel Jakob, Christophe Moser. Nature Communications 17, 7312 (2026).

[Paper](https://doi.org/10.1038/s41467-026-73477-3) · [arXiv](https://arxiv.org/abs/2507.13842) · [Config files](https://github.com/EPFL-LAPD/Overprinting-with-Tomographic-Volumetric-Additive-Manufacturing)

```bibtex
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
```

</details>

<details>
<summary><b>A unified multiscale 3D printer combining single-photon Tomographic Volumetric Additive Manufacturing and Two-Photon Polymerization</b>, arXiv (2026)</summary>

Buse Unlu, Felix Wechsler, Ye Pu, Christophe Moser. arXiv:2601.13457 (2026).

[Preprint](https://arxiv.org/abs/2601.13457) · [Config files](https://github.com/EPFL-LAPD/A-unified-multiscale-3D-printer-combining-single-photon-TVAM-and-Two-Photon-Polymerization)

```bibtex
@misc{unlu2026unifiedmultiscale3dprinter,
  title = {A unified multiscale 3D printer combining single-photon Tomographic Volumetric Additive Manufacturing and Two-Photon Polymerization},
  author = {Unlu, Buse and Wechsler, Felix and Pu, Ye and Moser, Christophe},
  year = {2026},
  eprint = {2601.13457},
  archivePrefix = {arXiv},
  primaryClass = {physics.optics},
  url = {https://arxiv.org/abs/2601.13457}
}
```

</details>

<details>
<summary><b>Inverse Rendering for Tomographic Volumetric Additive Manufacturing</b>, ACM Transactions on Graphics (2024)</summary>

Baptiste Nicolet, Felix Wechsler, Jorge Madrid-Wolff, Christophe Moser, Wenzel Jakob. ACM Transactions on Graphics (Proceedings of SIGGRAPH Asia) 43(6), article 228 (2024).

[Paper](https://doi.org/10.1145/3687924) · [PDF](https://rgl.s3.eu-central-1.amazonaws.com/media/papers/Nicolet2024Inverse.pdf) · [Project page](https://rgl.epfl.ch/publications/Nicolet2024Inverse) · [Code](https://github.com/rgl-epfl/drtvam)

```bibtex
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
  keywords = {inverse rendering, differentiable rendering, additive manufacturing, scattering}
}
```

</details>

See also the [overview in the documentation](https://drtvam.readthedocs.io/en/latest/references.html), with one sentence about each paper.

## Authors

[Baptiste Nicolet](https://bnicolet.com/) · [Felix Wechsler](https://www.felixwechsler.science/) · [Jorge Madrid-Wolff](https://www.linkedin.com/in/jorge-madrid-wolff/) · [Christophe Moser](https://www.epfl.ch/labs/lapd/page-67957-en-html/) · [Wenzel Jakob](https://rgl.epfl.ch/people/wjakob)
