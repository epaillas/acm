# Credits

## Contributors to the ACM pipeline
- Gillian Beltz-Mohrmann
- Simon Bouchard
- Carolina Cuesta-Lazaro
- Jean-Marc Colley
- Zhejie Ding
- Nathan Findlay
- Daniel Forero-Sanchez
- Tristan Fraser
- Wei Liu
- James Morawetz
- Krishna Naudoo
- Enrique Paillas
- Mathilde Pinon
- Antoine Rocher
- Georgios Valogiannis
- Sihan Yuan

<sub><sup>*last updated on 2026/12/09*</sup></sub>

## Special thanks
- **Georgios Valogiannis** for providing his wavelet scattering transform code, which is based around the Kymatio package (https://www.kymat.io/).
- **Mathilde Pinon** for the implementation of the density field cumulants.
- **Wei Liu** for the implementation of the Minkowski Functionals.
- **Carolina Cuesta Lazaro** for inspiration from her ili-summarizer code (https://github.com/florpi/ili-summarizer).

## Dependencies
- Mesh routines for particle assignment and FFT calculations are based on [`pyrecon`](https://github.com/cosmodesi/pyrecon).
- Correlation function measurements are based on [`pycorr`](https://github.com/cosmodesi/pycorr/).
- Power spectrum measurements are based on [`pypower`](https://github.com/cosmodesi/pypower/).
- The bispectrum estimator uses a wrapper around the [`PolyBin3D`](https://github.com/oliverphilcox/PolyBin3D) code developed by Oliver Philcox & Thomas Flöss.
- The voxel voids estimator uses a wrapper around the [`Revolver`](https://github.com/seshnadathur/Revolver) code developed by Seshadri Nadathur.


## Citations
:::{admonition} TODO
:class: error
Cite the paper (papers ?) that describe the pipeline and ACM in general
example page : https://abacussummit.readthedocs.io/en/latest/citation.html
:::

:::{admonition} Question ?
:class: important
Or, just use the CITATION.cff file in the repo root, and link to it here ?
:::
