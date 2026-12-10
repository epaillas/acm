# Installation

## Installation with pip
From GitHub:
```bash
pip install acm @ git+https://github.com/epaillas/acm
```

From source:

```bash
git clone https://github.com/epaillas/acm.git
cd acm
pip install .
```

::: {note}
For development, install with the `dev` extras in editable mode to include testing dependencies:
```bash
pip install -e .[dev]
```
:::

### Installation AT NERSC
To install `acm` at NERSC, the `cosmodesi` environment already has some required packages installed. You can install the package with only the `sunbird` extra dependencies (`acm[sunbird]`) to avoid conflicts with the pre-installed packages.

If outside of NERSC, you will need to add the `cosmodesi` channel to your conda configuration to install the extras, as pip does not support "negative" dependencies (`acm[cosmodesi,sunbird]`).

### Building documentation
The documentation is built using Sphinx.
To install the required dependencies, add the `docs` extras with the package (`acm[docs]`).


<!-- The ``setup.py`` file is designed to ignore and mock the packages that have C dependencies if the environment name is ``READTHEDOCS``.
This *should* allow the documentation to be built on ReadTheDocs without any problem. -->

## Requirements
Requirements are handled in the `pyproject.toml` file.
Notable default requirements include:
- [`sunbird`](https://github.com/florpi/sunbird) to load and run the emulators
- [`lsstypes`](https://github.com/adematti/lsstypes) to read and write statistics measurements

::: {important}
`Make` and `mpicc` are required to compile some C files during the installation, make sure they are available in your environment.
:::

The package can be installed with the following dependencies:
- `cosmodesi` to install extra cosmodesi dependencies (already included in the `cosmodesi` environment at NERSC)
- `estimators` to install all the dependencies for the [estimators](pipeline/estimators)

::: {warning}
Some estimators or dark matter backends require additional dependencies that are not included in this package. Those are only required at runtime when using those backends.
:::


::: {caution}
On Windows systems with Intel processors, the `healpy` package installs `llvm-openmp` which reverts `intel-openmp` to a very low version, causing several issues - including Jupyter kernel crashes when showing plots. A quick-fix is to override the `intel-openmp` install to the latest version by hand (though we recommend using WSL instead)
:::
