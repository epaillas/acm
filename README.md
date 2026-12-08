# Alternative Clustering Methods (ACM)

[![Release](https://img.shields.io/github/v/release/epaillas/acm?color=818CF8&logo=github)](https://github.com/epaillas/acm/releases)
[![License](https://img.shields.io/github/license/epaillas/acm?color=fab005)](LICENSE)
[![Tests](https://github.com/epaillas/acm/actions/workflows/release-main.yaml/badge.svg)](https://github.com/epaillas/acm/actions/workflows/release-main.yaml)
![Coverage](https://img.shields.io/endpoint?url=https://gist.githubusercontent.com/SBouchard01/3172a7fabf883fc113fb77dcb5af23c5/raw/coverage-values.json)
![CRAP](https://img.shields.io/endpoint?url=https://gist.githubusercontent.com/SBouchard01/3172a7fabf883fc113fb77dcb5af23c5/raw/crapscore-values.json)

`acm` is a cosmological analysis pipeline built for the DESI collaboration. It provides alternative methods to the standard two-point correlation function analysis, including higher-order statistics and machine learning techniques. The package is designed to be modular and extensible, allowing users to easily add new estimators and analysis methods.

> [!WARNING]
> The ACM project is a research project in constant evolution. The content of this repository may change frequently, and some features may be experimental or under development. Users are advised to check for updates regularly and to use the software with caution.

## Installation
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

> [!NOTE]
> For development, install with the `dev` extras to include testing dependencies:
> ```bash
> pip install -e .[dev]
> ```

## Documentation
The complete documentation is available at [acm.readthedocs.io](https://acm.readthedocs.io).

## Examples
You can find notebooks examples in the `nb` folder.

## Contributing
Contributions are welcome! Feel free to open issues or submit pull requests. Please follow the development workflow and code quality guidelines outlined above.
AI-assisted contributions are welcome, but you must run, test, and understand every line you submit. See the [AI Usage Policy](AI_POLICY.md) for full details.

## Development workflow
See [DEVELOPMENT.md](DEVELOPMENT.md) for information on the technical side of the codebase: environment setup, code quality, testing, and conventions.
