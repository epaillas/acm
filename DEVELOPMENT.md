# Development workflow

This document covers the technical side of the codebase: environment setup, code quality, testing, and conventions.
Read [CONTRIBUTING.md](CONTRIBUTING.md) for information on the process side: how to contribute, submit issues, and make pull requests.

## Project structure
The project follows a standard Python package structure:
```
<package-name>/
├── acm/                # Python package
├── tests/              # Test suite
├── nb/                 # Jupyter notebooks
└── docs/               # Documentation
```

---

## Development setup
Clone the repository and install the package in editable mode with development dependencies:
```bash
pip install -e .[dev]
```

### Cython building
The Cython files can be rebuilt (*only in editable mode*) with:
```bash
python setup.py build_ext --inplace
python setup.py clean --all # Clean up build files
```

> [!NOTE]
> The `cython` files are automatically built when installing the package, so you should not need to run this command unless you modify the Cython files.

## Running Tests
Tests are run using `pytest`. To run the test suite with coverage reporting:
```bash
pytest --cov=acm --cov-report=term-missing
```

## Code quality
- Type checking: `ty check acm`
- Linting: `ruff check .`
- Formatting: `ruff format .`
- Test: `pytest --cov=acm --cov-report=term-missing`
- CRAP score: `crap4py acm/ --lcov lcov.info --max-crap 10` (requires `--cov-report=lcov:lcov.info` in the test command)

All must pass before a change is considered done (CI enforces this through GitHub Actions).

> [!TIP]
> [CRAP scores](https://github.com/unclebob/crapper) should be below 10, [Dryer scores](https://github.com/unclebob/dryer) should be below 0.8.
> This is not necessarily a hard limit and not enforced by CI, but it is a good guideline to keep code maintainable (CI only implements a simple CRAP score check).

### Commit hooks
The project uses [`pre-commit`](https://pre-commit.com/) to run linters and formatters before committing. Install the pre-commit hooks with:
```bash
pip install pre-commit
pre-commit install
```

Once installed, `pre-commit` will automatically run the configured hooks on `git commit`, preventing the push of code that doesn't meet the project's quality standards.

---

## Branch naming
The project follows the [git-flow](https://nvie.com/posts/a-successful-git-branching-model/) branching model, with a `main` branch for stable releases and a `dev` branch for ongoing development.

Work branches should be created from `dev` and named descriptively, e.g., `feature/add-new-analysis`, `bugfix/fix-typo`, `refactor/optimize-function`.

## Commit Messages
Commits should follow [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>(<scope>): <subject>
```

**Types:** `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`, `perf`

PR titles targeting `dev` or `main` must follow the same format. Release impact is derived from commit type:

| Type                                            | Release impact |
| ----------------------------------------------- | -------------- |
| `feat`                                          | Minor          |
| `fix`, `perf`, `refactor`                       | Patch          |
| `docs`, `ci`, `build`, `chore`, `test`, `style` | Changelog only |

Feature work is squash-merged into `dev`.

## Releases
Versions follow [semantic versioning](https://semver.org/) (`<major>.<minor>.<patch>`).

Release is done by promoting the `dev` branch to main (`git merge --ff-only dev`), which triggers a GitHub Actions workflow that builds a new tag with release notes.
