import sys
from unittest.mock import MagicMock

import numpy as np
import pytest

from acm.estimators.galaxy_clustering.backends import EstimatorBackend
from acm.estimators.galaxy_clustering.backends.base import register_backend

# ruff: noqa: ANN001, ANN201, ARG001, ARG002, D101, D102, D103, INP001

N_DATA = 50
N_RANDOMS = 250
BOXSIZE = 100.0


@register_backend("dummyestimatorbackend")
class DummyBackend(EstimatorBackend):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._boxsize = np.array([BOXSIZE, BOXSIZE, BOXSIZE])
        self._boxcenter = np.array([50.0, 50.0, 50.0])
        self._meshsize = np.array([64, 64, 64])

    @property
    def boxsize(self):
        return self._boxsize

    @property
    def boxcenter(self):
        return self._boxcenter

    @property
    def meshsize(self):
        return self._meshsize

    @property
    def cellsize(self):
        return self._boxsize / self._meshsize

    def set_density_contrast(self, **kwargs):
        self._density_contrast = np.zeros(self.meshsize)

    def read_density_contrast(self, positions, resampler="cic"):
        rng = np.random.default_rng(42)
        return rng.uniform(0, 1, size=len(positions))

    def get_query_positions(self, method="randoms", nquery=None, seed=42):
        rng = np.random.default_rng(seed)
        if method == "randoms":
            n = nquery or 100
            cout = rng.uniform(0, 100, size=(n, 3))
        elif method == "lattice":
            n = np.prod(self.meshsize)
            cout = rng.uniform(0, 100, size=(n, 3))
        else:
            raise ValueError("method must be one of ['lattice', 'randoms']")
        return cout


@pytest.fixture
def dummy_backend(data_positions, randoms_positions):
    return DummyBackend(data_positions, randoms_positions)


@pytest.fixture
def dummy_backend_no_randoms(data_positions, boxsize):
    return DummyBackend(data_positions, boxsize=boxsize, randoms_positions=None)


@pytest.fixture
def data_positions():
    rng = np.random.default_rng(0)
    return rng.uniform(0, BOXSIZE, size=(N_DATA, 3))


@pytest.fixture
def randoms_positions():
    rng = np.random.default_rng(0)
    return rng.uniform(0, BOXSIZE, size=(N_RANDOMS, 3))


@pytest.fixture
def boxsize():
    return np.array([BOXSIZE, BOXSIZE, BOXSIZE])


@pytest.fixture
def make_estimator(data_positions, randoms_positions):
    """Instantiate any BaseEstimator subclass with a DummyBackend."""

    def _make(cls, **kwargs) -> EstimatorBackend:
        return cls(
            backend="dummyestimatorbackend",
            data_positions=data_positions,
            randoms_positions=randoms_positions,
            **kwargs,
        )

    return _make


# %% Mock estimator dependencies modules - more detailled mocks can be added in the test files themselves if needed
def pytest_configure(config):
    sys.modules["pycorr"] = MagicMock()
    sys.modules["kymatio"] = MagicMock()
