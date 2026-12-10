"""
Backends for Galaxy Clustering Estimators.

This module handles the different backends used in the estimators to create
mesh fields from galaxy catalogs and compute density contrasts.
"""

from .base import EstimatorBackend, load_backend
