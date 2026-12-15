"""
Module for Galaxy clustering estimators.

All estimators require a `backend` argument at initialization, which handles the galaxy
assignation to mesh and density contrast computation.

The BaseEstimator class provides a common interface for all estimators,
allowing them to be used interchangeably in the pipeline.
It also provides methods to load a similar result from file, and to plot this result in a standardized way.
The results of the measurement are stored in the `lsstypes` standardized format.
"""
