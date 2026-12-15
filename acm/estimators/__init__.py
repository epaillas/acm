"""
Module for acm measurement estimators.

Estimators all share the same API, allowing them to be used interchangeably in the pipeline.
They store the results of the measurement in the `lsstypes` standardized format.

A compression scheme is available to combine the results of multiple measurements of the same
statistic in a single object, loaded by the Observable class.
"""
