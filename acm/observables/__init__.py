"""
Module containing the acm Observable classes, that handle the data access and processing.

- The `Observable` class is a factory that loads the appropriate observable class based on the input data.
- The `ObservableModel` class is a wrapper around `sunbird` models to have consistent typing and API with the other observables.
- The `CombinedObservable` class is a wrapper around multiple observables to combine their results in a single object
"""

from .combined import CombinedObservable
from .factory import Observable
from .model import ObservableModel
