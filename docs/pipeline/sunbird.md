# [Sunbird](https://github.com/florpi/sunbird)

Some parts of the ACM analysis pipeline are handled by the [Sunbird](https://github.com/florpi/sunbird) package.
Those include:
- The model creation and training
- The priors definitions and sampling
- The inference samplers

The documentation of those elements is available in the [Sunbird documentation](https://pysunbird.readthedocs.io/en/latest/).

::: {note}
Sunbird models are based on PyTorch, and can be loaded trough the {py:class}`~acm.observables.model.ObservableModel` class.
:::
