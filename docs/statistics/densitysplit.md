# Density-Split statistics
:::{warning}
Right now, the `cosmodesi` environement on NERSC has a version of the `pyrecon` package that breaks the `densitysplit` code.

For now, the quick fix is to use the following command on the console before calling the `densitysplit` code:

```bash
module swap pyrecon/mpi pyrecon/main
```
:::

## Overview
The density-split statistic is a clustering statistic that splits the galaxy sample into different density environments and measures the clustering of galaxies in each environment.

## The `DensitySplit` class usage

The {py:class}`~acm.estimators.galaxy_clustering.density_split.DensitySplit` class is initialized with a backend, and then requires a computation of the density contrast trough the {py:meth}`~acm.estimators.galaxy_clustering.backends.BaseBackend.set_density_contrast` method, and a computation of the quantiles trough the {py:meth}`~acm.estimators.galaxy_clustering.density_split.DensitySplit.set_quantiles` method.

When a backend with an existing density contrast is provided at initalization, the {py:meth}`~acm.estimators.galaxy_clustering.backends.BaseBackend.set_density_contrast` method is automatically called, and the quantiles are computed with the {py:meth}`~acm.estimators.galaxy_clustering.density_split.DensitySplit.set_quantiles` method.

The {py:meth}`~acm.estimators.galaxy_clustering.density_split.DensitySplit.compute` method computes the required density-split statistic in `lsstypes` format

::: {seealso}
See the `nb/densitysplit_example.ipynb` notebook for a complete example of how to use the `DensitySplit` class.
:::

---

::: {note}
*Estimator maintainer: [Enrique Paillas](https://github.com/epaillas)*
:::

## Reference/API
```{eval-rst}
.. automodule:: acm.estimators.galaxy_clustering.density_split
   :members:
   :undoc-members:
   :show-inheritance:
```
