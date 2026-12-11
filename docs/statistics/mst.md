# Minimum Spanning Tree Statistics

The minimum spanning tree (MST), a graph constructed from a distribution of points, draws lines between pairs of points so that all points are linked in a single skeletal structure. The structure/tree contains no loops and the minimal possible total edge length.

<p style="text-align:center;">
    <img src="../images/mst_example.png" width="500" height="500"/>
</p>
<p style="text-align:center;">
    <em>An example MST constructed from a random subset of points.</em>
</p>


The estimator can be used to compute *percolation* statistics, which are a way to characterise paths eminating from a single point.

<p style="text-align:center;">
    <img src="../images/percolation_example.png" width="500" height="500"/>
</p>
<p style="text-align:center;">
    <em>The percolation paths from a point marked by 'x'. The colormap corresponds to the number of edges percolating along the MST from a single point. The lengths of the paths and the straightline distance between end points are extracted to measure properties of the MST.</em>
</p>

## Example of measuring the MST with the ``MinimumSpanningTree`` class

::: {seealso}
See the `nb/mst_example.ipynb` notebook for a complete example of how to use the `MinimumSpanningTree` class.
:::

---

::: {note}
*Estimator maintainer: Krishna Naidoo*
:::

## Reference/API
```{eval-rst}
.. automodule:: acm.estimators.galaxy_clustering.mst
   :members:
   :undoc-members:
   :show-inheritance:
```
