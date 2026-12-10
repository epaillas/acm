# Overview

![Pipeline Overview](../images/pipeline-overview.png)
<div style="text-align: center; margin-bottom: 10px; font-size: 0.9em; color: #666;">
    <i>A schematic overview of the <code>acm</code> pipeline.</i>
</div>

The `acm` pipeline consists in four main steps that have to be executed separately. The pipeline is designed to be modular, so that each step can be run independently from the others.

Those steps are:
1. Generate **Galaxy catalogs** from dark matter simulations.
2. Compute clustering **Estimators** on the galaxy catalogs.
3. Train a **Model** to predict the clustering statistics from cosmology and galaxy-halo connection parameters.
4. Perform **Inference** on the model to constrain cosmology and galaxy-halo connection parameters.

For each of those steps, the pipeline provides a set of tools.

::: {note}
Some parts of those tools are currently implemented in the [`sunbird`](https://github.com/florpi/sunbird) package, covered in a [dedicated section](sunbird) of the documentation.
:::
