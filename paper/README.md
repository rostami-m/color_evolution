# Manuscript and figures

The manuscript, compiled PDF, and all figure assets for the three-size study. Methods, complete size sensitivity, and controls are integrated into the article body. The paper links to the [code repository](https://github.com/rostami-m/color_evolution); the complete reproduction package is version **0.6.0**, tag `visionresearch-data-generation-20261206`.

From the repository root, regenerate all 12 manuscript figures and verify their numerical evidence:

```bash
python scripts/reproduce_paper.py --output generated/paper
```

The illusion guide introduces the study early in the Introduction. Seven Methods diagrams explain the experimental and analytical steps, and a Results overview precedes the detailed comparisons. Their scripts are in [visual_guides/](visual_guides/).

Build the manuscript from this directory with a LaTeX installation supporting elsarticle, for example:

```bash
tectonic visionresearch-article.tex
```

Experimental chronology and the separate cohorts are disclosed in Methods. The explanatory diagrams do not add experiments or change numerical findings. Peer-review correspondence is not part of the public code release. See the [repository README](../README.md) for full reproduction and training instructions.

The root `scripts/generate_data.py` workflow prepares the raw spectra, trains both cohorts, measures new models, computes statistics, and generates all twelve figures. `scripts/reproduce_paper.py` separately reanalyzes the retained published evidence without training. See the root README and reproduction audit for commands and the exact verification scope.
