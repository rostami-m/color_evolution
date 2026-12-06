# Integrated manuscript

Scientific manuscript for the three-size study, with a compiled PDF and figure assets. Methods, complete size sensitivity, and controls are integrated into the article body. The manuscript cites the versioned code release `visionresearch-three-size-20261205` (software 0.4.0); document integration does not change the scientific software or results.

Build with a LaTeX installation supporting elsarticle, for example:

```bash
tectonic visionresearch-article.tex
```

Numerical figures can be regenerated with the commands in the repository README. Experimental history and cohort provenance are disclosed in Methods. Earlier separate-supplement versions remain in Git history. Peer-review correspondence is not part of this public code release.

The illusion guide introduces the study in the Introduction. Each of the seven Methods subsections has an explanatory diagram, and a Results overview summarizes retained data before the detailed comparisons. These additions change presentation, not experiments or numerical findings. The explanatory-figure renderers are public under [paper/visual_guides](https://github.com/rostami-m/color_evolution/tree/visionresearch-visual-guides-20261206/paper/visual_guides); the original version 0.4.0 scientific release remains unchanged.
