# Fresh-seed confirmation of the size sweep

All 20 fresh matched seeds (30–49), all four model modes, and all five training sizes (9, 15, 21, 27, 45 pixels) are complete: 100 configurations and 400 network records. Every size was newly trained. The pilot motivated the hypotheses; none of its observations is pooled into these tests.

Intervals condition on the fixed scene partition and resample network seeds. Undefined calibration values remain null; every denominator is reported. No training-performance gate selects seeds. A confirmation on new seeds tests network-level reproducibility under the same data split, not generalization to new scenes or biological systems.

## Prespecified confirmation family

Four two-sided exact paired sign tests, with Holm adjustment across all four. Expected directions were specified before these seeds were trained. Sign tests describe the balance of positive versus negative nonzero differences; bootstrap intervals describe mean differences. A small adjusted p-value alone does not establish the predicted direction.

| Hypothesis | Mean difference [95% CI] | Expected direction | Two-sided sign p | Holm p | Positive / negative / ties |
|---|---|---|---|---|---|
| H1: Classifier common-9 response: 15 minus 9 training pixels | 0.022352 [0.015422, 0.029528] (n=19/20) | positive | 7.6294e-05 | 0.00030518 | 18 / 1 / 0 |
| H2: Classifier native response: 45 minus 9 pixels | -0.0086321 [-0.018483, 0.0023515] (n=19/20) | negative | 0.063568 | 0.063568 | 5 / 14 / 0 |
| H3: Classifier amplitude-based count: 15 minus 9 training pixels | -2 [-2.8, -1.2] (n=20/20) | negative | 0.00097656 | 0.0029297 | 1 / 14 / 5 |
| H4: Classifier common-9 early gain (15−9) minus later gain (45−15) | 0.010274 [-0.00097899, 0.020183] (n=19/20) | positive | 0.019211 | 0.038422 | 15 / 4 / 0 |

H4 tests whether the gain from 9 to 15 exceeds the subsequent gain from 15 to 45. These intervals span 6 and 30 pixels, respectively. A positive result means the early change exceeds the later change. Interpreted alongside H1 and the complete curve, this can support an early concentration of an increase. It alone does not establish monotonic growth, a precise transition, asymptote, or equivalence of larger sizes.

## Secondary control interactions

The common-9 response change from 9 to 45 training pixels is compared between classifier and each control. The three two-sided tests form a separate Holm family. Their direction is not assumed.

| Interaction | Mean difference [95% CI] | Two-sided sign p | Holm p | Positive / negative / ties |
|---|---|---|---|---|
| Common-9 training-size change (45−9): classifier minus Initialization | 0.03443 [0.024971, 0.044786] (n=19/20) | 3.8147e-06 | 1.1444e-05 | 19 / 0 / 0 |
| Common-9 training-size change (45−9): classifier minus Regressor | 0.019101 [0.0077149, 0.030622] (n=19/20) | 0.00072861 | 0.00072861 | 17 / 2 / 0 |
| Common-9 training-size change (45−9): classifier minus Shuffled labels | 0.03013 [0.02129, 0.038471] (n=17/20) | 0.00027466 | 0.00054932 | 16 / 1 / 0 |

## Common 9×9 probe: all four model modes

Table uses seeds valid at every training size within each mode; per-size available-case summaries are also retained in JSON.

| Mode | 9 pixels | 15 pixels | 21 pixels | 27 pixels | 45 pixels |
|---|---|---|---|---|---|
| Initialization | 0.059769 [0.044212, 0.073019] (n=20/20) | 0.059769 [0.044212, 0.073019] (n=20/20) | 0.059769 [0.044212, 0.073019] (n=20/20) | 0.059769 [0.044212, 0.073019] (n=20/20) | 0.059769 [0.044212, 0.073019] (n=20/20) |
| Classifier | 0.02066 [0.0094369, 0.030776] (n=19/20) | 0.043012 [0.034339, 0.050688] (n=19/20) | 0.0493 [0.042855, 0.05454] (n=19/20) | 0.049456 [0.044445, 0.053672] (n=19/20) | 0.05509 [0.052741, 0.057264] (n=19/20) |
| Regressor | 0.048785 [0.040475, 0.05575] (n=20/20) | 0.056007 [0.051992, 0.059909] (n=20/20) | 0.060058 [0.05661, 0.063385] (n=20/20) | 0.058113 [0.052379, 0.063156] (n=20/20) | 0.063311 [0.060763, 0.066121] (n=20/20) |
| Shuffled labels | 0.054354 [0.047797, 0.060587] (n=16/20) | 0.055293 [0.049484, 0.060226] (n=16/20) | 0.054968 [0.050014, 0.05954] (n=16/20) | 0.058013 [0.052934, 0.063042] (n=16/20) | 0.060498 [0.053155, 0.068279] (n=16/20) |

## All specified native measurements

| Mode / measurement | 9 pixels | 15 pixels | 21 pixels | 27 pixels | 45 pixels |
|---|---|---|---|---|---|
| untrained/chromatic_amplitude | 0.19201 [0.18632, 0.19777] (n=20/20) | 0.19201 [0.18632, 0.19777] (n=20/20) | 0.19201 [0.18632, 0.19777] (n=20/20) | 0.19201 [0.18632, 0.19777] (n=20/20) | 0.19201 [0.18632, 0.19777] (n=20/20) |
| untrained/normalized_chromatic_energy | 0.6831 [0.65642, 0.70875] (n=20/20) | 0.6831 [0.65642, 0.70875] (n=20/20) | 0.6831 [0.65642, 0.70875] (n=20/20) | 0.6831 [0.65642, 0.70875] (n=20/20) | 0.6831 [0.65642, 0.70875] (n=20/20) |
| untrained/normalized_threshold_fraction | 0.0625 [0.03125, 0.09375] (n=20/20) | 0.0625 [0.03125, 0.09375] (n=20/20) | 0.0625 [0.03125, 0.09375] (n=20/20) | 0.0625 [0.03125, 0.09375] (n=20/20) | 0.0625 [0.03125, 0.09375] (n=20/20) |
| untrained/continuous_D | 0.17652 [0.15764, 0.19558] (n=20/20) | 0.17652 [0.15764, 0.19558] (n=20/20) | 0.17652 [0.15764, 0.19558] (n=20/20) | 0.17652 [0.15764, 0.19558] (n=20/20) | 0.17652 [0.15764, 0.19558] (n=20/20) |
| untrained/amplitude_opponent_count | 0.4 [0.15, 0.65] (n=20/20) | 0.4 [0.15, 0.65] (n=20/20) | 0.4 [0.15, 0.65] (n=20/20) | 0.4 [0.15, 0.65] (n=20/20) | 0.4 [0.15, 0.65] (n=20/20) |
| untrained/accuracy | 0.5 [0.5, 0.5] (n=20/20) | 0.5 [0.5, 0.5] (n=20/20) | 0.5 [0.5, 0.5] (n=20/20) | 0.5 [0.5, 0.5] (n=20/20) | 0.5 [0.5, 0.5] (n=20/20) |
| untrained/local_BY | 0.059769 [0.044212, 0.073019] (n=20/20) | 0.037376 [0.026846, 0.046228] (n=20/20) | 0.02716 [0.019271, 0.033757] (n=20/20) | 0.021325 [0.015002, 0.026567] (n=20/20) | 0.012963 [0.0090396, 0.016211] (n=20/20) |
| untrained/local_RG | 0.065131 [0.054427, 0.076608] (n=20/20) | 0.041335 [0.034457, 0.048785] (n=20/20) | 0.030216 [0.025169, 0.035667] (n=20/20) | 0.0238 [0.019818, 0.028131] (n=20/20) | 0.014531 [0.012095, 0.017195] (n=20/20) |
| untrained/global_BY | 0.12801 [0.086864, 0.17215] (n=20/20) | 0.070969 [0.05164, 0.08839] (n=20/20) | 0.05206 [0.039452, 0.062971] (n=20/20) | 0.042684 [0.033431, 0.05063] (n=20/20) | 0.030693 [0.025555, 0.035065] (n=20/20) |
| untrained/global_RG | 0.15243 [0.098349, 0.21863] (n=20/20) | 0.081479 [0.062155, 0.10644] (n=20/20) | 0.058147 [0.04777, 0.071097] (n=20/20) | 0.047022 [0.039949, 0.05554] (n=20/20) | 0.033015 [0.029438, 0.037212] (n=20/20) |
| classify/chromatic_amplitude | 0.54426 [0.50047, 0.5896] (n=20/20) | 0.62859 [0.57504, 0.68427] (n=20/20) | 0.64682 [0.58404, 0.70675] (n=20/20) | 0.65512 [0.59121, 0.71681] (n=20/20) | 0.6499 [0.58685, 0.71392] (n=20/20) |
| classify/normalized_chromatic_energy | 0.63521 [0.57858, 0.68828] (n=20/20) | 0.64695 [0.59856, 0.6943] (n=20/20) | 0.65611 [0.60175, 0.70685] (n=20/20) | 0.66415 [0.60938, 0.71343] (n=20/20) | 0.6807 [0.62394, 0.73084] (n=20/20) |
| classify/normalized_threshold_fraction | 0.0625 [0.01875, 0.11875] (n=20/20) | 0.025 [0.00625, 0.05] (n=20/20) | 0.0125 [0, 0.03125] (n=20/20) | 0.0125 [0, 0.03125] (n=20/20) | 0.0125 [0, 0.03125] (n=20/20) |
| classify/continuous_D | 0.11289 [0.082762, 0.14594] (n=20/20) | 0.056311 [0.039521, 0.073837] (n=20/20) | 0.043235 [0.028701, 0.058198] (n=20/20) | 0.041122 [0.026832, 0.056243] (n=20/20) | 0.04314 [0.028438, 0.058626] (n=20/20) |
| classify/amplitude_opponent_count | 3.05 [2.2, 3.9] (n=20/20) | 1.05 [0.55, 1.65] (n=20/20) | 0.3 [0.1, 0.55] (n=20/20) | 0.15 [0, 0.3] (n=20/20) | 0.1 [0, 0.25] (n=20/20) |
| classify/accuracy | 0.681 [0.6295, 0.735] (n=20/20) | 0.70145 [0.6484, 0.75575] (n=20/20) | 0.6941 [0.6395, 0.7504] (n=20/20) | 0.69225 [0.6356, 0.7496] (n=20/20) | 0.68465 [0.6253, 0.74365] (n=20/20) |
| classify/local_BY | 0.02066 [0.0094369, 0.030776] (n=19/20) | 0.026416 [0.020687, 0.031494] (n=19/20) | 0.022245 [0.019045, 0.024889] (n=19/20) | 0.017401 [0.01516, 0.019176] (n=19/20) | 0.012028 [0.011417, 0.01259] (n=19/20) |
| classify/local_RG | 0.038716 [0.0098537, 0.059946] (n=19/20) | 0.036666 [0.03115, 0.042021] (n=19/20) | 0.027453 [0.024986, 0.030019] (n=19/20) | 0.019529 [0.016304, 0.022213] (n=19/20) | 0.012819 [0.011889, 0.013799] (n=19/20) |
| classify/global_BY | 0.046404 [0.031289, 0.061504] (n=19/20) | 0.053151 [0.045139, 0.060769] (n=19/20) | 0.045338 [0.041063, 0.048882] (n=19/20) | 0.038356 [0.035714, 0.04049] (n=19/20) | 0.029903 [0.029268, 0.030504] (n=19/20) |
| classify/global_RG | 0.11199 [0.064196, 0.17502] (n=19/20) | 0.064563 [0.051842, 0.076952] (n=19/20) | 0.053369 [0.048988, 0.058109] (n=19/20) | 0.04218 [0.038635, 0.045654] (n=19/20) | 0.030828 [0.029555, 0.032162] (n=19/20) |
| regress/chromatic_amplitude | 0.48618 [0.43568, 0.54169] (n=20/20) | 0.49895 [0.44941, 0.55212] (n=20/20) | 0.5055 [0.46339, 0.54893] (n=20/20) | 0.50166 [0.45915, 0.54648] (n=20/20) | 0.48848 [0.4482, 0.52989] (n=20/20) |
| regress/normalized_chromatic_energy | 0.73404 [0.69321, 0.77594] (n=20/20) | 0.7421 [0.70674, 0.77611] (n=20/20) | 0.74814 [0.71065, 0.78359] (n=20/20) | 0.74003 [0.69679, 0.78078] (n=20/20) | 0.74756 [0.70767, 0.78589] (n=20/20) |
| regress/normalized_threshold_fraction | 0.01875 [0, 0.05] (n=20/20) | 0.025 [0, 0.05625] (n=20/20) | 0.01875 [0, 0.05] (n=20/20) | 0.01875 [0, 0.05] (n=20/20) | 0.01875 [0, 0.05] (n=20/20) |
| regress/continuous_D | 0.045839 [0.028838, 0.064029] (n=20/20) | 0.045772 [0.028603, 0.063603] (n=20/20) | 0.041258 [0.026482, 0.057291] (n=20/20) | 0.044577 [0.029427, 0.060796] (n=20/20) | 0.045241 [0.028144, 0.063155] (n=20/20) |
| regress/amplitude_opponent_count | 0.25 [0.1, 0.45] (n=20/20) | 0.15 [0, 0.3] (n=20/20) | 0.1 [0, 0.25] (n=20/20) | 0.05 [0, 0.15] (n=20/20) | 0.05 [0, 0.15] (n=20/20) |
| regress/r2 | -0.027014 [-0.30706, 0.21063] (n=20/20) | -0.09989 [-0.29187, 0.092198] (n=20/20) | -2.2797 [-6.7677, 0.077747] (n=20/20) | -0.14426 [-0.41924, 0.1086] (n=20/20) | -0.50614 [-1.2738, 0.0055591] (n=20/20) |
| regress/local_BY | 0.048785 [0.040475, 0.05575] (n=20/20) | 0.035191 [0.032309, 0.038011] (n=20/20) | 0.027661 [0.02577, 0.029498] (n=20/20) | 0.021119 [0.018773, 0.023245] (n=20/20) | 0.014095 [0.013421, 0.014839] (n=20/20) |
| regress/local_RG | 0.058233 [0.052598, 0.064028] (n=19/20) | 0.038189 [0.036758, 0.039666] (n=20/20) | 0.028727 [0.027499, 0.030004] (n=20/20) | 0.022779 [0.021867, 0.023777] (n=20/20) | 0.013884 [0.013384, 0.014405] (n=20/20) |
| regress/global_BY | 0.10383 [0.0929, 0.11293] (n=20/20) | 0.06698 [0.063603, 0.07026] (n=20/20) | 0.052553 [0.050677, 0.054344] (n=20/20) | 0.042641 [0.039978, 0.044946] (n=20/20) | 0.031971 [0.031234, 0.032766] (n=20/20) |
| regress/global_RG | 0.12457 [0.11182, 0.13713] (n=19/20) | 0.073631 [0.071358, 0.075948] (n=20/20) | 0.054567 [0.053035, 0.056123] (n=20/20) | 0.044943 [0.043838, 0.046095] (n=20/20) | 0.031945 [0.031381, 0.032511] (n=20/20) |
| shuffled/chromatic_amplitude | 0.28805 [0.26731, 0.3088] (n=20/20) | 0.27882 [0.25692, 0.30033] (n=20/20) | 0.27679 [0.25578, 0.29821] (n=20/20) | 0.27371 [0.25278, 0.29394] (n=20/20) | 0.27491 [0.25311, 0.29731] (n=20/20) |
| shuffled/normalized_chromatic_energy | 0.56863 [0.53533, 0.60417] (n=20/20) | 0.5683 [0.53412, 0.60111] (n=20/20) | 0.57603 [0.53101, 0.61886] (n=20/20) | 0.58841 [0.54157, 0.63222] (n=20/20) | 0.59707 [0.55074, 0.6415] (n=20/20) |
| shuffled/normalized_threshold_fraction | 0.03125 [0.0125, 0.05625] (n=20/20) | 0.025 [0.00625, 0.05] (n=20/20) | 0.01875 [0, 0.0375] (n=20/20) | 0.01875 [0, 0.0375] (n=20/20) | 0.025 [0.00625, 0.05] (n=20/20) |
| shuffled/continuous_D | 0.079531 [0.062576, 0.096723] (n=20/20) | 0.075921 [0.059435, 0.092702] (n=20/20) | 0.073503 [0.055771, 0.091151] (n=20/20) | 0.071547 [0.053658, 0.089607] (n=20/20) | 0.073429 [0.058611, 0.087981] (n=20/20) |
| shuffled/amplitude_opponent_count | 0.7 [0.35, 1.05] (n=20/20) | 0.7 [0.45, 1] (n=20/20) | 0.7 [0.35, 1.1] (n=20/20) | 0.5 [0.25, 0.75] (n=20/20) | 0.6 [0.3, 0.95] (n=20/20) |
| shuffled/accuracy | 0.4716 [0.40745, 0.5359] (n=20/20) | 0.46485 [0.40095, 0.5295] (n=20/20) | 0.48975 [0.42655, 0.55015] (n=20/20) | 0.47535 [0.41385, 0.53325] (n=20/20) | 0.48875 [0.424, 0.55005] (n=20/20) |
| shuffled/local_BY | 0.055807 [0.049455, 0.061969] (n=18/20) | 0.034578 [0.030616, 0.03792] (n=16/20) | 0.024832 [0.022304, 0.027162] (n=17/20) | 0.020916 [0.01906, 0.022774] (n=17/20) | 0.012702 [0.010723, 0.014607] (n=17/20) |
| shuffled/local_RG | 0.059819 [0.0076904, 0.11336] (n=18/20) | 0.039727 [0.034684, 0.046141] (n=16/20) | 0.030641 [0.026658, 0.035239] (n=17/20) | 0.020579 [0.015147, 0.025416] (n=17/20) | 0.014438 [0.012557, 0.01673] (n=17/20) |
| shuffled/global_BY | 0.11772 [0.10036, 0.13422] (n=18/20) | 0.066425 [0.060819, 0.071581] (n=16/20) | 0.048612 [0.045379, 0.051794] (n=17/20) | 0.042782 [0.040177, 0.045592] (n=17/20) | 0.030892 [0.028439, 0.033507] (n=17/20) |
| shuffled/global_RG | 0.063231 [-0.017233, 0.13704] (n=18/20) | 0.079779 [0.066926, 0.097621] (n=16/20) | 0.059902 [0.051252, 0.0717] (n=17/20) | 0.044976 [0.036789, 0.053748] (n=17/20) | 0.033131 [0.030434, 0.036452] (n=17/20) |
| objective_gap/normalized_threshold_fraction | 0.04375 [-0.00625, 0.10625] (n=20/20) | 0 [-0.025, 0.025] (n=20/20) | -0.00625 [-0.01875, 0] (n=20/20) | -0.00625 [-0.01875, 0] (n=20/20) | -0.00625 [-0.01875, 0] (n=20/20) |

The JSON also retains all common-valid summaries, per-seed values, descriptive endpoint-chord residuals at 15 and 21, and exploratory adjacent comparisons. These additional comparisons cannot substitute for the prespecified confirmation family. There is no across-measurement correction for those exploratory tables.

## Pilot versus confirmation

The native pilot and fresh-seed summaries are paired by measurement and size in summary.json under pilot_comparison. They are descriptive cohort comparisons without pooled estimates or follow-up selection based on favorable p-values. The complete ten-seed pilot remains available as the source artifact.

## Original primary comparison retained

The original 30-seed 27-minus-9 change in classifier-minus-regressor normalized above-null fraction retains its original interval and multiplicity adjustment. It is neither replaced nor pooled with this extension.

```json
{
  "comparison": "(classifier minus regressor fraction at 27 fixed) minus (classifier minus regressor fraction at 9 baseline)",
  "condition": "PRIMARY_scale_by_objective",
  "differences": [
    -0.5,
    0.0,
    0.0,
    0.0,
    -0.125,
    0.125,
    0.0,
    0.0,
    -0.125,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    -0.125,
    0.0,
    -0.125,
    0.0,
    0.125,
    0.0,
    0.0,
    0.0,
    0.0
  ],
  "holm_p": 1.0,
  "paired_seeds": [
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    26,
    27,
    28,
    29
  ],
  "sign_test_two_sided_p": 0.453125,
  "summary": {
    "ci95": [
      -0.06666666666666667,
      0.008333333333333333
    ],
    "independent_unit": "network seed",
    "mean": -0.025,
    "n": 30
  }
}
```

Native-size curves combine training and evaluation geometry. Common-probe comparisons hold evaluation size fixed. Frozen-weight size sweeps test evaluation geometry within each network. This separation is needed before interpreting a declining native response as weaker learning. Checkpoint hashes, source checks, and native/sweep numerical compatibility are recorded in the exported provenance.
