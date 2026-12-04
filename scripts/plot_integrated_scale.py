#!/usr/bin/env python3
"""Render the integrated scale study from its frozen analysis, without refitting.

Usage: python scripts/plot_integrated_scale.py --summary summary.json.gz --output figures

All numerical panels retain separate scene partitions. Existing bootstrap
intervals are displayed unchanged. Subsets used for auxiliary comparisons are
descriptive: their individual values, means and medians are shown without new
confidence intervals or hypothesis tests. Every plotted group is exported with
its input JSON pointer, seed values, exclusions and plotting coordinates.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import zlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
from matplotlib.text import Text
import numpy as np

SIZES = [9, 15, 21, 27, 45]
PARTS = ["S0", "S1", "S2", "S3"]
COLORS = {"S0": "#0072B2", "S1": "#D55E00", "S2": "#009E73", "S3": "#AA4499"}
MARKERS = {"S0": "o", "S1": "s", "S2": "^", "S3": "D"}
SEEDS10 = list(range(60, 70))
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.titlesize": 11, "axes.labelsize": 10.5,
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 10, "figure.titlesize": 12,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .7, "lines.linewidth": 1.5,
    "savefig.facecolor": "white", "axes.unicode_minus": True,
}


def finite(value):
    return value is not None and math.isfinite(float(value))


def pointer(parts):
    return "/" + "/".join(str(p).replace("~", "~0").replace("/", "~1") for p in parts)


def describe(values):
    ok = {str(k): float(v) for k, v in values.items() if finite(v)}
    a = np.asarray(list(ok.values()), dtype=float)
    return dict(mean=float(a.mean()) if len(a) else None,
                median=float(np.median(a)) if len(a) else None,
                minimum=float(a.min()) if len(a) else None,
                maximum=float(a.max()) if len(a) else None,
                n=len(a), n_total=len(values),
                valid_seeds=[int(k) for k in ok],
                undefined_seeds=[int(k) for k in values if k not in ok],
                values_by_seed={str(k): float(v) if finite(v) else None for k, v in values.items()},
                ci95=None, median_ci95=None,
                interval_method="Descriptive display; no interval or hypothesis refit.")


class Sources:
    def __init__(self, summary, source, digest, output):
        self.s, self.source, self.digest, self.output = summary, source, digest, output
        self.points, self.diagrams, self.figures = [], [], {}
        self.checks = {"summary_groups_checked": 0, "per_network_values_checked": 0,
                       "paired_contrast_values_reconstructed": 0,
                       "curve_complete_case_memberships_checked": 0}
        self.raw = {(r["condition"], r["mode"], int(r["seed"])): r["metrics"]
                    for r in summary["per_network"]}
        self.probes = {}
        for i, r in enumerate(summary["probe_summaries"]):
            key = tuple(r[k] for k in ("condition", "mode", "family", "patch_size", "target_size",
                                      "dilation", "axis", "scope", "metric"))
            if key in self.probes:
                raise ValueError(f"Duplicate probe group: {key}")
            self.probes[key] = (i, r["summary"])
        self.functions = {}
        for i, r in enumerate(summary["functional_diagnostics"]["uniform_cone_sign_counts"]):
            self.functions[(r["condition"], r["mode"], r["layer"], r["metric"])] = (i, r["summary"])

    def validate(self, stat):
        expected = describe(stat["values_by_seed"])
        for k in ("n", "n_total"):
            if expected[k] != stat[k]:
                raise AssertionError((k, expected[k], stat[k]))
        for k in ("mean", "median", "minimum", "maximum"):
            if expected[k] is None:
                assert stat.get(k) is None
            elif not np.isclose(expected[k], stat[k], rtol=1e-10, atol=1e-12):
                raise AssertionError((k, expected[k], stat[k]))
        assert set(expected["valid_seeds"]) == set(stat["valid_seeds"])
        assert set(expected["undefined_seeds"]) == set(stat["undefined_seeds"])
        self.checks["summary_groups_checked"] += 1

    def check_raw(self, stat, condition, mode, metric):
        for seed, value in stat["values_by_seed"].items():
            if not finite(value):
                continue  # A complete-case curve may deliberately exclude an otherwise finite value.
            actual = self.raw[(condition, mode, int(seed))].get(metric)
            assert finite(actual) and np.isclose(value, actual, rtol=1e-11, atol=1e-12), (condition, mode, seed, metric)
            self.checks["per_network_values_checked"] += 1

    def measure(self, condition, mode, metric, seeds=None):
        key = f"{condition}/{mode}"
        path = ["measurements", key, "metrics", metric]
        stat = self.s["measurements"][key]["metrics"][metric]
        self.validate(stat)
        self.check_raw(stat, condition, mode, metric)
        if seeds is None:
            return stat, path, None
        selected = {str(seed): stat["values_by_seed"][str(seed)] for seed in seeds}
        return describe(selected), path, {"seed_subset": seeds, "statistic": "descriptive subset; no new interval"}

    def curve(self, partition, mode, metric):
        key = f"{partition}/{mode}/{metric}"
        curve = self.s["size_curves"][key]
        common = set(curve["common_valid_seeds"])
        groups = []
        for size in SIZES:
            stat = curve["per_size"][str(size)]
            self.validate(stat)
            assert set(stat["valid_seeds"]) == common and stat["n"] == curve["n_common"]
            self.check_raw(stat, f"{partition}_p{size}_d1", mode, metric)
            groups.append((stat, ["size_curves", key, "per_size", str(size)], None))
        # Check that this is precisely the intersection of finite seeds across sizes.
        sets = [set(self.s["measurements"][f"{partition}_p{z}_d1/{mode}"]["metrics"][metric]["valid_seeds"])
                for z in SIZES]
        assert common == set.intersection(*sets)
        self.checks["curve_complete_case_memberships_checked"] += 1
        return groups

    def contrast(self, family, ident):
        rows = self.s["inference"][family]["contrasts"]
        idx, row = next((i, r) for i, r in enumerate(rows) if r["id"] == ident)
        self.validate(row["summary"])
        for seed, val in row["summary"]["values_by_seed"].items():
            operands = [self.s["measurements"][f"{t['condition']}/{t['mode']}"]["metrics"][t["metric"]]
                        ["values_by_seed"][seed] for t in row["terms"]]
            if finite(val):
                assert all(finite(x) for x in operands)
                reconstructed = sum(t["coefficient"] * v for t, v in zip(row["terms"], operands))
                assert np.isclose(val, reconstructed, rtol=1e-10, atol=1e-12), ident
                self.checks["paired_contrast_values_reconstructed"] += 1
            else:
                assert not all(finite(x) for x in operands)
        return row["summary"], ["inference", family, "contrasts", idx, "summary"], {
            "contrast_id": ident, "terms": row["terms"], "sign_test": row["sign_test"]}

    def probe(self, condition, mode, family, patch, target, dilation, scope="local_target"):
        # The frozen probe grid emits the shared 81-pixel geometry once, under
        # fixed_canvas, rather than repeating it in outer_extent.
        if family == "outer_extent" and patch == 81:
            family = "fixed_canvas"
        key = (condition, mode, family, patch, target, dilation, "BY", scope, "normalized_shift")
        idx, stat = self.probes[key]
        self.validate(stat)
        return stat, ["probe_summaries", idx, "summary"], {"probe_key": list(key)}

    def functional(self, condition, mode, layer):
        key = (condition, mode, layer, "S_vs_LM_sign_opponent_units")
        idx, stat = self.functions[key]
        self.validate(stat)
        return stat, ["functional_diagnostics", "uniform_cone_sign_counts", idx, "summary"], {"functional_key": list(key)}

    def record(self, fig, panel, group, x, data, display=None):
        stat, path, transform = data
        self.validate(stat)
        self.points.append(dict(figure=fig, panel=panel, group=group, x=float(x),
                                source_pointer=pointer(path), transformation=transform,
                                statistics=stat, display=display or {"mean": True, "existing_ci95": bool(stat.get("ci95"))}))

    def save(self, fig, name, caption):
        fig.canvas.draw()
        sizes = [t.get_fontsize() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
        minsize = min(sizes)
        if minsize < 10:
            raise AssertionError(f"Figure {name} has text below 10 points: {minsize}")
        w, h = fig.get_size_inches()
        assert abs(w - 8) < 1e-10 and h <= 9
        # Do not crop: keep every PDF at the declared physical width for predictable placement.
        fig.savefig(self.output / f"{name}.pdf", metadata={"CreationDate":None,"ModDate":None,
                                                           "Creator":"plot_integrated_scale.py"})
        fig.savefig(self.output / f"{name}.png", dpi=180)
        fig.canvas.draw()  # Restore the canvas renderer after the 180-dpi export.
        # Inspect actual PDF text operators, including any formatter-generated
        # superscripts. This complements the nominal Matplotlib font check.
        pdf_bytes = (self.output / f"{name}.pdf").read_bytes()
        pdf_sizes = []
        for compressed in re.findall(rb"stream\r?\n(.*?)\r?\nendstream", pdf_bytes, flags=re.S):
            try:
                stream = zlib.decompress(compressed)
            except zlib.error:
                stream = compressed
            pdf_sizes.extend(float(v) for v in re.findall(rb"/F\d+\s+([0-9.]+)\s+Tf", stream))
        assert pdf_sizes and min(pdf_sizes) >= 10, (name, min(pdf_sizes) if pdf_sizes else None)
        for ax in fig.axes:
            lo, hi = sorted(ax.get_ylim())
            for line in ax.lines:
                vals = np.asarray(line.get_ydata(), dtype=float)
                vals = vals[np.isfinite(vals)]
                assert np.all((vals >= lo - 1e-9) & (vals <= hi + 1e-9)), (name, "finite plotted value clipped")
        bounds = []
        renderer = fig.canvas.get_renderer()
        for text in fig.findobj(Text):
            if text.get_visible() and text.get_text().strip():
                b = text.get_window_extent(renderer)
                if b.x0 < -1 or b.y0 < -1 or b.x1 > fig.bbox.width + 1 or b.y1 > fig.bbox.height + 1:
                    bounds.append(text.get_text())
        if bounds:
            raise AssertionError(f"Text outside figure {name}: {bounds}")
        self.figures[name] = dict(width_inches=float(w), height_inches=float(h),
                                  minimum_nominal_font_pt=minsize,
                                  minimum_pdf_text_operator_font_pt=min(pdf_sizes),
                                  minimum_font_at_6_5_inch_width_pt=minsize * 6.5 / 8,
                                  minimum_font_at_document_placement_pt=min(pdf_sizes)*min(6.5/w,6.93/h),
                                  all_visible_text_inside_canvas=True, caption=caption,
                                  all_finite_line_and_seed_values_inside_y_limits=True,
                                  pdf_sha256=hashlib.sha256((self.output / f"{name}.pdf").read_bytes()).hexdigest())
        plt.close(fig)

    def finish(self):
        root = Path(__file__).resolve().parents[1]
        mask_sources = {}
        for relative in ("revision/models.py", "scripts/scale_mechanism/probes.py"):
            path = root / relative
            if path.is_file():
                mask_sources[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        provenance = dict(schema_version=1, source_file_name=self.source.name, source_file_sha256=self.digest,
                          generator_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                          study_protocol_sha256=self.s.get("protocol_sha256"),
                          statistics_policy="Existing intervals and tests only. Descriptive seed subsets carry no new inference.",
                          nonfinite_policy="All input exclusions and their seeds are retained; no finite outlier is removed.",
                          partitions="S0–S3 remain separate; their overlapping source scenes do not form independent datasets.",
                          mask_definition_source_sha256=mask_sources,
                          figures=self.figures, diagrams=self.diagrams, plotted_groups=self.points, checks=self.checks)
        (self.output / "figure_source_data.json").write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n")
        font_report = {name: {k: v for k, v in info.items() if k != "caption"} for name, info in self.figures.items()}
        (self.output / "figure_validation.json").write_text(json.dumps(dict(source_sha256=self.digest, checks=self.checks,
                                                                         font_and_canvas_report=font_report), indent=2) + "\n")
        captions = "\n\n".join(f"{name}\n{info['caption']}" for name, info in self.figures.items())
        (self.output / "FIGURE_CAPTIONS.txt").write_text(captions + "\n")
        count_rows = ["figure\tpanel\tgroup\tx\tn_finite\tn_total\tundefined_seeds"]
        for row in self.points:
            st = row["statistics"]
            count_rows.append("\t".join(map(str,[row["figure"],row["panel"],row["group"],row["x"],
                                                st["n"],st["n_total"],",".join(map(str,st["undefined_seeds"]))])))
        (self.output / "figure_group_counts.tsv").write_text("\n".join(count_rows)+"\n")


def panel(ax, letter, title, ylabel=None):
    ax.set_title(f"{letter}  {title}", loc="left", pad=9, fontweight="bold")
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=.2, linewidth=.6)
    ax.set_axisbelow(True)


def sizes_axis(ax, label="Training pattern width (pixels)"):
    ax.set_xticks(SIZES)
    ax.set_xlim(6, 48)
    ax.set_xlabel(label)


def plot_groups(src, ax, name, letter, label, xs, groups, color, marker="o", linestyle="-", ci=True, offset=0):
    means = [g[0]["mean"] if g[0]["mean"] is not None else np.nan for g in groups]
    ax.plot(np.asarray(xs) + offset, means, marker=marker, ms=4.3, color=color, ls=linestyle, label=label)
    for x, data, y in zip(xs, groups, means):
        stat = data[0]
        if ci and stat.get("ci95") is not None:
            lo, hi = stat["ci95"]
            ax.vlines(x + offset, lo, hi, color=color, linewidth=1, alpha=.7)
        src.record(name, letter, label, x, data, {"mean": True, "existing_ci95": bool(ci and stat.get("ci95")), "x_offset": offset})


def raw_groups(src, ax, name, letter, label, xs, groups, color, marker="o", offset=0, median=True, line=True):
    means, medians = [], []
    for x, data in zip(xs, groups):
        stat = data[0]
        means.append(stat["mean"])
        medians.append(stat["median"])
        x_by_seed = {}
        finite_seeds = [k for k, v in stat["values_by_seed"].items() if finite(v)]
        jitter = np.linspace(-.6, .6, len(finite_seeds)) if len(finite_seeds) > 1 else [0]
        for seed, j in zip(finite_seeds, jitter):
            xp = float(x + offset + j)
            x_by_seed[seed] = xp
            ax.plot(xp, stat["values_by_seed"][seed], marker=marker, ms=2.6, color=color, alpha=.4, ls="none")
        src.record(name, letter, label, x, data, dict(mean=True, median=median, existing_ci95=False,
                                                   individual_x_by_seed=x_by_seed, x_offset=offset))
    ax.plot(np.asarray(xs) + offset, means, color=color, marker=marker, ms=5,
            ls="-" if line else "none", label=label)
    if median:
        ax.plot(np.asarray(xs) + offset, medians, color=color, marker="_", ms=9, ls=":", linewidth=1.3)


def partition_legend(fig, y=.975):
    handles = [Line2D([], [], color=COLORS[p], marker=MARKERS[p], label=p, ms=5) for p in PARTS]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(.54, y), frameon=False)


def framework(src):
    name = "study_framework"
    fig = plt.figure(figsize=(8, 8.5))
    grid = fig.add_gridspec(4, 1, height_ratios=[1.45, 1.7, 2.0, 1.6], left=.065, right=.98, bottom=.045, top=.935, hspace=.4)
    top = grid[0].subgridspec(1, 5, wspace=.25)
    cmap = ListedColormap(["#CBD6DF", "#F5B556", "#FFFFFF"])
    for i, p in enumerate(SIZES):
        ax = fig.add_subplot(top[0, i]); t = p // 3; a = (p - t) // 2
        img = np.zeros((p, p)); img[a:a+t, a:a+t] = 1
        ax.imshow(img, cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
        ax.add_patch(Rectangle((a-.5, a-.5), t, t, fill=False, ec="#7A4C0E", lw=.9))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.set_title(f"{p} × {p}", fontweight="bold")
        ax.set_xlabel(f"Target {t} × {t}")
        src.diagrams.append(dict(figure=name, panel="A", patch_size=p, target_size=t,
                                 target_slice_zero_based=[a, a+t], target_pixels=t*t,
                                 surround_pixels=p*p-t*t, rendering="Same display size; actual pixel widths labelled."))
    fig.text(.065, .992, "A  Five training geometries; target side = one-third of pattern side", fontsize=11, fontweight="bold", va="top")
    ax = fig.add_subplot(grid[1]); ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(0, 1.06, "B  Separate learning geometry from measurement geometry", fontweight="bold", fontsize=11)
    boxes = [(0, .12, .31, .75, "Measured scene spectra\n+ modeled illumination\n\nFour scene partitions\nS0, S1, S2, S3"),
             (.36, .12, .27, .75, "Train separately\nat each width\n\nClassification\nor estimation"),
             (.69, .12, .31, .75, "Hold trained weights fixed\n\nCommon probe: 9 × 9\nNative probe: train size\nFixed-canvas diagnostics")]
    for x, y, w, h, text in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.008", fc="#F3F6F8", ec="#607785", lw=.8))
        ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=10.5, linespacing=1.25)
    for x1, x2 in [(.315, .355), (.635, .685)]:
        ax.add_patch(FancyArrowPatch((x1, .5), (x2, .5), arrowstyle="-|>", mutation_scale=13, color="#3B5260"))
    ax.text(.5, -.02, "Reference cue: unknown versus neutral surround; matched seeds and task controls", ha="center", fontsize=10)
    mid = grid[2].subgridspec(1, 3, width_ratios=[1, 1, 1.9], wspace=.15)
    for i, d in enumerate([1, 5]):
        ax = fig.add_subplot(mid[0, i]); p, t, a = 45, 15, 15
        img = np.zeros((p, p)); img[a:a+t, a:a+t] = 1
        img[a+d:a+t-d, a+d:a+t-d] = 2
        ax.imshow(img, cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
        ax.add_patch(Rectangle((a-.5, a-.5), t, t, fill=False, ec="#7A4C0E", lw=.7))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
        f = 1 - max(t-2*d, 0)**2/t**2
        # Independent enumeration of sparse taps verifies the illustrated mask.
        access = np.array([[any(not (a <= y+dy < a+t and a <= x+dx < a+t)
                                    for dy in (-d,0,d) for dx in (-d,0,d))
                            for x in range(a,a+t)] for y in range(a,a+t)])
        assert int(access.sum()) == t*t-(t-2*d)**2
        assert np.array_equal(access, img[a:a+t,a:a+t] == 1)
        ax.set_title(f"d = {d}", fontweight="bold")
        ax.set_xlabel(f"Boundary {100*f:.1f}%")
        src.diagrams.append(dict(figure=name, panel="C", patch_size=p, target_size=t, dilation=d,
                                 target_slice_zero_based=[a,a+t], interior_slice_zero_based=[a+d,a+t-d],
                                 target_pixels=t*t, interior_pixels=(t-2*d)**2,
                                 boundary_pixels=t*t-(t-2*d)**2, fraction=f))
    ax = fig.add_subplot(mid[0, 2]); ax.set_axis_off()
    ax.text(0, .94, "C  Support and exact target masks", fontweight="bold", fontsize=11)
    ax.text(0, .77, "Orange: boundary; white: interior.\nBlue-gray: surround.\n\nf(t, d) = 1 − max(t − 2d, 0)² / t²\n\n27 pixels: d = 1 or 3\n45 pixels: d = 1 or 5\nSame nine sparse filter taps.", fontsize=10.5, va="top", linespacing=1.25)
    ax = fig.add_subplot(grid[3]); ax.set_axis_off()
    ax.text(0, 1, "D  Distinguish weights, local features, pooled readout and task output", fontweight="bold", fontsize=11)
    ax.text(0, .81, "3 cone channels → 8 spatial filters → 4 feature maps → pooled representation → output", fontsize=10.5)
    ax.text(0, .62, "Weight measurements\nAmplitude-dependent count\nContinuous normalized score\nNormalized above-null fraction", fontsize=10.5, va="top", linespacing=1.35)
    ax.text(.37, .62, "Local feature response\nTarget / boundary / interior\n\nUniform cone perturbations\nprobe response signs", fontsize=10.5, va="top", linespacing=1.35)
    ax.text(.73, .62, "Pooled readouts\n[center, whole pattern]\ncenter only\ncenter − b × surround", fontsize=10.5, va="top", linespacing=1.35)
    src.save(fig, name, "Design of the integrated investigation. (A) The five training patterns have widths 9, 15, 21, 27 and 45 pixels and centered targets of widths 3, 5, 7, 9 and 15. Each icon is displayed at the same size; its pixel dimensions are explicit. (B) Classification and illuminant estimation are trained separately within each of four overlapping scene partitions. A common 9 × 9 probe separates training geometry from probe geometry; native probes and fixed-weight geometric interventions address distinct questions. (C) Exact 45 × 45 masks with a 15 × 15 target illustrate dilation d = 1 versus d = 5. Orange denotes target locations whose 3 × 3 sparse kernel reaches the surround, white the inaccessible interior, and blue-gray the surround. The boundary fractions are 56/225 and 200/225. Dilation changes tap spacing, not tap count. (D) Weight scores, local feature changes, pooled representations and outputs are measured separately. Base readout concatenates the target mean and whole-pattern mean; learned subtraction uses the mean outside the target. Geometric masks reproduce the centered slices and boundary formula in revision/models.py and scripts/scale_mechanism/probes.py. The diagram organizes the full investigation by question; it does not imply that follow-up experiments preceded the initial observations.")


def scale_dissociation(src):
    name = "scale_dissociation"
    fig, axes = plt.subplots(3, 2, figsize=(8, 8.5))
    specs = [("amplitude_opponent_count", "Amplitude-based count", "Count among 8 filters"),
             ("common9_local_BY", "Same 9 × 9 probe", "Calibrated local BY shift"),
             ("reference_gray_native_local_BY", "Probe matches training size", "Calibrated local BY shift"),
             ("chromatic_amplitude", "Chromatic amplitude", "Mean filter magnitude"),
             ("continuous_D", "Continuous normalized score", "Mean D"),
             ("normalized_threshold_fraction", "Normalized above-null fraction", "Fraction among 8 filters")]
    for i, (metric, title, ylabel) in enumerate(specs):
        ax, letter = axes.flat[i], chr(65+i)
        panel(ax, letter, title, ylabel)
        for p in PARTS:
            groups = src.curve(p, "classify", metric)
            plot_groups(src, ax, name, letter, p, SIZES, groups, COLORS[p], MARKERS[p], offset=(PARTS.index(p)-1.5)*.25)
        sizes_axis(ax)
        if metric == "amplitude_opponent_count":
            ax.set_ylim(bottom=-.03)
        if metric == "normalized_threshold_fraction":
            ax.set_ylim(bottom=-.002)
        if metric.endswith("local_BY"):
            ax.axhline(0, color="#666666", lw=.6)
            ax.text(.02, .03, "Common valid n: 18 / 19 / 17 / 17", transform=ax.transAxes, fontsize=10)
        else:
            ax.text(.96, .91, "n = 20 each", transform=ax.transAxes, ha="right", fontsize=10)
    partition_legend(fig)
    fig.subplots_adjust(left=.1, right=.98, bottom=.07, top=.92, hspace=.58, wspace=.35)
    src.save(fig, name, "Training-scale dissociation in classification networks. All five widths are shown separately for S0–S3. Points and vertical intervals are the frozen analysis means and 95% seed-bootstrap intervals; horizontal offsets only separate partitions visually. Every curve uses the same valid seeds at all five widths. Counts, chromatic amplitude, continuous normalized score D and normalized above-null fraction have n = 20 per partition. The common-probe and native-probe BY curves have common complete-case n = 18, 19, 17 and 17 for S0–S3, respectively; these curve denominators differ from some two-endpoint contrast denominators. Both probe families use the same S0 reference gray. Positive calibrated local BY shift denotes assimilation along the probe axis. Increasing training width reduces the amplitude-based count while increasing response to the identical common probe; native-probe responses also include the effect of changing target size. Normalized metrics are displayed alongside amplitude-sensitive measures and should not be treated as interchangeable counts of physiological cell types. Finite values and exclusions are retained in figure_source_data.json.")


def support_interventions(src):
    name = "support_interventions"
    fig, axes = plt.subplots(3, 2, figsize=(8, 8.5))
    for row, size in enumerate([27,45]):
        for col, metric in enumerate(["amplitude_opponent_count", "common9_local_BY"]):
            ax = axes[row,col]; letter=chr(65+2*row+col)
            panel(ax,letter,f"{size}-pixel support: {'count' if col==0 else 'BY'}", "Paired count difference" if col==0 else "Paired local BY difference")
            for j,p in enumerate(PARTS):
                ident = f"{p}/support27/{metric}" if size==27 else f"{p}/P{4 if col==0 else 3}"
                group = src.contrast("support27" if size==27 else "primary", ident)
                plot_groups(src,ax,name,letter,p,[j],[group],COLORS[p],MARKERS[p])
                ax.annotate(f"n={group[0]['n']}",(j,group[0]['ci95'][1]),xytext=(0,6),textcoords="offset points",ha="center",fontsize=10)
            ax.set_xticks(range(4),PARTS); ax.set_xlim(-.45,3.45)
            ax.axhline(0,color="#555555",lw=.8)
            ax.margins(y=.22)
            ax.set_xlabel(f"d = {size//9} minus d = 1")
    for col, metric in enumerate(["amplitude_opponent_count", "common9_local_BY"]):
        ax=axes[2,col]; letter=chr(69+col)
        panel(ax,letter,"Factorial support interactions", "Paired count interaction" if col==0 else "Paired local BY interaction")
        types=[("support_x_padding","Padding","o",-.23), ("support_x_noise","Noise","s",0),
               ("support_x_padding_noise","Padding × noise","^",.23)]
        for j,(p,size) in enumerate([(p,z) for p in ["S0","S2"] for z in [27,45]]):
            for interaction,label,marker,offset in types:
                family="factorial_three_way" if interaction.endswith("padding_noise") else "factorial_two_way"
                data=src.contrast(family,f"{p}/p{size}/{interaction}/{metric}")
                plot_groups(src,ax,name,letter,f"{p}, {size}, {label}",[j],[data],COLORS[p],marker,offset=offset)
        ax.set_xticks(range(4),["S0\n27", "S0\n45", "S2\n27", "S2\n45"])
        ax.set_xlim(-.55,3.55); ax.axhline(0,color="#555555",lw=.8)
        ax.set_xlabel("Scene partition and training width")
    handles=[Line2D([],[],color="#444444",marker=m,ls="none",label=l) for _,l,m,_ in types]
    fig.legend(handles=handles,loc="lower center",ncol=3,frameon=False,bbox_to_anchor=(.53,.003),columnspacing=1.4)
    fig.subplots_adjust(left=.1,right=.98,bottom=.11,top=.96,hspace=.65,wspace=.37)
    src.save(fig,name,"Paired support interventions and their dependence on padding and noise. (A–D) Each point is a within-seed difference between support-matched and unit-dilation training: d = 3 minus 1 at width 27, and d = 5 minus 1 at width 45. Points show the mean and frozen 95% seed-bootstrap interval; each finite paired n is printed. All four partitions remain separate. Increasing relative training support restores amplitude-based counts while reducing common-probe BY shifts. (E,F) Prespecified support × padding, support × noise and three-way interactions are shown for S0 and S2 at both widths, using the frozen factorial contrasts, their existing intervals and their joint valid seeds (at most 10). Padding compares replicate with zero padding; noise compares coarse with iid spatial noise. These are interaction estimates, not rescanned simple-effect significance tests. The exact signed linear combination, seed values, finite n and original Holm-adjusted sign test for every plotted interaction are in figure_source_data.json. No new hypothesis tests were fitted.")


def fixed_geometry(src):
    name="fixed_geometry_and_function"
    fig, axes=plt.subplots(4,2,figsize=(8,8.5))
    dcolors={1:"#0072B2",3:"#D55E00",5:"#009E73"}
    targets=[3,5,7,9,15,21]
    for row,train in enumerate([9,27,45]):
        for col,p in enumerate(["S0","S2"]):
            ax=axes[row,col]; letter=chr(65+row*2+col)
            panel(ax,letter,f"{p}: weights trained at {train} pixels","Local BY shift")
            for d in [1,3,5]:
                groups=[src.probe(f"{p}_p{train}_d1","classify","fixed_canvas",81,t,d) for t in targets]
                plot_groups(src,ax,name,letter,f"Probe d = {d}",targets,groups,dcolors[d],ci=False)
            ax.set_xticks(targets);ax.set_xlabel("Test target width (81-pixel canvas)")
            ax.set_xlim(1.5,22.5);ax.axhline(0,color="#777777",lw=.6)
    traincolors={9:"#0072B2",27:"#D55E00",45:"#009E73"}
    for col,p in enumerate(["S0","S2"]):
        ax=axes[3,col];letter=chr(71+col)
        panel(ax,letter,f"{p}: vary outer canvas only","Calibrated BY shift")
        for train in [9,27,45]:
            for scope,style in [("local_target","-"),("global_representation","--")]:
                groups=[src.probe(f"{p}_p{train}_d1","classify","outer_extent",z,9,1,scope) for z in [27,45,81]]
                plot_groups(src,ax,name,letter,f"Train {train}; {scope}",[27,45,81],groups,traincolors[train],linestyle=style,ci=False)
        ax.set_xticks([27,45,81]);ax.set_xlabel("Test canvas width (target width 9)")
        ax.set_xlim(23,85);ax.axhline(0,color="#777777",lw=.6)
    handles=[Line2D([],[],color=dcolors[d],marker="o",label=f"Probe d = {d}") for d in [1,3,5]]
    fig.legend(handles=handles,loc="upper center",ncol=3,frameon=False,bbox_to_anchor=(.53,.998))
    handles=[Line2D([],[],color=traincolors[t],label=f"Train {t}") for t in [9,27,45]]
    handles += [Line2D([],[],color="#444444",ls="-",label="Local"),Line2D([],[],color="#444444",ls="--",label="Global")]
    fig.legend(handles=handles,loc="lower center",ncol=5,frameon=False,bbox_to_anchor=(.54,.002),columnspacing=1,handlelength=1.4)
    fig.subplots_adjust(left=.1,right=.98,top=.925,bottom=.105,hspace=.8,wspace=.33)
    src.save(fig,name,"Fixed-weight diagnostic geometry. (A–F) Classifiers trained at widths 9, 27 and 45 in S0 and S2 are evaluated on an 81 × 81 canvas, with test targets of widths 3, 5, 7, 9, 15 and 21 and probe dilations 1, 3 and 5. Each line is a descriptive mean over the valid seeds from 60–69 for that fixed model group; no confidence intervals or new tests are fitted to this diagnostic grid. Changing probe support does not retrain weights. Increasing target width dilutes a boundary-confined local average, while greater tap spacing increases accessible boundary area. (G,H) Test target width is fixed at 9 and dilation at 1 while outer canvas width changes from 27 to 45 to 81. Colors now identify training widths; solid lines are local target responses and dashed lines are pooled representation responses. All three training sizes are retained. Enlarging physically distant surround changes the pooled statistic but leaves the local response unchanged. These panels display the 60 classifier members of the 120-model classifier/initialization diagnostic cohort; matching initialization curves and functional cone-response diagnostics are supplied separately. All finite group n and undefined calibration seeds accompany the source data.")


def functional_supplement(src):
    name="functional_cone_responses"
    fig,axes=plt.subplots(3,2,figsize=(8,8))
    layers=[("conv1_pre_relu","First layer before ReLU",8),("conv1_post_relu","First layer after ReLU",8),("bottleneck","Bottleneck features",4)]
    for row,(layer,title,units) in enumerate(layers):
        for col,p in enumerate(["S0","S2"]):
            ax=axes[row,col];letter=chr(65+row*2+col)
            panel(ax,letter,f"{p}: {title}",f"S vs (L+M) units (of {units})")
            for mode,color,style in [("classify",COLORS[p],"-"),("untrained","#666666","--")]:
                groups=[src.functional(f"{p}_p{z}_d1",mode,layer) for z in [9,27,45]]
                plot_groups(src,ax,name,letter,mode,[9,27,45],groups,color,linestyle=style)
            ax.set_xticks([9,27,45]);ax.set_xlabel("Training geometry width (pixels)")
            ax.set_ylim(-.2,units+.3);ax.set_xlim(6,48)
    fig.legend(handles=[Line2D([],[],color="#333333",ls="-",marker="o",label="Classifier"),Line2D([],[],color="#666666",ls="--",marker="o",label="Initialization")],
               loc="upper center",ncol=2,frameon=False,bbox_to_anchor=(.53,.998))
    fig.subplots_adjust(left=.105,right=.98,top=.925,bottom=.08,hspace=.65,wspace=.36)
    src.save(fig,name,"Functional cone-sign diagnostic for all 120 selected networks. The cohort comprises classifier and matched initialization networks at training widths 9, 27 and 45 in S0 and S2, with 10 seeds per condition and mode. Uniform cone perturbations on the fixed diagnostic canvas measure whether the S response has the opposite sign to the summed L and M responses: S_response × (L_response + M_response) < 0. This does not require S to oppose L and M separately. Panels show counts before the first ReLU, after it, and in the four bottleneck feature maps after their ReLU; respective denominators are eight, eight and four. Points and intervals are the existing mean and 95% seed-bootstrap interval. These functional sign counts differ from spatial amplitude-based weight counts and do not by themselves establish physiological cell identity or double opponency. The source definition, layer, mode and all seed values are recorded.")


def fixed_initialization_supplement(src):
    name="fixed_geometry_initialization"
    fig,axes=plt.subplots(3,2,figsize=(8,8))
    targets=[3,5,7,9,15,21];dcolors={1:"#0072B2",3:"#D55E00",5:"#009E73"}
    for row,train in enumerate([9,27,45]):
        for col,p in enumerate(["S0","S2"]):
            ax=axes[row,col];letter=chr(65+row*2+col)
            panel(ax,letter,f"{p}: initialization for width {train}","Local BY shift")
            for d in [1,3,5]:
                groups=[src.probe(f"{p}_p{train}_d1","untrained","fixed_canvas",81,t,d) for t in targets]
                plot_groups(src,ax,name,letter,f"Probe d = {d}",targets,groups,dcolors[d],ci=False)
            ax.set_xticks(targets);ax.set_xlabel("Test target width (81-pixel canvas)");ax.set_xlim(1.5,22.5)
    fig.legend(handles=[Line2D([],[],color=dcolors[d],marker="o",label=f"Probe d = {d}") for d in [1,3,5]],
               loc="upper center",ncol=3,frameon=False,bbox_to_anchor=(.53,.998))
    fig.subplots_adjust(left=.1,right=.98,top=.925,bottom=.08,hspace=.65,wspace=.34)
    src.save(fig,name,"Matched-initialization counterpart to fixed_geometry_and_function A–F. All 60 untrained members of the fixed-weight diagnostic cohort are displayed. The weights are initialized with the same seed and architecture, so geometries sharing the initialization have matching responses on identical diagnostic probes. The 81-pixel canvas, target widths and dilations match the classifier panels. Lines are descriptive means over valid seeds 60–69, without newly fitted intervals or tests. These controls demonstrate that support-dependent local averaging is an architectural property and must be separated from learning-dependent changes.")


def context_readout(src):
    name="context_and_readout"
    fig,axes=plt.subplots(3,2,figsize=(8,8.5))
    readouts=[("","Base", "#666666","o",-.65),("_readout_center_only","Center only","#0072B2","s",0),
              ("_readout_learned_b","Learned subtraction","#D55E00","^",.65)]
    ns=[]
    for row,metric in enumerate(["common9_local_BY","common9_global_BY"]):
        for col,p in enumerate(["S0","S2"]):
            ax=axes[row,col];letter=chr(65+row*2+col)
            panel(ax,letter,f"{p}: {'local features' if row==0 else 'pooled representation'}","Calibrated BY shift")
            for suffix,label,color,marker,offset in readouts:
                groups=[src.measure(f"{p}_p{z}_d1{suffix}","classify",metric,SEEDS10) for z in SIZES]
                ns.extend(g[0]["n"] for g in groups)
                raw_groups(src,ax,name,letter,label,SIZES,groups,color,marker,offset=offset)
            ax.axhline(0,color="#333333",lw=.8);sizes_axis(ax)
            if row==0:
                ax.set_yscale("symlog",linthresh=.1,linscale=1)
                ax.set_yticks([-1,0,.1,1,5]);ax.set_yticklabels(["−1","0","0.1","1","5"])
                ax.set_ylim(-1.6,7)
                ax.text(.98,.94,"Symmetric log scale",transform=ax.transAxes,fontsize=10,ha="right")
            else:
                ax.set_ylim(-.45,.26)
    for col,p in enumerate(["S0","S2"]):
        ax=axes[2,col];letter=chr(69+col)
        panel(ax,letter,f"{p}: learned surround weight","Learned b")
        groups=[src.measure(f"{p}_p{z}_d1_readout_learned_b","classify","learned_b",SEEDS10) for z in SIZES]
        raw_groups(src,ax,name,letter,"Learned subtraction",SIZES,groups,"#D55E00","^")
        ax.axhline(0,color="#333333",lw=.8);sizes_axis(ax)
    handles=[Line2D([],[],color=c,marker=m,label=l) for _,l,c,m,_ in readouts]
    fig.legend(handles=handles,loc="upper center",ncol=3,frameon=False,bbox_to_anchor=(.53,.998),columnspacing=1.2)
    handles=[Line2D([],[],color="#444444",ls="-",marker="o",label="Mean"),Line2D([],[],color="#444444",ls=":",marker="_",label="Median"),Line2D([],[],color="#777777",ls="none",marker=".",label="Individual seed")]
    fig.legend(handles=handles,loc="lower center",ncol=3,frameon=False,bbox_to_anchor=(.53,.006))
    fig.subplots_adjust(left=.105,right=.98,top=.925,bottom=.11,hspace=.58,wspace=.34)
    src.save(fig,name,f"Readout dependence on the common 9 × 9 BY probe. S0 and S2 classifiers use the base concatenated representation, center-only representation or learned center-minus-surround representation, at every training width. All panels restrict the baseline and auxiliary groups to seeds 60–69; raw finite values, arithmetic means (solid) and medians (dotted) are shown. Groups are not additionally filtered to common complete cases, so finite n ranges from {min(ns)} to {max(ns)} and every omitted undefined calibration is explicitly enumerated in the source data. No new intervals or tests are fitted. (A,B) Local feature responses use a labeled symmetric-log y-axis with linear threshold 0.1. The S0, 15-pixel center-only response of 5.318 and the S2 negative local outlier are retained; no winsorization or clipping is used. (C,D) Pooled-representation shifts use a linear axis. Positive values denote assimilation and negative values contrast relative to the calibrated probe direction. (E,F) The learned coefficient b is unconstrained; its sign and magnitude determine the explicit subtraction but do not alone predict the calibrated shift. Small horizontal offsets and deterministic jitter distinguish groups and individual seeds.")


def information_performance(src):
    name="information_and_performance"
    fig,axes=plt.subplots(3,2,figsize=(8,8.5))
    panel(axes[0,0],"A","Held-out classification","Test accuracy")
    for p in PARTS:
        groups=src.curve(p,"classify","accuracy")
        plot_groups(src,axes[0,0],name,"A",p,SIZES,groups,COLORS[p],MARKERS[p])
    sizes_axis(axes[0,0]);axes[0,0].set_ylim(.45,1.02);axes[0,0].axhline(.5,color="#777777",lw=.6,ls=":")
    panel(axes[0,1],"B","Estimation: train versus test","Mean R²")
    for p in PARTS:
        for metric,style,label in [("performance_train_r2","-","Train"),("r2","--","Test")]:
            groups=[src.measure(f"{p}_p{z}_d1","regress",metric) for z in SIZES]
            plot_groups(src,axes[0,1],name,"B",f"{p} {label}",SIZES,groups,COLORS[p],MARKERS[p],linestyle=style,ci=False)
    sizes_axis(axes[0,1]);axes[0,1].axhline(0,color="#777777",lw=.6)
    axes[0,1].text(.03,.58,"Solid: train; dashed: test",transform=axes[0,1].transAxes,fontsize=10)
    for col,metric in enumerate(["r2","performance_test_rmse_kelvin"]):
        ax=axes[1,col];letter=chr(67+col)
        panel(ax,letter,"Known neutral reference cue","Test R²" if col==0 else "Test RMSE (K)")
        for p,shift in [("S0",-.8),("S2",.8)]:
            for suffix,marker,label in [("","o","Unknown surround"),("_neutral","^","Neutral surround")]:
                groups=[src.measure(f"{p}_p{z}_d1{suffix}","regress",metric,SEEDS10) for z in [9,27,45]]
                raw_groups(src,ax,name,letter,f"{p}, {label}",[9,27,45],groups,COLORS[p],marker,offset=shift,median=False)
        ax.set_xticks([9,27,45]);ax.set_xlim(5,49);ax.set_xlabel("Training pattern width (pixels)")
        if col==0:
            ax.axhline(0,color="#777777",lw=.6);ax.set_ylim(top=1.15)
        else:
            ax.set_ylim(bottom=0)
    finite_tails=[]
    for col,(suffix,epochs) in enumerate([("",80),("_epochs320",320)]):
        ax=axes[2,col];letter=chr(69+col)
        panel(ax,letter,f"Unknown surround: {epochs} epochs","Individual test R²")
        for i,p in enumerate(PARTS):
            groups=[src.measure(f"{p}_p{z}_d1{suffix}","regress","r2",SEEDS10) for z in [9,27,45]]
            raw_groups(src,ax,name,letter,p,[9,27,45],groups,COLORS[p],MARKERS[p],offset=(i-1.5)*1.05)
            finite_tails.extend(v for g in groups for v in g[0]["values_by_seed"].values() if finite(v))
        ax.set_yscale("symlog",linthresh=1,linscale=1)
        ax.axhline(0,color="#555555",lw=.7);ax.set_xticks([9,27,45]);ax.set_xlim(4,50)
        ax.set_xlabel("Training pattern width (pixels)")
        ax.text(.03,.04,"Symmetric log scale",transform=ax.transAxes,fontsize=10)
    for ax in axes[2]:
        ax.set_ylim(min(finite_tails)*1.2,max(1.15,max(finite_tails)*1.1))
        ax.set_yticks([-10,-1,0,1]);ax.set_yticklabels(["−10","−1","0","1"])
    partition_legend(fig,y=.998)
    handles=[Line2D([],[],color="#444444",marker="o",label="Unknown surround"),Line2D([],[],color="#444444",marker="^",label="Neutral surround"),Line2D([],[],color="#444444",ls=":",marker="_",label="Median (E,F)")]
    fig.legend(handles=handles,loc="lower center",ncol=3,frameon=False,bbox_to_anchor=(.53,.005),columnspacing=1)
    fig.subplots_adjust(left=.105,right=.98,top=.925,bottom=.11,hspace=.62,wspace=.38)
    src.save(fig,name,"Task performance, reference information and training budget. (A) Core classifier test accuracy for all five training widths, with separate S0–S3 complete-case means and existing 95% seed-bootstrap intervals, n = 20 per group. The dotted line marks chance accuracy 0.5. (B) Core illuminant-estimation train and held-out test R² are descriptive group means at all five widths, n = 20; solid and dashed lines distinguish train and test. The gap is visible without collapsing scene partitions. (C,D) In S0 and S2 at widths 9, 27 and 45, a known neutral surround is compared with the unknown-surround baseline on test R² and RMSE in kelvin. Both conditions use seeds 60–69; all individual seed values and descriptive means are shown, with circles for unknown and triangles for neutral surrounds. (E,F) The unknown-surround baseline at 80 versus 320 epochs is displayed for all four partitions and all three tested widths using the same ten-seed cohort. Small points are all individual results, solid lines are means and dotted lines are medians. Both panels share a symmetric-log y-scale with linear threshold 1; the full negative tails are preserved. Extra training does not consistently remove held-out errors, whereas the reference cue provides useful information. No new hypothesis tests or intervals are fitted to the auxiliary subsets; source data retain every finite value and undefined entry.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256(args.summary.read_bytes()).hexdigest()
    opener=gzip.open if args.summary.suffix==".gz" else open
    with opener(args.summary,"rt") as handle:
        summary=json.load(handle)
    plt.rcParams.update(STYLE)
    src=Sources(summary,args.summary,digest,args.output)
    for draw in (framework,scale_dissociation,support_interventions,fixed_geometry,context_readout,
                 information_performance,functional_supplement,fixed_initialization_supplement):
        draw(src)
    src.finish()
    print(json.dumps({"figures":list(src.figures),"plotted_groups":len(src.points),"checks":src.checks,
                      "output":str(args.output)},indent=2))


if __name__=="__main__":
    main()
