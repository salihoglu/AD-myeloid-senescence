"""Publication-scale, source-audited atlas donor-selection figure panels.

All points and intervals are computed from true original donor results. No
cell-level pseudoreplicate is plotted as an independent human donor.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from geroscience.analysis import ROOT


AD_COLOR = "#D55E00"
CONTROL_COLOR = "#0072B2"


def figure_atlas_selection(results: Path, figures: Path, *, tier: str = "frozen") -> list[Path]:
    prefix = f"atlas_{tier}_"
    donor = pd.read_csv(results / (prefix + "donor_composition.csv"))
    by_source = pd.read_csv(results / (prefix + "source_stratified_composition.csv"))
    eligibility = pd.read_csv(results / (prefix + "capture_threshold_eligibility.csv"))
    interactions = pd.read_csv(results / (prefix + "capture_threshold_interaction.csv"))
    if donor.source_original_donor.duplicated().any():
        raise ValueError("Original donor identities duplicated in plotting input")
    if (not donor.fraction_author_GPNMB.between(0, 1).all() or
            donor.n_source_microglial_cells.sum() <= 0):
        raise ValueError("Original donor fractions are not source-consistent")
    rng = np.random.default_rng(20703)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "svg.fonttype": "none",
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.5), constrained_layout=True)
    ax = axes[0, 0]
    groups = []
    for source in sorted(donor.source.dropna().unique()):
        for group in ("AD", "Control"):
            data = donor.loc[(donor.source.eq(source)) &
                             donor.source_disease_group.eq(group), "fraction_author_GPNMB"].to_numpy()
            if not len(data):
                continue
            groups.append((source, group, data))
    for pos, (source, group, values) in enumerate(groups, 1):
        colour = AD_COLOR if group == "AD" else CONTROL_COLOR
        ax.scatter(pos + rng.uniform(-.21, .21, size=len(values)), 100*values,
                   color=colour, s=9, alpha=.23, edgecolors="none", zorder=1)
        lo, q1, med, q3, hi = np.percentile(values, [5, 25, 50, 75, 95])*100
        ax.plot([pos, pos], [lo, hi], color=colour, lw=1.4, zorder=2)
        ax.add_patch(plt.Rectangle((pos-.22, q1), .44, q3-q1, linewidth=1.1,
                                   edgecolor=colour, facecolor="white", zorder=3))
        ax.plot([pos-.22, pos+.22], [med, med], lw=1.8, color=colour, zorder=4)
    ax.set_xticks(range(1, len(groups)+1),
                  [f"{s} {g}\nn={len(v)}" for s, g, v in groups], rotation=0)
    ax.set_ylabel("Captured author-GPNMB / source microglia (%)")
    ax.set_title("A  Independent-donor captured composition", loc="left", fontweight="bold")
    ax.set_ylim(bottom=-2)

    ax = axes[0, 1]
    tested = by_source.loc[by_source.status.eq("EXPLORATORY_WITHIN_ORIGINAL_SOURCE")].copy()
    for i, (_, row) in enumerate(tested.iterrows(), 1):
        estimate = row.mean_fraction_AD_minus_Control * 100
        lower, upper = (estimate - row.bootstrap_ci95_low*100,
                        row.bootstrap_ci95_high*100 - estimate)
        ax.errorbar(estimate, i, xerr=np.array([[lower], [upper]]),
                    fmt="o", markersize=6, color="#333333", capsize=3, lw=1.5)
    ax.axvline(0, ls="--", color="#888888", lw=1)
    ax.set_yticks(range(1, len(tested)+1),
                  [f"Source {row.source} (AD {int(row.n_AD_original_donors)}, "
                   f"control {int(row.n_Control_original_donors)})"
                   for _, row in tested.iterrows()])
    ax.set_ylim(.4, max(1, len(tested))+.6)
    ax.set_xlabel("AD − control mean captured fraction (percentage points)")
    ax.set_title("B  Within-source donor bootstrap", loc="left", fontweight="bold")
    missing = by_source.loc[~by_source.status.eq("EXPLORATORY_WITHIN_ORIGINAL_SOURCE")]
    if len(missing):
        reasons = ", ".join(str(x) for x in missing.source)
        ax.text(.02, .02, f"Not estimable: source(s) {reasons}", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=8, color="#555555")

    ax = axes[1, 0]
    for group, color in (("AD", AD_COLOR), ("Control", CONTROL_COLOR)):
        data = eligibility.loc[eligibility.source_disease_group.eq(group)].sort_values(
            "min_cells_per_author_subtype")
        ax.plot(data.min_cells_per_author_subtype, 100*data.fraction_eligible,
                "-o", color=color, linewidth=2, markersize=5,
                label=f"{group} (all n={int(data.n_strict_source_donors.iloc[0])})")
    ax.set_xscale("symlog", linthresh=3)
    ax.set_xticks(sorted(eligibility.min_cells_per_author_subtype.unique()))
    ax.set_xticklabels([str(int(x)) for x in sorted(eligibility.min_cells_per_author_subtype.unique())])
    ax.set_ylim(0, 103)
    ax.set_xlabel("Minimum source cells per author subtype")
    ax.set_ylabel("Eligible original source donors (%)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("C  Differential donor-selection sensitivity", loc="left", fontweight="bold")

    ax = axes[1, 1]
    names = ("DAM19_unique_no_GPNMB", "SenMayo_unique")
    legend = ((names[0], AD_COLOR, "DAM unique, marker excluded"),
              (names[1], CONTROL_COLOR, "SenMayo unique"))
    for name, color, text in legend:
        subset = interactions.loc[
            interactions.signature.eq(name) &
            interactions.status.eq("EXPLORATORY_BETWEEN_SOURCE_DISEASE_GROUPS")].sort_values(
                "min_cells_per_author_subtype")
        if subset.empty:
            continue
        x = subset.min_cells_per_author_subtype.to_numpy(dtype=float)
        y = subset.mean_AD_minus_Control_of_paired_subtype_effects.to_numpy(dtype=float)
        error = np.stack([y-subset.ci95_low.to_numpy(dtype=float),
                          subset.ci95_high.to_numpy(dtype=float)-y])
        if (error < -1e-10).any():
            raise ValueError("Original donor Welch confidence intervals inconsistent")
        ax.errorbar(x, y, yerr=np.maximum(error, 0), marker="o", markersize=5,
                    capsize=3, lw=1.8, color=color, label=text)
    ax.axhline(0, ls="--", color="#888888", lw=1)
    ax.set_xscale("symlog", linthresh=3)
    ax.set_xticks(sorted(eligibility.min_cells_per_author_subtype.unique()))
    ax.set_xticklabels([str(int(x)) for x in sorted(eligibility.min_cells_per_author_subtype.unique())])
    ax.set_xlabel("Minimum cells per source subtype")
    ax.set_ylabel("AD − control of original paired program effects")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("D  Disease interaction across capture thresholds", loc="left", fontweight="bold")
    valid_q = interactions.q_BH_all_thresholds_and_interactions.dropna()
    if len(valid_q):
        ax.text(.02, .02, f"Min joint BH q={valid_q.min():.3g}; 50-cell controls may abstain",
                transform=ax.transAxes, fontsize=8, va="bottom")
    fig.suptitle("Original-source microglia: donor composition and selection audit", fontweight="bold")
    figures.mkdir(parents=True, exist_ok=True)
    outputs = [figures / f"atlas_{tier}_donor_composition_and_capture.{extension}"
               for extension in ("pdf", "svg", "png")]
    for filename in outputs:
        fig.savefig(filename, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=("frozen", "fresh"), default="frozen")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    for output in figure_atlas_selection(args.results, args.figures, tier=args.tier):
        print(output)


if __name__ == "__main__":
    main()
