"""Publication-style evidence displays with explicit units, FDR and uncertainty."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from geroscience.analysis import ROOT

RES = ROOT / "results"
FIG = ROOT / "figures"


def export(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def donor_holdout():
    path = RES / "M3_heldout_donor_scores.csv"
    if not path.exists():
        return False
    data = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(9, 5))
    sorted_data = data.sort_values("heldout_paired_delta")
    x = np.arange(len(data))
    ax.bar(x, sorted_data.heldout_paired_delta,
           color=np.where(sorted_data.heldout_paired_delta >= 0, "#3d829f", "#c47b60"))
    ax.axhline(0, color="#555", lw=1)
    ax.set_xlabel("Original SEA-AD MTG donor, ordered by held-out difference")
    ax.set_ylabel("M3 − Other, reselected TRAIN-only marker score")
    # Submission figure heading belongs in the separate figure legend.
    ax.text(.01, .99, "No held-out donor contributes to marker selection or scale fit.\n"
            "This is NOT independent GEO replication or a senescence identity test.",
            transform=ax.transAxes, va="top", fontsize=9,
            bbox={"facecolor": "white", "alpha": .92, "edgecolor": "#ddd"})
    export(fig, "Fig25_original_donor_heldout_M3")
    return True


def reconciled():
    path = RES / "MTG_score_CAMERA_fry_direction_reconciliation.csv"
    if not path.exists():
        return False
    data = pd.read_csv(path)
    fig, (ax, side) = plt.subplots(1, 2, figsize=(13.3, 5.0),
                                  gridspec_kw={"width_ratios": [1.1, 1.2]})
    labels = [s.replace("Reactome_", "").replace("_", " ") for s in data.signature]
    y = np.arange(len(data))
    left = data.mean_M3_minus_other_zscore.to_numpy(dtype=float)
    a = left - data.paired_zscore_95CI_low.to_numpy(dtype=float)
    b = data.paired_zscore_95CI_high.to_numpy(dtype=float) - left
    ax.errorbar(left, y, xerr=[a, b], fmt="o", capsize=4, color="#256588")
    ax.axvline(0, lw=1, linestyle="--", color="gray")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    side.set_xlim(0, 1)
    ax.set_ylim(len(data) - .4, -1.0)
    side.set_ylim(ax.get_ylim())
    side.axis("off")
    side.set_title("Competitive CAMERA vs paired scores (BH FDR)", fontsize=11)
    side.text(.02, -.63, "CAMERA", fontsize=9, fontweight="bold")
    side.text(.35, -.63, "q CAMERA", fontsize=9, fontweight="bold")
    side.text(.59, -.63, "q paired", fontsize=9, fontweight="bold")
    side.text(.82, -.63, "Direction", fontsize=9, fontweight="bold")
    for i, row in enumerate(data.itertuples(index=False)):
        side.text(.02, i, row.camera_competitive_direction, va="center", fontsize=10)
        side.text(.35, i, f"{row.camera_competitive_FDR:.3g}", va="center", fontsize=10)
        side.text(.59, i, f"{row.paired_score_BH_FDR:.3g}", va="center", fontsize=10)
        side.text(.82, i, row.discordance_direction.lower(), va="center", fontsize=10,
                  color="#af523b" if row.discordance_direction == "YES" else "#397765")
    ax.set_xlabel("M3 − Other paired gene score (95% CI)")
    ax.set_ylabel(f"Gene program (SEA-AD MTG; n={data.n_original_paired_donors.min()} donors)")
    ax.grid(axis="x", alpha=.12)
    fig.tight_layout()
    export(fig, "Fig26_CAMERA_score_discordance")
    return True


def regional_pathology():
    path = RES / "M3_DAM_senescence_pathology_conditional.csv"
    if not path.exists():
        return False
    data = pd.read_csv(path)
    data = data.loc[(data.model == "local_within_between") &
                    (data.predictor.isin(["tau_within", "tau_between", "amyloid_within", "amyloid_between"]))]
    outcomes = ["SenMayo", "Reactome_SASP", "Reactome_Cellular_Senescence",
                "Reactome_DNA_Damage_Senescence"]
    predictors = ["tau_within", "tau_between", "amyloid_within", "amyloid_between"]
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.0), sharex=False)
    for ax, pred in zip(axes.flat, predictors):
        sub = data.loc[data.predictor == pred].set_index("outcome").reindex(outcomes)
        x = np.arange(len(sub))
        colors = ["#27856f" if val < .05 else "#a6a6a6"
                  for val in sub.q_BH_within_predictor_family]
        ax.barh(x, sub.beta, color=colors, alpha=.84)
        ax.errorbar(sub.beta, x, xerr=[sub.beta-sub.ci_low, sub.ci_high-sub.beta],
                    fmt="none", color="#222", capsize=3, lw=1)
        ax.axvline(0, color="#555", lw=1)
        ax.set_yticks(x, [f"{s.replace('Reactome_', '').replace('_', ' ')} (q={q:.2g})"
                          for s, q in zip(outcomes, sub.q_BH_within_predictor_family)], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("Donor-clustered adjusted beta (95% CI)")
        ax.set_title(f"{pred.replace('_', ' ')}", fontsize=11)
    n, nr = int(data.n_donors.min()), int(data.n_donor_regions.min())
    fig.text(.5, .005, f"Source: n={n} independent donors, {nr} donor-regions; green: q < 0.05",
             ha="center", fontsize=9)
    fig.tight_layout()
    export(fig, "Fig27_DAM_adjusted_regional_pathology")
    return True


def external_transfer_robustness():
    path = RES / "external_M3_donor_threshold_sensitivity.csv"
    if not path.exists():
        return False
    data = pd.read_csv(path).sort_values("minimum_gated_nuclei")
    fig, ax = plt.subplots(figsize=(10.5, 5.7))
    y = np.arange(len(data))
    x = data.AD_minus_control_donor_mean_fraction.to_numpy()
    err = [x - data.donor_bootstrap95CI_low.to_numpy(),
           data.donor_bootstrap95CI_high.to_numpy() - x]
    ax.errorbar(x, y, xerr=err, fmt="o", color="#256588", capsize=4)
    ax.axvline(0, color="gray", linestyle="--", lw=1)
    labels = [f"At least {r.minimum_gated_nuclei} nuclei: {r.n_AD_APOE3_donors} AD / "
              f"{r.n_control_APOE3_donors} controls (q={r.q_BH_across_four_nested_nucleus_thresholds:.2g})"
              for r in data.itertuples(index=False)]
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("AD − control mean putative-M3 fraction; 95% donor-bootstrap CI")
    ax.grid(axis="x", alpha=.15)
    fig.text(.21, .01, "Fixed source classifier; no true external M3 labels. FDR across correlated exploratory thresholds. "
             "Inference unit = original independent donor.", fontsize=9)
    fig.tight_layout(rect=(0, .045, 1, 1))
    export(fig, "Fig28_GSE254205_external_donor_robustness")
    return True


def senmayo_genewise():
    path = RES / "SenMayo_original_gene_direction_audit.csv"
    if not path.exists():
        return False
    data = pd.read_csv(path)
    if data.empty:
        return False
    p = np.maximum(data.edger_QLF_transcriptome_FDR.to_numpy(), 1e-300)
    x = data.edger_QLF_log2FC_M3_vs_other.to_numpy()
    sig = p < .05
    fig, ax = plt.subplots(figsize=(10.4, 6.0))
    ax.scatter(x[~sig], -np.log10(p[~sig]), c="#a5a5a5", s=22, alpha=.8,
               label="QLF FDR ≥ 0.05")
    ax.scatter(x[sig & (x > 0)], -np.log10(p[sig & (x > 0)]), c="#cd7b47", s=37,
               alpha=.9, label="Significant up")
    ax.scatter(x[sig & (x < 0)], -np.log10(p[sig & (x < 0)]), c="#326d95", s=37,
               alpha=.9, label="Significant down")
    ax.axvline(0, color="gray", lw=1, linestyle="--")
    ax.axhline(-np.log10(.05), color="gray", lw=1, linestyle=":")
    ax.set_xlabel("Original donor-paired edgeR QLF log2 fold change, M3 − Other")
    ax.set_ylabel("−log10 genome-wide edgeR QLF FDR")
    ax.legend(frameon=False, loc="upper right")
    fig.text(.07, .01, "Single-gene signs do not recalculate CAMERA/fry; SenMayo is a mixed-response transcriptomic proxy.",
             fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, 1))
    export(fig, "Fig29_SenMayo_genewise_heterogeneity")
    return True


def conditional_lodo():
    path = RES / "SenMayo_conditional_leave_one_donor_out.csv"
    if not path.exists():
        return False
    data = pd.read_csv(path)
    ordered = ["tau_within", "tau_between", "amyloid_within", "amyloid_between",
               "Q('DAM_activation_candidate_19_genes')"]
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 7.8))
    for ax, predictor in zip(axes.flat, ordered):
        subset = data[data.predictor == predictor]
        ref = subset.beta_full_cohort.iloc[0]
        ax.plot(subset.beta_without_donor.to_numpy(),
                np.arange(len(subset)), ".", color="#527e98", ms=3, alpha=.65)
        ax.axvline(ref, color="#c16c40", lw=1.6, label="Full original cohort")
        ax.axvline(0, color="#777", lw=.8, ls="--")
        flips = int(subset.sign_flips_from_full_cohort.sum())
        ax.set_title(predictor.replace("Q('DAM_activation_candidate_19_genes')", "DAM19") +
                     f"\n{flips}/84 donor deletions reverse beta sign", fontsize=10)
        ax.set_xlabel("Adjusted beta")
        ax.set_ylim(len(subset), -1)
        ax.set_yticks([])
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 3))
    axes.flat[-1].axis("off")
    fig.tight_layout()
    export(fig, "Fig30_SenMayo_conditional_donor_influence")
    return True


def main():
    generated = [name for name, func in (("Fig25", donor_holdout), ("Fig26", reconciled),
                                         ("Fig27", regional_pathology),
                                         ("Fig28", external_transfer_robustness),
                                         ("Fig29", senmayo_genewise),
                                         ("Fig30", conditional_lodo)) if func()]
    print("robustness analysis original-data publication figures: " + ", ".join(generated or ["none; prerequisites pending"]))


if __name__ == "__main__":
    main()
