"""Falsifiable main hypothesis: DAM-like M3 rather than established senescence.

Never promote a transcriptomic signature to p16/p21-positive cell identity.
Always re-check external gate quality and failed RNA–MERFISH concordance.
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from geroscience.analysis import ROOT, bh_adjust

RES, REP, FIG = ROOT / "results", ROOT / "reports", ROOT / "figures"


def donor_dam_vs_senescent() -> pd.DataFrame:
    original = pd.read_csv(RES / "M3_vs_other_paired_senescence_signatures.csv")
    mtg = original.loc[original.region == "MTG"]
    required = {"unit", "donor", "signature", "m3_minus_other_zscore"}
    if not required <= set(mtg):
        raise ValueError("Original SEA-AD paired donor signature design changed")
    matrix = mtg.pivot(index="donor", columns="signature", values="m3_minus_other_zscore")
    choices = {
        "DAM_minus_SenMayo": ("DAM_activation_candidate_19_genes", "SenMayo"),
        "DAM_minus_SASP": ("DAM_activation_candidate_19_genes", "Reactome_SASP"),
        "DAM_minus_DNA_damage": ("DAM_activation_candidate_19_genes",
                               "Reactome_DNA_Damage_Senescence"),
        "DAM_minus_cellular_senescence": ("DAM_activation_candidate_19_genes",
                                        "Reactome_Cellular_Senescence"),
    }
    tests = []
    for name, (a, b) in choices.items():
        if a not in matrix or b not in matrix:
            continue
        paired = (matrix[a] - matrix[b]).dropna()
        if len(paired) < 35:
            raise ValueError("Unexpectedly few original same-MTG donor signatures")
        t = stats.ttest_1samp(paired, 0)
        ci = stats.t.interval(.95, len(paired) - 1,
                              loc=paired.mean(), scale=stats.sem(paired))
        tests.append({"hypothesis": name, "n_original_MTG_donors": len(paired),
                      "mean_DAM_excess_zscore_difference": paired.mean(),
                      "ci_low": ci[0], "ci_high": ci[1], "p_paired_t": t.pvalue,
                      "fraction_donors_positive": float((paired > 0).mean()),
                      "interpretation": "difference in within-cohort standardized gene programs, not molecular causality"})
    result = pd.DataFrame(tests)
    result["q_BH_exploratory_DAM_versus_senescent"] = bh_adjust(result.p_paired_t.to_numpy())
    result.to_csv(RES / "MTG_original_donor_DAM_vs_senescence_hypothesis.csv", index=False)
    return result


def geo39_technical_audit() -> dict:
    data = pd.read_csv(RES / "GSE260461_FANS_gate_donor_QC.csv")
    if data.gsm.nunique() != 39 or len(data) != 39:
        raise ValueError("GSE260461 original 39-donor QC identity missing")
    gate = "putative_microglia_nuclei_gate_0.0"
    data["gate_capture_fraction"] = data[gate] / data.source_total_nuclei
    summary = data.groupby("diagnosis").agg(n_original_donors=("gsm", "size"),
                                            mean_capture_fraction=("gate_capture_fraction", "mean"),
                                            median_capture_fraction=("gate_capture_fraction", "median"),
                                            median_micro_nuclei=(gate, "median")).reset_index()
    summary.to_csv(RES / "GSE260461_gate_capture_source_bias.csv", index=False)
    ad = data.loc[data.diagnosis == "AD", "gate_capture_fraction"]
    control = data.loc[data.diagnosis == "CTRL", "gate_capture_fraction"]
    return {"n_source_donors": 39,
            "gate": gate, "AD_mean_fraction": float(ad.mean()),
            "CTRL_mean_fraction": float(control.mean()),
            "p_capture_fraction_MannWhitney": float(stats.mannwhitneyu(ad, control).pvalue),
            "author_celltype_annotations_available": False,
            "conclusion": "Marker gating is not original supervised label transfer; cell state fractions may be affected by FANS selection."}


def spatial_regulatory_guard() -> dict:
    original = pd.read_csv(RES / "spatial_MTG_RNA_MERFISH_concordance.csv")
    if len(original) != 1:
        raise ValueError("Source cross-platform transcriptomic concordance table changed")
    row = original.iloc[0]
    return {"source": "SEA-AD matched MTG donors; 27",
            "rho": float(row.spearman_rho), "p": float(row.p_unadjusted),
            "n_matched_donors": int(row.n_donors_same_SEAAD_cohort),
            "RNA_MERFISH_concordance_supported": bool(row.p_unadjusted < .05 and row.spearman_rho > .3),
            "unsupported_claims": [
                "SEA-AD Micro-PVM_3 state confidently localized to amyloid plaques",
                "Micro-PVM_3-specific TF binding or differential chromatin accessibility",
                "Direct regulatory linkage of cross-study published GSE214979 motif overlays"
            ],
            "required_for_claim": "same specimen or harmonized donor-state RNA-MERFISH concordance and paired cell-state ATAC peak accessibility"}


def fig_dam(result: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.1, 4.9))
    fig.patch.set_facecolor("white")
    position = np.arange(len(result))
    ax.errorbar(result.mean_DAM_excess_zscore_difference, position,
                xerr=[result.mean_DAM_excess_zscore_difference - result.ci_low,
                      result.ci_high - result.mean_DAM_excess_zscore_difference],
                fmt="o", capsize=4, color="#24668b", ecolor="#406779", markersize=8)
    ax.axvline(0, color="#b74a43", lw=1.5, ls="--")
    ax.set_yticks(position, [x.replace("DAM_minus_", "DAM – ") for x in result.hypothesis])
    ax.set_xlabel("Original donor-paired M3–other program contrast: DAM excess (z-score)")
    ax.set_title("Exploratory DAM-like versus senescence-like contrast")
    ax.grid(axis="x", alpha=.17)
    ax.invert_yaxis()
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "Fig20_donor_DAM_vs_senescence.pdf")
    fig.savefig(FIG / "Fig20_donor_DAM_vs_senescence.png", dpi=220)
    plt.close(fig)


def main():
    result = donor_dam_vs_senescent()
    technical = geo39_technical_audit()
    spatial = spatial_regulatory_guard()
    fig_dam(result)
    provenance = {
        "main_exploratory_claim": "Within original SEA-AD MTG donors, Micro-PVM_3 is DAM-like but lacks convergent senescence-transcriptomic specificity; hypothesis formulated after observing source data.",
        "hypothesis_tests": len(result),
        "gene_inference": ("Genuine source MTG donor-paired edgeR QL executed; see reports/edger_executed.md"
                           if (RES / "MTG_M3_vs_other_donor_paired_edger_QLF.csv.gz").is_file()
                           else "Gene-level edgeR QL not executed in current workspace; run make edger-paired"),
        "geo39": technical, "spatial_rna_atac": spatial,
        "uncertainty": "Cross-platform/cross-study TF and spatial associations are exploratory and do not prove M3 plaque proximity."}
    (RES / "main_hypothesis_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (REP / "main_hypothesis.md").write_text(
        "# GeroScience external-evidence analysis main falsifiable hypothesis\n\n"
        "**Primary biological interpretation:** SEA-AD Micro-PVM_3 is"
        " transcriptionally consistent with disease-associated activation (DAM);"
        " it is not yet proven to be cellular senescence. "
        "Four exploratory post hoc original-donor paired contrasts are displayed in"
        " Fig20 and the CSV table, always keeping 66 original donor units.\n\n"
        f"**External GSE260461 cell-gating check:** source n=39,"
        f" AD mean captured fraction {technical['AD_mean_fraction']:.3f},"
        f" controls {technical['CTRL_mean_fraction']:.3f}; p={technical['p_capture_fraction_MannWhitney']:.3g}."
        " Cell labels are marker-inferred, not provided by GEO.\n\n"
        f"**Spatial falsification check:** matched RNA–MERFISH rho={spatial['rho']:.3f},"
        f" p={spatial['p']:.3f}, n={spatial['n_matched_donors']}."
        " Hence an M3-specific plaque-proximal spatial mechanism must NOT be claimed. "
        "GSE214979 original published peak-gene and TF overlays are cross-study,"
        " not M3-specific ATAC peak measurements.\n")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
