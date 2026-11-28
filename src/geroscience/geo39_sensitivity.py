"""GSE260461 original-donor confounder, source-build and influence checks.

Reuses genuinely computed integer-UMI donor-pseudobulk matrices; no further
2GB tar decoding required. All contrasts preserve donor as biological unit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from geroscience.analysis import ROOT, bh_adjust, signature_score
from geroscience.donor_pseudobulk import get_gene_sets
from geroscience.sparse_h5ad import log_cpm
from geroscience.geo_validation import source_derived_m3_markers
from geroscience.microglia_state import DAM_PROXY


def run() -> None:
    source = ROOT / "data/processed/GSE260461_microglia_gate_0p0_raw_UMIs.tsv.gz"
    donor = pd.read_csv(ROOT / "results/GSE260461_FANS_gate_donor_QC.csv")
    raw = pd.read_csv(source, sep="\t", index_col=0)
    if len(donor) != 39 or raw.shape[1] != 39 or raw.columns.tolist() != donor.gsm.tolist():
        raise ValueError("Original GEO39 matched donor labels incorrect")
    count = raw.to_numpy().T
    eligible = (count >= 5).sum(axis=0) >= 10
    expr = pd.DataFrame(log_cpm(count)[:, eligible].T,
                        index=raw.index.to_numpy()[eligible], columns=donor.gsm)
    sets = {"SenMayo": get_gene_sets()["SenMayo"],
            "Reactome_SASP": get_gene_sets()["Reactome_SASP"],
            "DAM_activation_candidate_19_genes": DAM_PROXY}
    transferred, _ = source_derived_m3_markers()
    sets.update(transferred)
    scores = []
    for label, genelist in sets.items():
        y, covered = signature_score(expr, genelist)
        for sample, value in y.items():
            scores.append({"gsm": sample, "signature": label,
                           "score": float(value), "n_genes": covered})
    scored = pd.DataFrame(scores).merge(donor, on="gsm", validate="many_to_one")
    scored.to_csv(ROOT / "results/GSE260461_39donor_source_signature_scores.csv", index=False)
    summary = []
    for signature, group in scored.groupby("signature", observed=True):
        for condition in ("all_original_donors", "uniform_36601_gene_reference",
                          "adjust_capture_fraction", "exclude_lowest_micro_nucleus_yield_quartile"):
            frame = group.copy()
            if condition == "uniform_36601_gene_reference":
                frame = frame.loc[frame.reference_feature_count == 36601].copy()
            if condition == "exclude_lowest_micro_nucleus_yield_quartile":
                minimum = group["putative_microglia_nuclei_gate_0.0"].quantile(.25)
                frame = frame.loc[frame["putative_microglia_nuclei_gate_0.0"] > minimum].copy()
            if len(frame) < 25 or frame.diagnosis.nunique() != 2:
                summary.append({"signature": signature, "condition": condition,
                                "n_donors": len(frame), "status": "insufficient_original_donors"})
                continue
            X = pd.DataFrame({"const": 1, "AD": (frame.diagnosis == "AD").astype(float),
                              "age": frame.age, "male": (frame.sex == "male").astype(float),
                              "apoe_e4": frame.apoe_e4})
            if condition == "adjust_capture_fraction":
                X["captured_micro_fraction"] = (frame["putative_microglia_nuclei_gate_0.0"] /
                                               frame.source_total_nuclei)
            if np.linalg.matrix_rank(X.to_numpy()) != len(X.columns):
                summary.append({"signature": signature, "condition": condition,
                                "n_donors": len(frame), "status": "rank_deficient"})
                continue
            y = frame.score
            model = sm.OLS(y, X).fit(cov_type="HC3")
            lo, hi = model.conf_int().loc["AD"]
            loo = []
            for idx in range(len(frame)):
                keep = np.arange(len(frame)) != idx
                loo.append(float(sm.OLS(y.iloc[keep], X.iloc[keep]).fit().params["AD"]))
            summary.append({"signature": signature, "condition": condition,
                            "n_donors": len(frame), "beta_AD": model.params["AD"],
                            "ci_low": lo, "ci_high": hi, "p_hc3": model.pvalues["AD"],
                            "LOO_min_beta": min(loo), "LOO_max_beta": max(loo),
                            "status": "estimated"})
    report = pd.DataFrame(summary)
    report["q_all_sensitivity_tests"] = np.nan
    valid = report.p_hc3.notna()
    report.loc[valid, "q_all_sensitivity_tests"] = bh_adjust(report.loc[valid, "p_hc3"].to_numpy())
    report.to_csv(ROOT / "results/GSE260461_technical_influence_sensitivity.csv", index=False)
    (ROOT / "reports/GSE260461_sensitivity.md").write_text(
        "# GEO GSE260461 independent donor sensitivity analyses\n\n"
        "The original NCBI sample matrices use mixed 36,601/33,538 feature "
        "catalogs (38 vs 1 donors, respectively; check QC for exact catalog). "
        "Gene symbols were harmonized and duplicate source symbols summed. "
        "The 39-donor disease contrast is repeated after exclusion of the "
        "singleton alternate gene reference; after adjusting the original "
        "captured putative-microglia fraction; and excluding the lowest "
        "quartile of gated original nuclei. This last variable may mediate "
        "or collide with disease associations, so it is *secondary*. "
        "Leave-one-donor-out effect ranges and multi-test BH are reported.\n")
    print("source-discovery analysis GSE260461 donor sensitivity:", len(report), "models")


if __name__ == "__main__":
    run()
