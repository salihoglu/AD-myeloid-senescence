"""GSE260461 39-donor transport: M3 program beyond DAM and FANS capture bias.

No author-supplied cell-level label is available in GEO 10x source.
Therefore this is a *gene-program* conditional sensitivity analysis, NEVER
an inference that the Micro-PVM_3 cell subtype was observed or reproduced.
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
import statsmodels.api as sm

from geroscience.analysis import ROOT, bh_adjust

RES, REP = ROOT / "results", ROOT / "reports"


def main():
    source = pd.read_csv(RES / "GSE260461_39donor_source_signature_scores.csv")
    if source.gsm.nunique() != 39:
        raise ValueError("Original GSE260461 source donor identity changed")
    original = source.pivot(index="gsm", columns="signature", values="score")
    meta = source.drop_duplicates("gsm").set_index("gsm")
    canonical = "DAM_activation_candidate_19_genes"
    targets = ["SEAAD_M3_up_transferred", "SEAAD_M3_down_transferred", "SenMayo", "Reactome_SASP"]
    original = original.join(meta[["diagnosis", "sex", "age", "apoe_e4",
                                   "source_total_nuclei", "reference_feature_count",
                                   "putative_microglia_nuclei_gate_0.0"]])
    original["fraction_gated"] = original["putative_microglia_nuclei_gate_0.0"] / original.source_total_nuclei
    original["AD"] = (original.diagnosis == "AD").astype(int)
    original["sex_male"] = (original.sex == "male").astype(int)
    original["ref_catalog_36601"] = (original.reference_feature_count == 36601).astype(int)
    original["age_centered"] = original.age - original.age.mean()
    results = []
    for signature in targets:
        column = [signature, canonical, "AD", "sex_male", "apoe_e4",
                  "age_centered", "fraction_gated", "ref_catalog_36601"]
        subset = original[column].replace([np.inf, -np.inf], np.nan).dropna()
        if len(subset) != 39:
            raise ValueError("Original GEO 39-donor validation lost source donor information")
        X = sm.add_constant(subset[[canonical, "AD", "sex_male", "apoe_e4",
                                   "age_centered", "fraction_gated", "ref_catalog_36601"]])
        if np.linalg.matrix_rank(X) != X.shape[1]:
            raise ValueError("Original donor DAM-adjusted model rank deficient")
        fit = sm.OLS(subset[signature], X).fit(cov_type="HC3")
        low, high = fit.conf_int().loc["AD"]
        results.append({"signature": signature, "n_original_donors": len(subset),
                        "beta_AD_conditional_on_DAM_capture_age_sex_APOE_reference": fit.params["AD"],
                        "ci_low": low, "ci_high": high, "p_hc3": fit.pvalues["AD"],
                        "beta_DAM": fit.params[canonical],
                        "interpretation": "source marker-gated microglial RNA program only; not original M3 cell labels"})
    tested = pd.DataFrame(results)
    tested["q_BH_all_four_transferred_programs"] = bh_adjust(tested.p_hc3.to_numpy())
    tested.to_csv(RES / "GSE260461_DAM_capture_adjusted_M3_programs.csv", index=False)
    (REP / "GSE260461_program_annotation.md").write_text(
        "# Explicit source annotation limitation and conditional M3 program test\n\n"
        "All **39** original GEO donors are retained in the complete-case model. "
        "Outcome: source-discovery M3-up/M3-down and original senescence program scores. "
        "Covariates: genuine donor status, age, sex, APOE ε4 dosage, original marker-gate "
        "fraction, 10X gene reference catalog, and original DAM19 signature. "
        "HC3 robust standard errors plus BH FDR test whether AD program associations "
        "remain after measured disease-activation and capture covariates. "
        "A non-significant coefficient cannot prove equivalent biology.\n\n"
        "**No definitive Micro-PVM_3 cell-label transfer has been performed**: "
        "source GEO libraries contain no ground-truth author subtype labels, "
        "and no cell-wise transferable reference embeddings are supplied. "
        "Cross-study gene-program transport is the strict allowable inference.\n")
    print(json.dumps({"n_donors": 39, "n_tests": len(tested),
                      "source": "GSE260461 original 10x marker-gated donor RNA"}, indent=2))


if __name__ == "__main__":
    main()
