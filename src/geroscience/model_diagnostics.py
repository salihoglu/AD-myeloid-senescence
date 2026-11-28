"""Independent-donor influence and scale-adjusted design checks for robustness analysis models.

The primary pathology coefficients are not silently refitted, transformed or
replaced. These sensitivity tables reveal collinearity, leverage and the
degree to which an inference depends on a single original human donor.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from geroscience.analysis import ROOT
from geroscience.conditional_inference import (DAM, OUTCOMES, combine_original_sources,
                                         model_frame)

RES = ROOT / "results"
LOCAL_TERMS = (f"Q('{DAM}')", "tau_within", "tau_between", "amyloid_within", "amyloid_between")


def standardized_design_audit(exog: np.ndarray, names: list[str]) -> pd.DataFrame:
    """VIF and scale-independent condition number, excluding the intercept.

    Raw model condition numbers vary with measurement units and intercept
    magnitude. Centering and unit-SD scaling each nonconstant design column
    makes this separate diagnostic interpretable without changing betas.
    """
    matrix = np.asarray(exog, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != len(names) or not np.isfinite(matrix).all():
        raise ValueError("Original conditional regression design is malformed")
    keep = [(j, name) for j, name in enumerate(names)
            if name != "Intercept" and matrix[:, j].std(ddof=1) > 1e-12]
    if len(keep) < 3:
        raise ValueError("Original regression model has insufficient varying covariates")
    cols, terms = zip(*keep)
    x = matrix[:, cols]
    x = (x - x.mean(axis=0)) / x.std(axis=0, ddof=1)
    rank = np.linalg.matrix_rank(x)
    cond = float(np.linalg.cond(x))
    rows = []
    for j, name in enumerate(terms):
        other = np.delete(x, j, axis=1)
        beta, _, _, _ = np.linalg.lstsq(other, x[:, j], rcond=None)
        res = x[:, j] - other @ beta
        ratio = float(np.dot(res, res) / np.dot(x[:, j], x[:, j]))
        vif = float(1.0 / ratio) if ratio > 1e-12 else float("inf")
        rows.append({"design_term": name, "standardized_VIF": vif,
                     "standardized_condition_number": cond,
                     "design_rank_nonconstant_columns": int(rank),
                     "n_nonconstant_covariate_columns": len(terms),
                     "collinearity_flag_VIF_gt5": bool(vif > 5)})
    return pd.DataFrame(rows)


def diagnostic_tables(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    designs = []
    for outcome in OUTCOMES:
        for model in ("global_ADNC", "local_within_between"):
            formula, frame = model_frame(data, outcome, model)
            fit = smf.ols(formula, data=frame).fit()
            diag = standardized_design_audit(fit.model.exog, fit.model.exog_names)
            diag.insert(0, "outcome", outcome)
            diag.insert(1, "model", model)
            diag["original_unscaled_design_condition_number"] = float(fit.condition_number)
            diag["n_independent_donors"] = int(frame.donor.nunique())
            diag["n_donor_regions"] = len(frame)
            if diag.design_rank_nonconstant_columns.iloc[0] != diag.n_nonconstant_covariate_columns.iloc[0]:
                raise ValueError("The primary original pathology model design is rank-deficient")
            designs.append(diag)
    model_diag = pd.concat(designs, ignore_index=True)

    formula, full = model_frame(data, "SenMayo", "local_within_between")
    reference = smf.ols(formula, data=full).fit(
        cov_type="cluster", cov_kwds={"groups": full.donor})
    influence = []
    for original_donor in sorted(full.donor.unique()):
        remaining = full.loc[full.donor != original_donor]
        fit = smf.ols(formula, data=remaining).fit(
            cov_type="cluster", cov_kwds={"groups": remaining.donor})
        for term in LOCAL_TERMS:
            influence.append({"removed_original_donor": original_donor,
                              "outcome": "SenMayo", "model": "local_within_between",
                              "predictor": term,
                              "n_remaining_independent_donors": int(remaining.donor.nunique()),
                              "n_remaining_donor_regions": len(remaining),
                              "beta_full_cohort": float(reference.params[term]),
                              "beta_without_donor": float(fit.params[term]),
                              "p_cluster_donor_without": float(fit.pvalues[term]),
                              "sign_flips_from_full_cohort": bool(np.sign(fit.params[term]) !=
                                                                  np.sign(reference.params[term]))})
    influence_table = pd.DataFrame(influence)
    audit = {"source": "original 84-SEA-AD-donor regional M3-minus-other signatures and quantitative pathology",
             "n_design_models": 8, "n_original_donors_in_LODO": full.donor.nunique(),
             "influence_unit": "omit one full original donor across all regions",
             "diagnostics": "full-model standardized-column VIF and condition number; raw condition number retained for reference",
             "preserved_primary_coefficients": True,
             "max_standardized_VIF": float(model_diag.standardized_VIF.max()),
             "max_standardized_condition_number": float(model_diag.standardized_condition_number.max()),
             "n_LODO_beta_sign_flips": int(influence_table.sign_flips_from_full_cohort.sum()),
             "association_not_causality": True}
    return model_diag, influence_table, audit


def main() -> None:
    data = combine_original_sources(
        pd.read_csv(RES / "M3_vs_other_paired_senescence_signatures.csv"),
        pd.read_csv(RES / "seaad_micro_donor_region_metadata.csv"),
        pd.read_csv(RES / "regional_pathology_exact_join.csv"),
        pd.read_csv(RES / "seaad_M3_nucleus_QC_by_donor_region.csv"))
    design, influence, audit = diagnostic_tables(data)
    design.to_csv(RES / "conditional_model_design_diagnostics.csv", index=False)
    influence.to_csv(RES / "SenMayo_conditional_leave_one_donor_out.csv", index=False)
    (RES / "model_robustness_provenance.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
