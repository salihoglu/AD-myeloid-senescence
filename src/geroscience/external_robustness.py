"""Predeclared donor-level sensitivity of exploratory external M3 transfer.

Uses *only* original GSE254205 donor totals and the source-trained fixed
classifier's decisions. It neither retrains on external disease labels nor
treats cells as independent donors. APOE3-only is the disease contrast;
APOE4 AD specimens have no genotype-matched controls in this dataset.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from geroscience.analysis import ROOT, bh_adjust

RES = ROOT / "results"
MIN_GATED_CELLS = (10, 20, 30, 50)
SEED = 20261029


def verify_donors(raw: pd.DataFrame) -> pd.DataFrame:
    cols = {"donor", "original_diagnosis_apoe", "n_original_gated_microglial_nuclei",
            "n_model_predicted_putative_M3"}
    if not cols <= set(raw):
        raise ValueError("Original GSE254205 donor prediction count fields missing")
    if raw.donor.isna().any() or raw.donor.duplicated().any() or raw.donor.nunique() != 26:
        raise ValueError("Original independent GSE254205 donor labels invalid")
    out = raw.copy()
    n = pd.to_numeric(out.n_original_gated_microglial_nuclei, errors="raise")
    k = pd.to_numeric(out.n_model_predicted_putative_M3, errors="raise")
    if n.isna().any() or k.isna().any() or (n <= 0).any() or (k < 0).any() or (k > n).any():
        raise ValueError("Original external patient counts invalid")
    if not (np.allclose(n, np.rint(n)) and np.allclose(k, np.rint(k))):
        raise ValueError("External nucleus counts must be integers")
    if not set(out.original_diagnosis_apoe) <= {"ad apoe 33", "ad apoe 44", "nd apoe 33"}:
        raise ValueError("Original diagnosis/APOE metadata not sufficiently authenticated")
    out["fraction_recomputed"] = k / n
    return out


def bootstrap_donor_mean_difference(a: np.ndarray, b: np.ndarray,
                                    seed: int = SEED, nboot: int = 4000) -> tuple[float, float]:
    """Percentile CI over *donors*, not over pooled individual nuclei."""
    rng = np.random.default_rng(seed)
    idx_a = rng.integers(0, len(a), (nboot, len(a)))
    idx_b = rng.integers(0, len(b), (nboot, len(b)))
    draw = a[idx_a].mean(axis=1) - b[idx_b].mean(axis=1)
    return tuple(float(x) for x in np.quantile(draw, [.025, .975]))


def sensitivity(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    data = verify_donors(raw)
    rows = []
    for minimum in MIN_GATED_CELLS:
        eligible = data[data.n_original_gated_microglial_nuclei >= minimum]
        ad = eligible.loc[eligible.original_diagnosis_apoe.eq("ad apoe 33"),
                          "fraction_recomputed"].to_numpy(dtype=float)
        control = eligible.loc[eligible.original_diagnosis_apoe.eq("nd apoe 33"),
                               "fraction_recomputed"].to_numpy(dtype=float)
        if min(len(ad), len(control)) < 3:
            raise ValueError(f"Too few independent APOE3 original donors for n>={minimum}")
        lo, hi = bootstrap_donor_mean_difference(ad, control, seed=SEED + minimum)
        rows.append({"minimum_gated_nuclei": minimum, "n_AD_APOE3_donors": len(ad),
                     "n_control_APOE3_donors": len(control),
                     "AD_donor_mean_putative_M3_fraction": float(ad.mean()),
                     "control_donor_mean_putative_M3_fraction": float(control.mean()),
                     "AD_minus_control_donor_mean_fraction": float(ad.mean()-control.mean()),
                     "donor_bootstrap95CI_low": lo, "donor_bootstrap95CI_high": hi,
                     "p_Mann_Whitney_donor": float(stats.mannwhitneyu(ad, control).pvalue),
                     "biological_status": "EXPLORATORY_PUTATIVE; no external author M3 labels"})
    table = pd.DataFrame(rows)
    table["q_BH_across_four_nested_nucleus_thresholds"] = bh_adjust(
        table.p_Mann_Whitney_donor.to_numpy())
    original = data.loc[data.n_original_gated_microglial_nuclei >= 20]
    original = original[original.original_diagnosis_apoe.isin(["ad apoe 33", "nd apoe 33"])]
    influence = []
    for donor in original.donor:
        sub = original[original.donor != donor]
        ad = sub.loc[sub.original_diagnosis_apoe.eq("ad apoe 33"), "fraction_recomputed"]
        ct = sub.loc[sub.original_diagnosis_apoe.eq("nd apoe 33"), "fraction_recomputed"]
        influence.append({"removed_original_donor": donor,
                          "removed_group": original.set_index("donor").loc[donor, "original_diagnosis_apoe"],
                          "n_remaining_AD_APOE3": len(ad), "n_remaining_control_APOE3": len(ct),
                          "delta_remaining_donor_mean_fraction": float(ad.mean()-ct.mean()),
                          "p_Mann_Whitney_donor": float(stats.mannwhitneyu(ad, ct).pvalue)})
    influence = pd.DataFrame(influence)
    audit = {"source": "GSE254205 original external human donor predictions; fixed SEA-AD training-only classifier",
             "n_original_external_donors": len(data),
             "n_predeclared_minimum_gated_nuclei": list(MIN_GATED_CELLS),
             "primary_threshold_minimum_nuclei": 20,
             "primary_APOE3_AD_minus_control_delta": float(table.loc[table.minimum_gated_nuclei.eq(20),
                                                                    "AD_minus_control_donor_mean_fraction"].iloc[0]),
             "primary_APOE3_p": float(table.loc[table.minimum_gated_nuclei.eq(20),
                                             "p_Mann_Whitney_donor"].iloc[0]),
             "bootstrap_resampling_unit": "independent original human donor",
             "bootstrap_iterations": 4000, "random_seed": SEED,
             "source_classifier_frozen": True,
             "APOE4_AD_unmatched_controls": "excluded from case-control contrasts; genotype confounding prevents pooling",
             "negative_results_retained": True,
             "limitation": "No original author M3 labels; nested cell-count thresholds are correlated exploratory sensitivities"}
    return table, influence, audit


def main() -> None:
    transfer = json.loads((RES / "GSE254205_external_M3_transfer_audit.json").read_text())
    if not transfer.get("external_transfer_status", "").startswith("EXPLORATORY_PUTATIVE_SUBTYPE"):
        raise ValueError("Authentic external classifier did not pass source validation; no sensitivity inference")
    table, influence, audit = sensitivity(pd.read_csv(
        RES / "GSE254205_external_putative_M3_by_donor.csv", dtype={"donor": str}))
    recorded = transfer.get("independent_APOE3_AD_vs_control_p_exploratory")
    if recorded is None or abs(audit["primary_APOE3_p"] - float(recorded)) > 1e-10:
        raise ValueError("Primary donor analysis no longer reproduces original source transfer audit")
    table.to_csv(RES / "external_M3_donor_threshold_sensitivity.csv", index=False)
    influence.to_csv(RES / "external_M3_leave_one_donor_out.csv", index=False)
    (RES / "external_M3_robustness_provenance.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
