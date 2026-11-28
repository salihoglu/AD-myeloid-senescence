"""Source-donor-clustered conditional senescence / DAM / regional pathology.

All exposures and outcomes are authentic SEA-AD donor-region observations.
Models report association, NOT mediator effects or cellular senescence identity.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from geroscience.analysis import ROOT, bh_adjust

RES = ROOT / "results"
DAM = "DAM_activation_candidate_19_genes"
OUTCOMES = ("SenMayo", "Reactome_SASP", "Reactome_Cellular_Senescence",
            "Reactome_DNA_Damage_Senescence")


def model_spec(data: pd.DataFrame, outcome: str, model_name: str) -> tuple[str, list[str]]:
    """Single source of truth for the primary and diagnostic model designs."""
    nuisance = {
        "global_ADNC": "adnc_numeric + age + C(sex) + apoe_e4_dosage + C(region) + log_micro_nuclei",
        "local_within_between": ("tau_within + tau_between + amyloid_within + amyloid_between"
                                 " + age + C(sex) + apoe_e4_dosage + C(region) + log_micro_nuclei"),
    }
    if model_name not in nuisance:
        raise ValueError(f"Unknown prespecified pathology model: {model_name}")
    fields = [outcome, DAM, "donor", "age", "sex", "apoe_e4_dosage", "region",
              "log_micro_nuclei"]
    fields += (["adnc_numeric"] if model_name == "global_ADNC" else
               ["tau_within", "tau_between", "amyloid_within", "amyloid_between"])
    terms = nuisance[model_name]
    if "mito_M3_minus_other" in data:
        fields.append("mito_M3_minus_other")
        terms += " + mito_M3_minus_other"
    return f"Q('{outcome}') ~ Q('{DAM}') + " + terms, fields


def model_frame(data: pd.DataFrame, outcome: str, model_name: str) -> tuple[str, pd.DataFrame]:
    formula, fields = model_spec(data, outcome, model_name)
    frame = data.replace([np.inf, -np.inf], np.nan).dropna(subset=fields).copy()
    if frame.donor.nunique() < 40 or len(frame) < 120:
        raise ValueError("Insufficient original donor-region observations for conditional model")
    return formula, frame


def combine_original_sources(signatures: pd.DataFrame, clinical: pd.DataFrame,
                             pathology: pd.DataFrame, qc: pd.DataFrame) -> pd.DataFrame:
    required = {"unit", "donor", "region", "signature", "m3_minus_other_zscore"}
    if not required <= set(signatures):
        raise ValueError("Source M3-Other paired signature data schema changed")
    if signatures.duplicated(["unit", "signature"]).any():
        raise ValueError("Duplicate original donor-region signature profiles")
    wide = signatures.pivot(index="unit", columns="signature",
                            values="m3_minus_other_zscore").reset_index()
    ids = signatures[["unit", "donor", "region"]].drop_duplicates()
    if ids.unit.duplicated().any():
        raise ValueError("Source unit does not uniquely identify donor and region")
    data = wide.merge(ids, on="unit", validate="one_to_one")
    if clinical.duplicated(["donor", "region"]).any() or pathology.duplicated(["donor", "region"]).any():
        raise ValueError("Clinical/pathology many-to-many donor-region join refused")
    data = data.merge(clinical[["donor", "region", "age", "sex", "adnc_numeric",
                                "apoe_e4_dosage", "n_nuclei"]],
                      on=["donor", "region"], validate="one_to_one")
    # The between-donor pathology average must be computed on *all* valid
    # source-assayed donor regions, not only regions with abundant M3 nuclei.
    # Otherwise the mean is biased by cell-state-specific capture filtering.
    pathology = pathology.copy()
    for exposure, label in (("at8_percent", "tau"), ("abeta_percent", "amyloid")):
        pathology[f"{label}_between"] = pathology.groupby("donor")[exposure].transform("mean")
        pathology[f"{label}_within"] = pathology[exposure] - pathology[f"{label}_between"]
    data = data.merge(pathology[["donor", "region", "at8_percent", "abeta_percent",
                                 "tau_between", "tau_within", "amyloid_between", "amyloid_within"]],
                      on=["donor", "region"], validate="one_to_one")
    # Real donor-specific mitochondrial source QC; no unsupported ambient-RNA
    # correction is assumed from a single-nucleus filtered matrix.
    if qc.duplicated(["unit", "state_class"]).any():
        raise ValueError("Duplicate nucleus QC source IDs; fail closed")
    qwide = qc.pivot(index="unit", columns="state_class",
                     values="median_mito_fraction")
    if {"M3", "Other"} <= set(qwide):
        data = data.merge((qwide["M3"] - qwide["Other"])
                          .rename("mito_M3_minus_other").reset_index(),
                          on="unit", validate="one_to_one", how="left")
    data["log_micro_nuclei"] = np.log1p(data.n_nuclei)
    return data


def conditional_models(data: pd.DataFrame) -> pd.DataFrame:
    models = ("global_ADNC", "local_within_between")
    outputs = []
    for outcome in OUTCOMES:
        if outcome not in data or DAM not in data:
            raise ValueError("Original DAM and senescence signatures missing")
        for model_name in models:
            formula, frame = model_frame(data, outcome, model_name)
            fit = smf.ols(formula, data=frame).fit(
                cov_type="cluster", cov_kwds={"groups": frame["donor"]})
            primary = [f"Q('{DAM}')"]
            primary += (["adnc_numeric"] if model_name == "global_ADNC" else
                        ["tau_within", "tau_between", "amyloid_within", "amyloid_between"])
            for term in primary:
                lo, hi = fit.conf_int().loc[term]
                outputs.append({"outcome": outcome, "model": model_name, "predictor": term,
                                "n_donors": frame.donor.nunique(), "n_donor_regions": len(frame),
                                "beta": float(fit.params[term]), "ci_low": float(lo),
                                "ci_high": float(hi), "p_cluster_donor": float(fit.pvalues[term]),
                                "design_condition_number": float(fit.condition_number),
                                "unit": "original donor-region; SE clustered by original donor"})
    result = pd.DataFrame(outputs)
    for _, group in result.groupby(["model", "predictor"], sort=False):
        result.loc[group.index, "q_BH_within_predictor_family"] = bh_adjust(
            group.p_cluster_donor.to_numpy())
    return result


def main() -> None:
    signatures = pd.read_csv(RES / "M3_vs_other_paired_senescence_signatures.csv")
    clinical = pd.read_csv(RES / "seaad_micro_donor_region_metadata.csv")
    pathology = pd.read_csv(RES / "regional_pathology_exact_join.csv")
    qc = pd.read_csv(RES / "seaad_M3_nucleus_QC_by_donor_region.csv")
    data = combine_original_sources(signatures, clinical, pathology, qc)
    result = conditional_models(data)
    result.to_csv(RES / "M3_DAM_senescence_pathology_conditional.csv", index=False)
    audit = {"source": "SEA-AD original RNA and matched quantitative regional pathology",
             "source_unique_donors": data.donor.nunique(),
             "source_paired_donor_regions": len(data), "comparison": "M3 minus other Micro-PVM",
             "model": "donor-clustered OLS; within/between pathology and age/sex/APOE/region/capture QC",
             "between_donor_definition": "Mean source regional pathology across all original measured regions per donor, calculated before filtering on RNA cell-state abundance",
             "multiple_testing": "BH separately within each declared exploratory predictor family",
             "caveat": "observational conditional association; not causal mediation, no ambient RNA removal"}
    (RES / "M3_conditional_provenance.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
