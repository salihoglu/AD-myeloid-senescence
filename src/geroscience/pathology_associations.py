"""Within-/between-donor SEA-AD pathology and compositional state analyses.

All source pathology observations are grey-matter regional measurements.
Repeated donor-region RNA libraries NEVER constitute independent donors.
Negative-binomial/ambient removal is intentionally not asserted here.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from geroscience.analysis import ROOT, bh_adjust

QNP = ROOT / "data/external/sea-ad-quantitative-neuropathology-063026.xlsx"
CPS = ROOT / "data/external/sea-ad_global_and_local_cps_050126.xlsx"
M3 = "Micro-PVM_3-SEAAD"
REFERENCE = "Micro-PVM_2"


def pathology_table() -> pd.DataFrame:
    original = pd.read_excel(QNP, sheet_name="Travaglini 2026 (multi-region)")
    if not set(original["analysis region"].dropna()) <= {"Grey matter"}:
        raise ValueError("Quantitative pathology needs curated grey matter measurements")
    names = {"Donor ID": "donor", "brain region": "region",
             "percent AT8 positive area": "at8_percent",
             "percent 6e10 positive area": "abeta_percent",
             "percent of 6e10 positive objects colocalized with Iba1 positive objects": "microglia_amyloid_colocalization_percent",
             "percent Iba1 positive area": "iba1_percent"}
    original = original.rename(columns=names)
    original = original.loc[:, [c for c in names.values() if c in original]].copy()
    if original.duplicated(["donor", "region"]).any():
        raise ValueError("Source regional pathology contains duplicate donor/region keys")
    stage = pd.read_excel(CPS, sheet_name="Travaglini 2026").rename(
        columns={"Donor ID": "donor", "Brain Region": "region"})
    if stage.duplicated(["donor", "region"]).any():
        raise ValueError("Original continuous CPS contains duplicate donor/region keys")
    out = original.merge(stage, on=["donor", "region"], how="outer", validate="one_to_one")
    for field in ("at8_percent", "abeta_percent"):
        out[field] = pd.to_numeric(out[field], errors="coerce")
        if (out[field].dropna() < 0).any():
            raise ValueError(f"Negative source neuropathology percent: {field}")
    if out.donor.nunique() != 84 or out.region.nunique() < 9:
        raise ValueError("Original June-2026 SEA-AD pathology cohort unexpectedly changed")
    return out


def joined_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    clinical = pd.read_csv(ROOT / "results/seaad_micro_donor_region_metadata.csv")
    if clinical.duplicated(["donor", "region"]).any() or clinical.donor.nunique() != 84:
        raise ValueError("multiregion analysis RNA donor-region keys unvalidated")
    pathology = pathology_table()
    merged = clinical.merge(pathology, on=["donor", "region"], how="left",
                            validate="one_to_one", indicator="pathology_join")
    if merged.pathology_join.eq("both").sum() < 300:
        raise ValueError("Too few exact SEA-AD RNA/pathology donor-region matches")
    scores = pd.read_csv(ROOT / "results/seaad_donor_region_signature_scores.csv")
    # analysis exported identical scores once for each of two clinical endpoints.
    # Accept only exactly concordant duplicate source-derived scores.
    grouped = scores.groupby(["donor", "region", "signature"], observed=True).score
    if (grouped.max() - grouped.min()).max() > 1e-10:
        raise ValueError("multiregion analysis signature duplicates disagree across endpoint runs")
    scores = scores.drop_duplicates(["donor", "region", "signature"])
    scored = scores.pivot(index=["donor", "region"], columns="signature", values="score").reset_index()
    if scored.duplicated(["donor", "region"]).any():
        raise ValueError("RNA signature scores have duplicate clinical keys")
    merged = merged.merge(scored, on=["donor", "region"], how="left", validate="one_to_one")
    if "SenMayo" not in merged or merged.SenMayo.isna().any():
        raise ValueError("Missing original genuine SEA-AD SenMayo scores")
    composition = pd.read_csv(ROOT / "results/seaad_immune_captured_subtype_counts.csv")
    subtype_cols = sorted(c for c in composition if c.startswith("Micro-PVM"))
    if REFERENCE not in subtype_cols or M3 not in subtype_cols or len(subtype_cols) != 6:
        raise ValueError("Source Micro-PVM subtypes unexpectedly changed")
    if composition.duplicated(["donor", "region"]).any():
        raise ValueError("Source captured nuclei counts duplicate donor/region keys")
    composition = merged.merge(composition, on=["donor", "region"], how="inner", validate="one_to_one")
    if len(composition) != len(clinical):
        raise ValueError("Original donor-region composition lost libraries")
    composition["n_micro"] = composition[subtype_cols].sum(axis=1)
    if not np.array_equal(composition.n_micro.to_numpy(), composition.n_nuclei.to_numpy()):
        raise ValueError("Captured microglial subtype sum does not match original RNA metadata")
    return merged, composition, pathology


def decompose_within_between(frame: pd.DataFrame, field: str) -> pd.DataFrame:
    """Mundlak decomposition; only donors with 2+ measured regions enter fit."""
    copy = frame.copy()
    measurement = np.log1p(pd.to_numeric(copy[field], errors="coerce"))
    copy[f"{field}_transformed"] = measurement
    valid = copy.loc[measurement.notna()].copy()
    valid = valid.loc[valid.groupby("donor").donor.transform("size") >= 2].copy()
    value = valid[f"{field}_transformed"]
    valid[f"{field}_between"] = value.groupby(valid.donor).transform("mean")
    valid[f"{field}_within"] = value - valid[f"{field}_between"]
    return valid


def add_mundlak(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.dropna(subset=["at8_percent", "abeta_percent", "age", "sex",
                                  "apoe_e4_dosage"]).copy()
    result = result.loc[result.groupby("donor").donor.transform("size") >= 2].copy()
    for source, name in [("at8_percent", "tau"), ("abeta_percent", "amyloid")]:
        transformed = np.log1p(result[source].to_numpy(dtype=float))
        by_donor = pd.Series(transformed, index=result.index).groupby(result.donor).transform("mean")
        result[f"{name}_within"] = transformed - by_donor.to_numpy()
        result[f"{name}_between"] = by_donor.to_numpy()
    return result


def clustered_fit(frame: pd.DataFrame, response: str, formula_rhs: str,
                  mixed: bool = False) -> list[dict]:
    formula = f"{response} ~ {formula_rhs}"
    if frame.donor.nunique() < 25:
        raise ValueError("Insufficient independent donors for regional association")
    model = smf.gee(formula, groups="donor", data=frame,
                    cov_struct=sm.cov_struct.Exchangeable(), family=sm.families.Gaussian())
    result = model.fit(maxiter=500)
    terms = ["tau_within", "tau_between", "amyloid_within", "amyloid_between"]
    out = []
    for name in terms:
        low, high = result.conf_int().loc[name]
        out.append({"outcome": response, "predictor": name,
                    "model": "Gaussian GEE, exchangeable donor correlation, sandwich SE",
                    "n_donors": frame.donor.nunique(), "n_donor_region": len(frame),
                    "beta": result.params[name], "se": result.bse[name],
                    "ci_low": low, "ci_high": high, "p": result.pvalues[name],
                    "converged": True})
    if mixed:
        # Exact random-intercept sensitivity. A singular random-effect variance
        # must be reported as non-estimable, never silently replaced by OLS.
        for optim in ("lbfgs", "powell"):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fit = smf.mixedlm(formula, frame, groups=frame.donor).fit(
                        reml=False, method=optim, maxiter=350, disp=False)
                if not fit.converged or not np.isfinite(fit.params[terms]).all():
                    continue
                for name in terms:
                    low, high = fit.conf_int().loc[name]
                    out.append({"outcome": response, "predictor": name,
                                "model": f"donor random-intercept MixedLM ML ({optim})",
                                "n_donors": frame.donor.nunique(), "n_donor_region": len(frame),
                                "beta": fit.params[name], "se": fit.bse[name],
                                "ci_low": low, "ci_high": high, "p": fit.pvalues[name],
                                "converged": bool(fit.converged)})
                break
            except (ValueError, np.linalg.LinAlgError, IndexError):
                continue
        else:
            out.append({"outcome": response, "predictor": "random_intercept",
                        "model": "donor random-intercept MixedLM ML",
                        "n_donors": frame.donor.nunique(), "n_donor_region": len(frame),
                        "converged": False, "status": "non_estimable_singular"})
    return out


def run() -> None:
    outdir = ROOT / "results"
    reportdir = ROOT / "reports"
    outdir.mkdir(exist_ok=True)
    reportdir.mkdir(exist_ok=True)
    clinical, comp, full = joined_data()
    source_cols = ["donor", "region", "at8_percent", "abeta_percent", "CPS_Local",
                   "CPS_Local_ABeta", "CPS_Local_pTau", "microglia_amyloid_colocalization_percent",
                   "iba1_percent"]
    clinical[[c for c in source_cols if c in clinical]].to_csv(
        outdir / "regional_pathology_exact_join.csv", index=False)
    names = sorted(c for c in comp if c.startswith("Micro-PVM"))
    for name in names:
        comp[f"alr_{names.index(name)}"] = np.log(
            (comp[name].to_numpy(dtype=float) + .5) /
            (comp[REFERENCE].to_numpy(dtype=float) + .5))
    comp["microPVM3_logit"] = np.log((comp[M3] + .5) / (comp.n_micro - comp[M3] + .5))
    comp["mtg_source_multimodal"] = (comp.method == "10xMulti").astype(float)
    measured = add_mundlak(comp)
    if measured.donor.nunique() != 84 or measured.region.nunique() < 8:
        raise ValueError("Unacceptable QNP RNA joining; verify neuropathology release")
    measured.to_csv(outdir / "regional_model_observations.csv.gz", index=False,
                    compression="gzip")
    rhs = "tau_within + tau_between + amyloid_within + amyloid_between + C(region) + age + C(sex) + apoe_e4_dosage"
    associations = []
    for outcome in ["SenMayo", "Reactome_Innate_Immune", "microPVM3_logit"]:
        associations.extend(clustered_fit(measured, outcome, rhs, mixed=True))
    paths = pd.DataFrame(associations)
    mask = paths.model.str.startswith("Gaussian GEE") & paths.p.notna()
    paths.loc[mask, "q_gee_12_tests"] = bh_adjust(paths.loc[mask, "p"].to_numpy())
    paths.to_csv(outdir / "regional_pathology_mundlak_mixed_gee.csv", index=False)

    # Composition-corrected log-ratio models: all subtypes share ONE RNA capture
    # denominator. Micro-PVM_2 is an explicitly documented stable reference.
    analyses = []
    for name in names:
        if name == REFERENCE:
            continue
        response = f"alr_{names.index(name)}"
        for design, data, model_rhs in [
            ("global_ADNC", comp, "adnc_numeric + C(region) + age + C(sex) + apoe_e4_dosage"),
            ("local_tau_amyloid", measured, rhs),
        ]:
            fit = smf.gee(f"{response} ~ {model_rhs}", groups="donor", data=data,
                          cov_struct=sm.cov_struct.Exchangeable(),
                          family=sm.families.Gaussian()).fit(maxiter=500)
            for term in (["adnc_numeric"] if design == "global_ADNC" else ["tau_within", "amyloid_within"]):
                lo, hi = fit.conf_int().loc[term]
                analyses.append({"supertype": name, "denominator_reference": REFERENCE,
                                 "model": design, "predictor": term,
                                 "n_donor_region": len(data), "n_donors": data.donor.nunique(),
                                 "beta_log_ratio": fit.params[term], "ci_low": lo, "ci_high": hi,
                                 "p": fit.pvalues[term],
                                 "interpretation": "relative captured-nuclei composition, not absolute tissue abundance"})
    model_table = pd.DataFrame(analyses)
    model_table["q_family_15"] = bh_adjust(model_table.p.to_numpy())
    model_table.to_csv(outdir / "microPVM_compositional_alr_donor_clustered.csv", index=False)

    # Donor-level co-occurrence with source Iba1 plaque morphology (not a
    # spatial transcriptomics assay, no single-cell plaque colocalization).
    coloc = []
    for metric in ("microglia_amyloid_colocalization_percent", "iba1_percent"):
        if metric not in measured:
            continue
        frame = measured.loc[np.isfinite(pd.to_numeric(measured[metric], errors="coerce"))].copy()
        if len(frame) < 80:
            continue
        frame["qnp_morphology"] = np.log1p(frame[metric].astype(float))
        fit = smf.gee("microPVM3_logit ~ qnp_morphology + C(region) + age + C(sex)",
                      data=frame, groups="donor", cov_struct=sm.cov_struct.Exchangeable(),
                      family=sm.families.Gaussian()).fit()
        lo, hi = fit.conf_int().loc["qnp_morphology"]
        coloc.append({"measure": metric, "n_donors": frame.donor.nunique(),
                      "n_region": len(frame), "beta": fit.params["qnp_morphology"],
                      "ci_low": lo, "ci_high": hi, "p": fit.pvalues["qnp_morphology"]})
    pd.DataFrame(coloc).to_csv(outdir / "iba1_plaque_regional_ecological_links.csv", index=False)

    plot = paths.loc[mask & paths.outcome.eq("microPVM3_logit")].copy()
    f, ax = plt.subplots(figsize=(8.2, 4.7))
    xx = range(len(plot))
    ax.errorbar(plot.beta, list(xx), xerr=[plot.beta-plot.ci_low, plot.ci_high-plot.beta],
                fmt="o", color="#2b6c75", capsize=3)
    ax.axvline(0, linestyle="--", color="#983c51")
    ax.set(yticks=list(xx), yticklabels=plot.predictor.tolist(),
           xlabel="log-ratio/logit coefficient; GEE donor-clustered 95% CI",
           title="SEA-AD: Micro-PVM_3 local vs between-donor pathology")
    f.tight_layout()
    for extension in ("png", "pdf", "tiff"):
        f.savefig(ROOT / "figures" / f"Fig15_Local_tau_amyloid_microPVM3.{extension}",
                  dpi=250 if extension != "pdf" else None)
    plt.close(f)
    details = {"original_donors": int(comp.donor.nunique()),
               "original_donor_regions": int(len(comp)),
               "matched_quantitative_pathology_regions": int(clinical.at8_percent.notna().sum()),
               "modeled_donors": int(measured.donor.nunique()),
               "modeled_donor_regions": int(len(measured)),
               "regional_pseudoprogression_source_rows": len(full),
               "has_LEC_2026_pathology": bool("LEC" in full.region.unique()),
               "composition_reference": REFERENCE,
               "random_intercept_converged": int(((paths.model.str.contains("MixedLM")) & paths.converged.fillna(False)).sum()),
               "model_limitations": ["Cross-sectional observational associations",
                                     "QNP stains from neighboring material, not same nuclei",
                                     "Captured nuclei composition is not absolute tissue density",
                                     "Repeated brain regions share original donors"]}
    (outdir / "pathology_quality_audit.json").write_text(json.dumps(details, indent=2) + "\n")
    (reportdir / "pathology.md").write_text(
        "# Real regional neuropathology and compositional sensitivity\n\n"
        f"SEA-AD: {len(measured)} matched donor-region observations from "
        f"{measured.donor.nunique()} distinct donors (NOT independent regional subjects). "
        "Percent AT8 and 6E10 regional immunohistochemistry was log1p transformed "
        "and decomposed into donor mean and regional deviation. Random-intercept MixedLM "
        "and donor-clustered sandwich-GEE are both reported. All 12 GEE pathology "
        "coefficients share one BH multiplicity family.\n\n"
        "Micro-PVM compositional effects use additive log-ratios to the source-defined "
        f"{REFERENCE} reference; subtype capture fractions do not measure true histological "
        "abundance. IBA1-plaque imaging is *ecological, matched donor/region evidence*, "
        "not MERFISH or direct colocalization of Micro-PVM_3 with plaques. "
        "No SEA-AD LEC quantitative histopathology records are available in this release.\n")
    print(f"source-discovery analysis pathology: {len(measured)} donor-region units, "
          f"{measured.donor.nunique()} independent donors; "
          f"{len(model_table)} compositional contrasts")


if __name__ == "__main__":
    run()
