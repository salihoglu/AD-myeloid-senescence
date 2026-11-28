"""Donor-level source-author microglial subtype composition and provenance QC.

No individual-cell test, inferred age, state transfer, or disease causality is
permitted. An adjusted analysis is attempted only with source-supported,
donor-constant metadata and overlapping original acquisition sources.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import re

import h5py
import numpy as np
import pandas as pd
from scipy import stats

from geroscience.sparse_h5ad import decode_h5ad_field


DISEASE_GROUPS = ("AD", "Control")


def _source_label(value: object) -> str | None:
    label = str(value).strip()
    return None if label.lower() in {"", "na", "n/a", "nan", "none", "null", "unknown", "not reported"} else label


def source_donor_covariates(obs: h5py.Group, donor: np.ndarray,
                            microglia: np.ndarray) -> tuple[pd.DataFrame, dict]:
    """Read authentic cell-level metadata, retaining only donor-constant values."""
    fields = ("Source", "sex", "development_stage")
    available = {key: decode_h5ad_field(obs, key)[microglia].astype(str)
                 for key in fields if key in obs}
    micro_donors = donor[microglia].astype(str)
    if any(len(values) != len(micro_donors) for values in available.values()):
        raise ValueError("Original source covariate dimensions disagree")
    observed: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for i, name in enumerate(micro_donors):
        for key, values in available.items():
            observed[name][key].add(_source_label(values[i]))
    rows = []
    conflicts = Counter()
    for name in sorted(set(micro_donors)):
        row: dict[str, object] = {"source_original_donor": name}
        for field, output in (("Source", "source"), ("sex", "sex"),
                              ("development_stage", "age_source_label")):
            labels = observed[name].get(field, set())
            if len(labels) > 1:
                conflicts[field] += 1
            row[output] = next(iter(labels)) if len(labels) == 1 else None
        label = row["age_source_label"]
        match = (re.fullmatch(r"(\d{1,3})(?:\.0+)?[- ]year[- ]old(?: (?:human )?stage)?",
                              str(label), flags=re.IGNORECASE)
                 if label is not None else None)
        row["age_years"] = float(match.group(1)) if match and 0 <= int(match.group(1)) <= 120 else np.nan
        rows.append(row)
    table = pd.DataFrame(rows)
    audit = {"source_fields_present": sorted(available),
             "n_microglial_donors": len(table),
             "conflicting_donors_by_field": dict(sorted(conflicts.items())),
             "n_donors_with_parseable_explicit_age_years": int(table.age_years.notna().sum()),
             "age_parsing_rule": "literal explicit N-year-old source stage only; unknown age is missing",
             "sex_source_labels": dict(sorted(Counter(table.sex.fillna("MISSING")).items())),
             "source_labels": dict(sorted(Counter(table.source.fillna("MISSING")).items()))}
    return table, audit


def donor_state_composition(scores: pd.DataFrame, covariates: pd.DataFrame) -> pd.DataFrame:
    """One row per original donor; zero target cells remain legitimate zeros."""
    from geroscience.atlas_program_sensitivity import _gpnmb_name

    target = _gpnmb_name(scores)
    if target is None:
        raise ValueError("Exactly one authentic GPNMB author subtype required")
    if scores.duplicated(["source_original_donor", "source_author_subtype"]).any():
        raise ValueError("Repeated original donor/subtype counts")
    if (scores.n_author_cells <= 0).any() or not pd.api.types.is_integer_dtype(scores.n_author_cells):
        if not (np.isfinite(scores.n_author_cells).all() and
                (scores.n_author_cells > 0).all() and
                np.equal(scores.n_author_cells, np.floor(scores.n_author_cells)).all()):
            raise ValueError("Source subtype sizes are not positive integer counts")
    group = scores.groupby("source_original_donor").source_disease_group.nunique()
    if (group != 1).any():
        raise ValueError("Multiple diagnosis groups within one original donor")
    total = scores.groupby("source_original_donor", sort=True).n_author_cells.sum()
    target_cells = scores.loc[scores.source_author_subtype.eq(target)].set_index(
        "source_original_donor").n_author_cells.reindex(total.index, fill_value=0)
    groups = scores.groupby("source_original_donor").source_disease_group.first().reindex(total.index)
    outcome = pd.DataFrame({"source_original_donor": total.index,
                            "source_disease_group": groups.to_numpy(),
                            "n_source_microglial_cells": total.to_numpy(dtype=int),
                            "n_author_GPNMB_cells": target_cells.to_numpy(dtype=int)})
    outcome["fraction_author_GPNMB"] = (outcome.n_author_GPNMB_cells /
                                        outcome.n_source_microglial_cells)
    if covariates.source_original_donor.duplicated().any():
        raise ValueError("Duplicate source donor covariate rows")
    outcome = outcome.merge(covariates, how="left", on="source_original_donor", validate="one_to_one")
    return outcome


def _quantile_summary(data: pd.DataFrame, label: str) -> dict:
    values = data.loc[data.source_disease_group.eq(label), "fraction_author_GPNMB"].to_numpy(dtype=float)
    return {"group": label, "n_source_donors": len(values),
            "fraction_mean": float(values.mean()) if len(values) else np.nan,
            "fraction_median": float(np.median(values)) if len(values) else np.nan,
            "fraction_q25": float(np.quantile(values, .25)) if len(values) else np.nan,
            "fraction_q75": float(np.quantile(values, .75)) if len(values) else np.nan}


def composition_association(donors: pd.DataFrame, *, min_donors: int = 15,
                            min_source_per_group: int = 5) -> tuple[pd.DataFrame, dict]:
    """Descriptive donor test and cautious source-restricted HC3 regression.

    Adjusted estimand: equal-donor-weight ordinary least squares of the
    continuity-corrected logit proportion with HC3 donor-level uncertainty.
    Missing age/sex never silently gets imputed or reinterpreted.
    """
    import statsmodels.api as sm

    if donors.source_original_donor.duplicated().any():
        raise ValueError("Composition contains duplicate independent human donors")
    selected = donors.loc[donors.source_disease_group.isin(DISEASE_GROUPS)].copy()
    audits = {"n_all_original_donors": len(donors),
              "n_strictly_diagnosed": len(selected),
              "n_by_group": selected.source_disease_group.value_counts().to_dict(),
              "n_excluded_other_diagnoses": len(donors) - len(selected),
              "unit": "independent source donor, one unweighted fraction each",
              "denominator": "all original H5AD source-annotated microglial cells per donor",
              "target": "source author-defined GPNMB subtype, not SEA-AD M3",
              "age_covariate_cannot_be_inferred_from_missing_or_nonliteral_stage": True}
    rows = [{"analysis": "donor_summary", **_quantile_summary(selected, label)}
            for label in DISEASE_GROUPS]
    ad = selected.loc[selected.source_disease_group.eq("AD"), "fraction_author_GPNMB"].to_numpy()
    ct = selected.loc[selected.source_disease_group.eq("Control"), "fraction_author_GPNMB"].to_numpy()
    unadjusted = {"analysis": "AD_minus_Control_unadjusted", "status": "ABSTAINED_TOO_FEW_SOURCE_DONORS",
                  "n_AD_donors": len(ad), "n_Control_donors": len(ct)}
    if len(ad) >= min_donors and len(ct) >= min_donors:
        unadjusted.update(status="EXPLORATORY_UNADJUSTED_DONOR_COMPOSITION",
                          mean_fraction_AD_minus_Control=float(ad.mean() - ct.mean()),
                          p_mannwhitney_donor_independent=float(stats.mannwhitneyu(ad, ct).pvalue))
    rows.append(unadjusted)
    adjusted = {"analysis": "AD_minus_Control_source_adjusted_logit_fraction",
                "status": "ABSTAINED_UNVERIFIED_COVARIATES", "n_donors_adjusted": 0,
                "included_covariates": "", "reason": ""}
    if len(ad) < min_donors or len(ct) < min_donors:
        adjusted["reason"] = "Insufficient strictly diagnosed donor groups"
    elif "source" not in selected or selected.source.isna().all():
        adjusted["reason"] = "Original acquisition-source field unavailable"
    else:
        # Keep only original sources with independent donors from both groups.
        counts = pd.crosstab(selected.source, selected.source_disease_group)
        for label in DISEASE_GROUPS:
            if label not in counts:
                counts[label] = 0
        shared = counts.index[(counts.AD >= min_source_per_group) &
                              (counts.Control >= min_source_per_group)].tolist()
        data = selected.loc[selected.source.isin(shared)].copy()
        audits["n_shared_source_levels"] = len(shared)
        audits["shared_source_levels"] = shared
        audits["n_donors_on_shared_sources"] = len(data)
        sex = data.sex.astype(str).str.lower() if "sex" in data else pd.Series(dtype=str)
        if sex.isin({"male", "female"}).sum() >= max(30, int(.8 * len(data))):
            data["sex_normalized"] = sex.where(sex.isin({"male", "female"}))
            data = data.dropna(subset=["sex_normalized"])
            use_sex = True
        else:
            use_sex = False
        age = pd.to_numeric(data.age_years, errors="coerce") if "age_years" in data else pd.Series(dtype=float)
        use_age = bool(len(data) and age.notna().mean() >= .8)
        if use_age:
            data["age_years"] = age
            data = data.dropna(subset=["age_years"])
        if (len(shared) == 0 or len(data.loc[data.source_disease_group.eq("AD")]) < min_donors
                or len(data.loc[data.source_disease_group.eq("Control")]) < min_donors):
            adjusted["status"] = "ABSTAINED_INADEQUATE_SHARED_SOURCE_SUPPORT"
            adjusted["reason"] = "Fewer than minimum donors in mutually supported source strata"
        else:
            data["is_AD"] = data.source_disease_group.eq("AD").astype(int)
            design = data[["is_AD", "source"]].copy()
            categorical = ["source"]
            if use_sex:
                design["sex"] = data["sex_normalized"]
                categorical.append("sex")
            design = pd.get_dummies(design, columns=categorical, drop_first=True, dtype=float)
            if use_age:
                design["age_years"] = data.age_years.to_numpy(dtype=float)
            design = sm.add_constant(design, has_constant="add").astype(float)
            if (not np.isfinite(design.to_numpy()).all() or
                    np.linalg.matrix_rank(design.to_numpy()) != design.shape[1] or
                    len(data) <= design.shape[1] + 5):
                adjusted["status"] = "ABSTAINED_SOURCE_DESIGN_NONIDENTIFIABLE"
                adjusted["reason"] = "No full-rank adjusted original-source design"
            else:
                target = np.log((data.n_author_GPNMB_cells.to_numpy(dtype=float) + .5) /
                                (data.n_source_microglial_cells.to_numpy(dtype=float) -
                                 data.n_author_GPNMB_cells.to_numpy(dtype=float) + .5))
                if np.var(target) < 1e-15:
                    adjusted["status"] = "ABSTAINED_NO_OUTCOME_VARIATION"
                    adjusted["reason"] = "All original donors have effectively identical captured proportions"
                else:
                    fit = sm.OLS(target, design).fit(cov_type="HC3")
                    beta, se, pval = (float(fit.params["is_AD"]),
                                      float(fit.bse["is_AD"]), float(fit.pvalues["is_AD"]))
                    if not all(np.isfinite([beta, se, pval])):
                        adjusted["status"] = "ABSTAINED_NONFINITE_ADJUSTED_UNCERTAINTY"
                        adjusted["reason"] = "Donor-level HC3 variance not identifiable"
                    else:
                        included = ["source"] + (["sex"] if use_sex else []) + (["age_years"] if use_age else [])
                        adjusted.update(status="EXPLORATORY_SOURCE_ADJUSTED_HC3" if use_age and use_sex else
                                        "EXPLORATORY_PARTIAL_COVARIATE_ADJUSTMENT",
                                        n_donors_adjusted=len(data),
                                        n_AD_donors=int(data.is_AD.sum()), n_Control_donors=int((1-data.is_AD).sum()),
                                        included_covariates=",".join(included),
                                        coefficient_AD_logit_fraction=beta,
                                        ci95_low=beta - 1.96*se, ci95_high=beta + 1.96*se,
                                        p_HC3_donor_level=pval,
                                        reason=(", ".join(term for term, used in
                                                          (("age", use_age), ("sex", use_sex))
                                                          if not used) + " unavailable for adjustment")
                                        if not (use_age and use_sex) else "")
        audits["age_fully_available_in_source_restricted_model"] = use_age
        audits["sex_eligible_for_adjustment"] = use_sex
    rows.append(adjusted)
    audits["interpretation_limit"] = (
        "Exploratory donor composition; source and cell capture can confound differences. "
        "Cannot establish specific state prevalence, senescence, M3 identity, or causality.")
    return pd.DataFrame(rows), audits
