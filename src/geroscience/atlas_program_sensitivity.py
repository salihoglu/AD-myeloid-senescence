"""Prespecified exploratory checks on original Lee-atlas author-labelled states.

1. Remove GPNMB from the DAM19 score to assess direct marker leakage.
2. Compare source-defined AD cases and controls with donor-level pairing.

Neither check transfers SEA-AD M3 labels or verifies cellular senescence.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import h5py
import numpy as np
import pandas as pd
from scipy import stats

from geroscience.analysis import bh_adjust
from geroscience.sparse_h5ad import decode_h5ad_field


SOURCE_DISEASE_GROUPS = ("AD", "Control")
MIN_PAIRED_DONORS_PER_STRATUM = 15
MIN_CELLS_PER_DONOR_SUBTYPE = 5


def marker_exclusion_sets(sets: dict[str, set[str]]) -> dict[str, set[str]]:
    """Create literal gene sets without learning markers from this cohort."""
    required = ("DAM19_full", "DAM19_unique")
    if not all(k in sets for k in required):
        raise ValueError("Original DAM19 signatures absent")
    if not all("GPNMB" in sets[k] for k in required):
        raise ValueError("GPNMB is not in the declared original DAM19 sets")
    extras = {k + "_no_GPNMB": sets[k] - {"GPNMB"} for k in required}
    if any(not genes for genes in extras.values()):
        raise ValueError("Removing GPNMB left an empty DAM signature")
    return extras


def _parse_source_flag(value: object, source_column: str) -> bool:
    """Recognize *explicit* source booleans; unknown categories are not controls."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        if np.isfinite(value) and float(value) in (0.0, 1.0):
            return bool(value)
        raise ValueError(f"Unexpected numeric {source_column} value")
    token = str(value).strip().lower().replace("’", "'").replace("_", " ")
    if token in {"1", "true", "t", "yes", "y"}:
        return True
    if token in {"0", "false", "f", "no", "n"}:
        return False
    # Source AnnData categorical columns may encode a verified binary 0/1 flag
    # as text "0.0"/"1.0" rather than as Python numeric values. Do not infer
    # that missing, fractional, or other numeric labels mean a negative case.
    try:
        numeric = float(token)
    except ValueError:
        pass
    else:
        if np.isfinite(numeric) and numeric in (0.0, 1.0):
            return bool(numeric)
    if source_column == "AD":
        if token in {"ad", "alzheimer disease", "alzheimer's disease", "alzheimers disease"}:
            return True
        if token in {"non ad", "not ad"}:
            return False
    if source_column == "Control":
        if token in {"control", "healthy control", "unaffected control"}:
            return True
        if token in {"non control", "not control"}:
            return False
    raise ValueError(f"Unrecognized original {source_column} status: {str(value)[:80]}")


def _parse_nullable_source_flag(value: object, source_column: str) -> bool | None:
    """Preserve genuine source missingness, never silently map NaN to False."""
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return None
    if str(value).strip().lower() in {"", "nan", "na", "n/a", "none", "null"}:
        return None
    return _parse_source_flag(value, source_column)


def audit_donor_diagnoses(
    obs: h5py.Group, donor: np.ndarray, source_microglia: np.ndarray,
) -> tuple[dict[str, str], dict]:
    """Define pure source AD and normal controls with orthogonal annotations.

    The authentic PsychAD atlas includes AD flags with NaN values, while its
    published disease field explicitly contains Alzheimer disease and normal.
    Source disease is the primary case/control definition. The AD and Control
    flags must corroborate it; NaN is missing, *not* a negative flag. Other
    diseases, mixed diagnoses and conflicting donor records are excluded.
    """
    n = int(source_microglia.sum())
    audit = {"status": "ABSTAINED_DIAGNOSIS_UNVERIFIED",
             "source_fields": ["disease", "AD", "Control", "Source"],
             "n_microglial_cells": n, "explanation": ""}
    if any(field not in obs for field in ("disease", "AD", "Control")):
        audit["explanation"] = "Original disease/AD/Control crosscheck annotations absent"
        return {}, audit
    try:
        ad_values = decode_h5ad_field(obs, "AD")[source_microglia]
        control_values = decode_h5ad_field(obs, "Control")[source_microglia]
        disease_values = decode_h5ad_field(obs, "disease")[source_microglia].astype(str)
        if len(ad_values) != n or len(control_values) != n or len(disease_values) != n:
            raise ValueError("Diagnostic metadata/cell count mismatch")
        ad = [_parse_nullable_source_flag(x, "AD") for x in ad_values]
        ctrl = [_parse_nullable_source_flag(x, "Control") for x in control_values]
        if "Source" in obs:
            source = decode_h5ad_field(obs, "Source")[source_microglia]
        else:
            source = np.full(n, "NOT_PROVIDED", dtype=str)
        metadata = defaultdict(set)
        for d, a, c, clinical, src in zip(
                donor[source_microglia], ad, ctrl, disease_values, source, strict=True):
            metadata[str(d)].add((a, c, str(clinical).strip(), str(src)))
        status = {}
        exclusion_reasons = Counter()
        for d, values in metadata.items():
            if len(values) != 1:
                status[d] = "Other_or_unclassified"
                exclusion_reasons["conflicting_donor_metadata_or_source"] += 1
                continue
            a, c, clinical, _ = next(iter(values))
            if clinical == "Alzheimer disease" and a is True and c is False:
                status[d] = "AD"
            elif clinical == "normal" and c is True and a is not True:
                # The original AD flag can be truly missing for normal donors;
                # diagnosis=normal AND source Control=1 are independent proof.
                status[d] = "Control"
            else:
                status[d] = "Other_or_unclassified"
                exclusion_reasons["other_mixed_or_noncorroborating_diagnosis"] += 1
        if not status:
            raise ValueError("No original donor diagnosis records")
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        audit["explanation"] = str(exc)
        return {}, audit
    audit["status"] = "SOURCE_STRICT_DISEASE_CASE_CONTROL_AUDITED"
    audit["explanation"] = (
        "Pure Alzheimer disease (AD=1, Control=0) versus source normal "
        "(Control=1, AD not positive); missing AD flags are never converted to zero"
    )
    audit["n_excluded_source_donors_by_reason"] = dict(sorted(exclusion_reasons.items()))
    audit["n_source_donors_by_group"] = dict(sorted(Counter(status.values()).items()))
    return status, audit


def _gpnmb_name(frame: pd.DataFrame) -> str | None:
    if frame.duplicated(["source_original_donor", "source_author_subtype"]).any():
        raise ValueError("Duplicated original donor/subtype rows would distort paired statistics")
    hits = sorted(x for x in frame.source_author_subtype.unique() if "GPNMB" in x.upper())
    return hits[0] if len(hits) == 1 else None


def paired_donor_deltas(frame: pd.DataFrame, *, min_cells: int = MIN_CELLS_PER_DONOR_SUBTYPE) -> pd.DataFrame:
    """Exactly one within-donor target minus equally weighted other-subtype value."""
    name = _gpnmb_name(frame)
    if name is None:
        raise ValueError("Exactly one original author GPNMB-named subtype is required")
    t = frame.loc[frame.n_author_cells >= min_cells]
    reference = t.loc[t.source_author_subtype.eq(name)].set_index("source_original_donor")
    other = t.loc[~t.source_author_subtype.eq(name)]
    score_columns = [c for c in frame if c.startswith("mean_logCP10k_")]
    if not score_columns:
        raise ValueError("No original source-computed gene-program scores")
    other_mean = other.groupby("source_original_donor")[score_columns].mean()
    matching = reference.index.intersection(other_mean.index)
    differences = reference.loc[matching, score_columns] - other_mean.loc[matching, score_columns]
    differences.index.name = "source_original_donor"
    return differences.sort_index().reset_index()


def _mean_ci_95(values: np.ndarray) -> tuple[float, float, float]:
    mean = float(values.mean())
    halfwidth = float(stats.t.ppf(0.975, len(values)-1) * stats.sem(values))
    return mean, mean-halfwidth, mean+halfwidth


def marker_exclusion_sensitivity(frame: pd.DataFrame, coverage: dict[str, int]) -> pd.DataFrame:
    """Assess direct inclusion of GPNMB; retain overlap-free score as primary."""
    original = ("DAM19_unique", "DAM19_full")
    for name in original:
        if coverage.get(name, 0) - coverage.get(name + "_no_GPNMB", 0) != 1:
            return pd.DataFrame([{"status": "ABSTAINED_GPNMB_NOT_EXCLUDED_FROM_ASSAYED_SCORE",
                                  "reason": f"Cannot prove a measured GPNMB was removed from {name}"}])
    differences = paired_donor_deltas(frame)
    if len(differences) < 15:
        return pd.DataFrame([{"status": "ABSTAINED_TOO_FEW_PAIRED_ORIGINAL_DONORS",
                              "n_paired_original_donors": len(differences)}])
    rows = []
    for name in original:
        column = "mean_logCP10k_" + name + "_no_GPNMB"
        if column not in differences:
            raise ValueError("Original H5AD-derived marker-out score not computed: " + column)
        delta = differences[column].to_numpy(dtype=float)
        if not np.isfinite(delta).all():
            raise ValueError("Nonfinite original donor-level marker-out effect")
        avg, lo, hi = _mean_ci_95(delta)
        rows.append({"status": "EXPLORATORY_SOURCE_AUTHOR_MARKER_EXCLUSION",
                     "signature": name + "_no_GPNMB",
                     "n_paired_original_donors": len(delta),
                     "n_assayed_genes_in_score": coverage[column.removeprefix("mean_logCP10k_")],
                     "mean_GPNMB_subtype_minus_other_subtypes": avg,
                     "ci95_low": lo, "ci95_high": hi,
                     "n_positive_donors": int((delta > 0).sum()),
                     "p_wilcoxon_donor_paired": float(stats.wilcoxon(delta).pvalue) if np.any(delta) else 1.,
                     "interpretation_limit": "Removing GPNMB does not remove marker-defined clustering or establish independent identity"})
    output = pd.DataFrame(rows)
    output["q_BH_marker_exclusion_tests"] = bh_adjust(output.p_wilcoxon_donor_paired.to_numpy())
    return output


def diagnosis_stratified_reference(
    frame: pd.DataFrame, *, min_cells: int = MIN_CELLS_PER_DONOR_SUBTYPE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Within-AD/Control paired subtype contrasts and cross-group effect contrast.

    No cell-level test. Contrast of donor effects is unpaired between groups.
    """
    if "source_disease_group" not in frame:
        reason = "Original source donor disease grouping not available"
        abstention = pd.DataFrame([{"status": "ABSTAINED_DIAGNOSIS_UNVERIFIED", "reason": reason}])
        return abstention, abstention.copy()
    labels = frame.groupby("source_original_donor").source_disease_group.nunique()
    if (labels != 1).any():
        raise ValueError("A source donor has inconsistent diagnosis labels among author subtypes")
    group = frame.groupby("source_original_donor").source_disease_group.first()
    if not group.isin({"AD", "Control", "Other_or_unclassified", "UNRESOLVED"}).all():
        raise ValueError("Unverified disease label introduced into analysis")
    if group.eq("UNRESOLVED").any():
        abstention = pd.DataFrame([{"status": "ABSTAINED_DIAGNOSIS_UNVERIFIED",
                                   "reason": "Source AD/Control status unavailable or inconsistent"}])
        return abstention, abstention.copy()
    effects = paired_donor_deltas(frame, min_cells=min_cells).set_index("source_original_donor")
    if effects.empty:
        abstention = pd.DataFrame([{"status": "ABSTAINED_TOO_FEW_PAIRED_ORIGINAL_DONORS"}])
        return abstention, abstention.copy()
    effects["source_disease_group"] = group.reindex(effects.index)
    scores = [c for c in effects if c.startswith("mean_logCP10k_")]
    rows, interactions = [], []
    for col in scores:
        groups = {}
        for disease in SOURCE_DISEASE_GROUPS:
            vals = effects.loc[effects.source_disease_group.eq(disease), col].to_numpy(dtype=float)
            groups[disease] = vals
            row = {"signature": col.removeprefix("mean_logCP10k_"), "source_disease_group": disease,
                   "n_paired_original_donors": len(vals),
                   "status": "ABSTAINED_TOO_FEW_PAIRED_ORIGINAL_DONORS"}
            if len(vals) >= MIN_PAIRED_DONORS_PER_STRATUM and np.isfinite(vals).all():
                avg, lo, hi = _mean_ci_95(vals)
                row.update(status="EXPLORATORY_SOURCE_AD_CONTROL_WITHIN_GROUP",
                           mean_GPNMB_subtype_minus_other_subtypes=avg,
                           ci95_low=lo, ci95_high=hi,
                           p_wilcoxon_donor_paired=float(stats.wilcoxon(vals).pvalue) if np.any(vals) else 1.)
            rows.append(row)
        a, c = groups["AD"], groups["Control"]
        inter = {"signature": col.removeprefix("mean_logCP10k_"),
                 "n_AD_original_donors": len(a), "n_Control_original_donors": len(c),
                 "status": "ABSTAINED_TOO_FEW_PAIRED_ORIGINAL_DONORS"}
        if (len(a) >= MIN_PAIRED_DONORS_PER_STRATUM and len(c) >= MIN_PAIRED_DONORS_PER_STRATUM
                and np.isfinite(a).all() and np.isfinite(c).all()):
            # Welch correction: AD and Control donors are independent, not paired.
            va = float(np.var(a, ddof=1)/len(a))
            vc = float(np.var(c, ddof=1)/len(c))
            se = np.sqrt(va+vc)
            df = (va+vc)**2 / (va**2/(len(a)-1) + vc**2/(len(c)-1)) if se > 0 else np.inf
            diff = float(a.mean()-c.mean())
            half = float(stats.t.ppf(.975, df)*se) if se > 0 else 0.
            inter.update(status="EXPLORATORY_BETWEEN_SOURCE_DISEASE_GROUPS",
                         mean_AD_minus_Control_of_paired_subtype_effects=diff,
                         ci95_low=diff-half, ci95_high=diff+half,
                         p_welch_donor_independent=float(stats.ttest_ind(a, c, equal_var=False).pvalue)
                         if se > 0 else 1.,
                         p_mannwhitney_donor_independent=float(stats.mannwhitneyu(a, c).pvalue))
        interactions.append(inter)
    strata, between = pd.DataFrame(rows), pd.DataFrame(interactions)
    for table, p_name, q_name in (
        (strata, "p_wilcoxon_donor_paired", "q_BH_all_stratum_signature_tests"),
        (between, "p_welch_donor_independent", "q_BH_all_signature_interactions"),
    ):
        if p_name in table:
            valid = table[p_name].notna()
            table[q_name] = np.nan
            if valid.any():
                table.loc[valid, q_name] = bh_adjust(table.loc[valid, p_name].to_numpy())
    return strata, between


def diagnosis_execution_status(strata: pd.DataFrame, interaction: pd.DataFrame) -> str:
    """Avoid declaring the interaction complete when only one stratum passes."""
    if interaction.status.eq("EXPLORATORY_BETWEEN_SOURCE_DISEASE_GROUPS").any():
        return "EXPLORATORY_STRATIFIED_AND_INTERACTION_EXECUTED"
    if strata.status.eq("EXPLORATORY_SOURCE_AD_CONTROL_WITHIN_GROUP").any():
        return "PARTIAL_STRATIFIED_ONLY_INTERACTION_ABSTAINED"
    return str(strata.status.iloc[0])
