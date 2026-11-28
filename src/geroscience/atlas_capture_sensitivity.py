"""Author-state cell-capture thresholds as source-donor selection sensitivity.

Thresholds alter which donors contribute; they are correlated exploratory
analyses, never independent biological replications or a phenotype definition.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from geroscience.analysis import bh_adjust
from geroscience.atlas_program_sensitivity import (
    _gpnmb_name, diagnosis_stratified_reference, paired_donor_deltas,
)


CAPTURE_THRESHOLDS = (1, 3, 5, 10, 20, 50)


def capture_threshold_sensitivity(
    scores: pd.DataFrame,
    thresholds: tuple[int, ...] = CAPTURE_THRESHOLDS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute complete donor inclusion and thresholded disease interactions."""
    if (not thresholds or any(not isinstance(n, int) or n < 1 for n in thresholds)
            or sorted(set(thresholds)) != list(thresholds)):
        raise ValueError("Capture thresholds must be unique, increasing positive integers")
    target = _gpnmb_name(scores)
    if target is None:
        raise ValueError("Author-defined source GPNMB state ambiguous")
    group = scores.groupby("source_original_donor").source_disease_group.first()
    if (scores.groupby("source_original_donor").source_disease_group.nunique() != 1).any():
        raise ValueError("Conflicting source original donor diagnoses")
    if group.eq("UNRESOLVED").any():
        raise ValueError("Cannot test source disease interactions with unresolved diagnoses")
    diagnoses = group.value_counts().to_dict()
    inclusion, strata_results, interactions = [], [], []
    for threshold in thresholds:
        deltas = paired_donor_deltas(scores, min_cells=threshold)
        eligible = set(deltas.source_original_donor)
        target_cells = scores.loc[scores.source_author_subtype.eq(target)]
        for disease in ("AD", "Control"):
            donors = group.index[group.eq(disease)]
            passed = sum(d in eligible for d in donors)
            observed_target = target_cells.loc[
                target_cells.source_original_donor.isin(donors), "n_author_cells"
            ]
            inclusion.append({
                "min_cells_per_author_subtype": threshold,
                "source_disease_group": disease,
                "n_strict_source_donors": int(len(donors)),
                "n_original_donors_with_target_subtype": int(len(observed_target)),
                "n_eligible_donors_with_target_and_comparator": passed,
                "fraction_eligible": float(passed / len(donors)) if len(donors) else np.nan,
                "n_original_donors_below_threshold_or_without_comparator": int(len(donors) - passed),
                "total_source_donors_all_diagnoses": len(group),
                "n_strict_ad_control_donors": diagnoses.get("AD", 0) + diagnoses.get("Control", 0),
            })
        strata, inter = diagnosis_stratified_reference(scores, min_cells=threshold)
        strata = strata.assign(min_cells_per_author_subtype=threshold)
        inter = inter.assign(min_cells_per_author_subtype=threshold)
        strata_results.append(strata)
        interactions.append(inter)
    eligible_table = pd.DataFrame(inclusion)
    within = pd.concat(strata_results, ignore_index=True)
    between = pd.concat(interactions, ignore_index=True)
    # Distinct per-threshold tests were already BH controlled independently.
    # Add a conservative joint BH family across *all* signatures/thresholds.
    for table, p_col, q_col in (
        (within, "p_wilcoxon_donor_paired", "q_BH_all_thresholds_and_strata"),
        (between, "p_welch_donor_independent", "q_BH_all_thresholds_and_interactions"),
    ):
        table[q_col] = np.nan
        if p_col in table:
            mask = table[p_col].notna()
            if mask.any():
                table.loc[mask, q_col] = bh_adjust(table.loc[mask, p_col].to_numpy(float))
    eligible_table["interpretation_limit"] = (
        "Eligibility is source-cell-capture-dependent; fractions are not disease prevalence estimates")
    within["interpretation_limit"] = "Original donor-paired score contrast; subgroup selection varies by threshold"
    between["interpretation_limit"] = "Independent-donor disease effect; correlated exploratory thresholds"
    return eligible_table, within, between
