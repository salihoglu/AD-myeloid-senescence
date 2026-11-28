"""Scientific, original-source output gates for disjoint-program analysis improvements."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
REQUIRED = (
    "results/disjoint_geneset_coverage.csv",
    "results/disjoint_donor_scores.csv",
    "results/disjoint_donor_tests.csv",
    "results/disjoint_DAM_adjusted_hc3.csv",
    "results/disjoint_provenance.json",
    "results/original_subtype_specificity_donor_paired.csv",
    "results/original_subtype_geneset_coverage.csv",
    "results/original_subtype_provenance.json",
    "results/new_dataset_suitability_registry.csv",
    "results/new_dataset_suitability_summary.json",
    "results/submission_claim_gates.json",
    "results/senmayo_gene_filter_membership.csv",
    "results/senmayo_filter_matched_donor_scores.csv",
    "results/senmayo_filter_sensitivity_summary.csv",
    "results/senmayo_filter_sensitivity_provenance.json",
    "results/senmayo_enrichment_estimand_audit.json",
    "reports/senmayo_methods_discussion.md",
    "reports/SCIENTIFIC_STATUS.md",
    "figures/Fig32_disjoint_SenMayo_DAM_donor_effects.pdf",
)


def csv_text_equal(expected: pd.Series, observed: pd.Series) -> bool:
    """Compare text after a pandas CSV round trip.

    An empty string written with ``DataFrame.to_csv`` is read back as an
    NA value by default. This is equivalent only to an originally blank
    field; non-empty provenance labels and scientific statuses must match.
    """
    if len(expected) != len(observed):
        return False
    return np.array_equal(
        expected.astype("string").fillna("").to_numpy(dtype=str),
        observed.astype("string").fillna("").to_numpy(dtype=str),
    )


def validate_external_atlas_sensitivities() -> None:
    """When an atlas receipt exists, verify all new donor-level result tables.

    This does not re-authenticate the multi-GB H5AD; that is performed by the
    original download registry and source count scanner on initial execution.
    """
    from geroscience.atlas_program_sensitivity import (
        diagnosis_stratified_reference, marker_exclusion_sensitivity,
        paired_donor_deltas,
    )
    from geroscience.atlas_composition import donor_state_composition, composition_association
    from geroscience.atlas_capture_sensitivity import capture_threshold_sensitivity
    from geroscience.atlas_source_robustness import source_stratified_composition
    for tier in ("frozen", "fresh"):
        provenance = RES / f"atlas_{tier}_provenance.json"
        if not provenance.is_file():
            continue  # External multi-GB atlas is opt-in.
        prefix = f"atlas_{tier}_"
        names = {"scores": "original_donor_subtype_scores.csv",
                 "marker": "GPNMB_marker_exclusion.csv",
                 "strata": "GPNMB_AD_Control_stratified.csv",
                 "interaction": "GPNMB_AD_Control_interaction.csv"}
        missing = [prefix + v for v in names.values() if not (RES / (prefix + v)).is_file()]
        if missing:
            raise ValueError("Atlas receipt exists but required updated sensitivity results absent: "
                             + ", ".join(missing))
        audit = json.loads(provenance.read_text())
        data = pd.read_csv(RES / (prefix + names["scores"]))
        if (data.duplicated(["source_original_donor", "source_author_subtype"]).any()
                or data.n_author_cells.sum() != audit["n_source_microglial_cells"]
                or data.source_original_donor.nunique() != audit["n_source_microglial_donors"]):
            raise ValueError("Atlas original donor/subtype receipt does not reconcile")
        if len(paired_donor_deltas(data)) < 15:
            raise ValueError("Fewer than 15 verifiable source GPNMB-subtype matched donors")
        expected_marker = marker_exclusion_sensitivity(data, audit["measured_genes_in_signatures"])
        expected_strata, expected_interaction = diagnosis_stratified_reference(data)
        for name, expected in (("marker", expected_marker), ("strata", expected_strata),
                               ("interaction", expected_interaction)):
            observed = pd.read_csv(RES / (prefix + names[name]))
            if list(expected.columns) != list(observed.columns) or len(expected) != len(observed):
                raise ValueError(f"Atlas {tier} {name} results have wrong schema or donor grid")
            for col in expected:
                if pd.api.types.is_numeric_dtype(expected[col]):
                    if not np.allclose(expected[col].to_numpy(dtype=float),
                                       observed[col].to_numpy(dtype=float),
                                       rtol=0, atol=1e-10, equal_nan=True):
                        raise ValueError(f"Atlas {tier} {name} numeric donor results altered: {col}")
                elif not csv_text_equal(expected[col], observed[col]):
                    raise ValueError(f"Atlas {tier} {name} source labels/status altered: {col}")
        diagnosis = audit.get("source_AD_Control_diagnosis_audit", {})
        if diagnosis.get("status") == "SOURCE_STRICT_DISEASE_CASE_CONTROL_AUDITED":
            counts = dict(data.drop_duplicates("source_original_donor").source_disease_group.value_counts())
            if counts != diagnosis.get("n_source_donors_by_group", {}):
                raise ValueError("Source AD/Control donor diagnosis audit disagrees with score table")
        elif not expected_strata.status.eq("ABSTAINED_DIAGNOSIS_UNVERIFIED").all():
            raise ValueError("Unverified AD/Control metadata incorrectly treated as validated")
        new_outputs = {
            "composition": RES / f"atlas_{tier}_donor_composition.csv",
            "association": RES / f"atlas_{tier}_composition_association.csv",
            "source_robustness": RES / f"atlas_{tier}_source_stratified_composition.csv",
            "eligibility": RES / f"atlas_{tier}_capture_threshold_eligibility.csv",
            "threshold_stratified": RES / f"atlas_{tier}_capture_threshold_stratified.csv",
            "threshold_interaction": RES / f"atlas_{tier}_capture_threshold_interaction.csv",
        }
        missing = [name for name, path in new_outputs.items() if not path.is_file()]
        if missing:
            raise ValueError("Source donor composition/capture sensitivity not executed: " + ", ".join(missing))
        observed_comp = pd.read_csv(new_outputs["composition"], dtype={"source_original_donor": str})
        cov_cols = ["source_original_donor", "source", "sex", "age_source_label", "age_years"]
        expected_comp = donor_state_composition(data, observed_comp[cov_cols])
        expected_association, _ = composition_association(expected_comp)
        expected_source_robustness = source_stratified_composition(expected_comp)
        expected_eligibility, expected_threshold_strata, expected_threshold_between = (
            capture_threshold_sensitivity(data))
        for name, expected in (
            ("composition", expected_comp),
            ("association", expected_association),
            ("source_robustness", expected_source_robustness),
            ("eligibility", expected_eligibility),
            ("threshold_stratified", expected_threshold_strata),
            ("threshold_interaction", expected_threshold_between),
        ):
            observed = pd.read_csv(new_outputs[name], dtype={"source_original_donor": str})
            if list(expected.columns) != list(observed.columns) or len(expected) != len(observed):
                raise ValueError(f"Atlas {tier} {name} donor result structure mismatch")
            for col in expected:
                if pd.api.types.is_numeric_dtype(expected[col]):
                    if not np.allclose(pd.to_numeric(expected[col], errors="coerce"),
                                       pd.to_numeric(observed[col], errors="coerce"),
                                       rtol=0, atol=1e-9, equal_nan=True):
                        raise ValueError(f"Atlas {tier} {name} numeric values changed: {col}")
                elif not csv_text_equal(expected[col], observed[col]):
                    raise ValueError(f"Atlas {tier} {name} text labels changed: {col}")
        if not audit.get("source_composition_covariate_audit") or (
                audit.get("source_cell_capture_threshold_sensitivity") != "EXPLORATORY_THRESHOLDS_EXECUTED"):
            raise ValueError("Source-author covariate/capture provenance missing")
        if not audit.get("source_stratified_composition_status"):
            raise ValueError("Original-source stratified composition audit absent")


def validate(strict: bool = False, *, core_only: bool = False) -> None:
    """Validate core outputs, then optional atlas outputs when requested.

    The core phase of a fresh full-pipeline run precedes atlas regeneration.
    Historical atlas receipts may already exist in an updated worktree; they
    must not block core validation before their new sensitivity tables are
    produced. Final strict validation always audits these atlas tables.
    """
    missing = [str(p) for name in REQUIRED if not (p := ROOT / name).is_file() or p.stat().st_size == 0]
    if missing:
        if strict:
            raise FileNotFoundError("disjoint-program analysis source-data pipeline incomplete: " + ", ".join(missing))
        print("disjoint-program analysis pending real source outputs:", *missing, sep="\n")
        return
    coverage = pd.read_csv(RES / "disjoint_geneset_coverage.csv")
    scores = pd.read_csv(RES / "disjoint_donor_scores.csv")
    tests = pd.read_csv(RES / "disjoint_donor_tests.csv")
    subset = pd.read_csv(RES / "original_subtype_specificity_donor_paired.csv")
    receipt = json.loads((RES / "disjoint_provenance.json").read_text())
    original = json.loads((RES / "original_subtype_provenance.json").read_text())
    candidates = pd.read_csv(RES / "new_dataset_suitability_registry.csv")
    gates = json.loads((RES / "submission_claim_gates.json").read_text())
    matched = pd.read_csv(RES / "senmayo_filter_sensitivity_summary.csv")
    members = pd.read_csv(RES / "senmayo_gene_filter_membership.csv")
    matched_donors = pd.read_csv(RES / "senmayo_filter_matched_donor_scores.csv")
    filters = json.loads((RES / "senmayo_filter_sensitivity_provenance.json").read_text())
    estimands = json.loads((RES / "senmayo_enrichment_estimand_audit.json").read_text())
    if set(matched["filter"]) != {"MTG_all_variable_assayed",
                                   "MTG_historical_multiregion_filter",
                                   "MTG_edgeR_filterByExpr"} or len(matched) != 3:
        raise ValueError("The three matched-MTG gene-filter sensitivity contrasts were not completed")
    if len(members) != 125 or members.gene.duplicated().any():
        raise ValueError("Real source SenMayo membership list is incomplete")
    if hashlib.sha256(members.to_csv(index=False).encode()).hexdigest() != filters[
            "gene_membership_sha256"]:
        raise ValueError("Original SenMayo source gene membership checksum changed")
    coverage_by_filter = {
        "MTG_all_variable_assayed": members.variable_MTG,
        "MTG_historical_multiregion_filter": members.variable_MTG & members.historical_regional_filter,
        "MTG_edgeR_filterByExpr": members.variable_MTG & members.edgeR_filterByExpr,
    }
    for key, flags in coverage_by_filter.items():
        row = matched.loc[matched["filter"].eq(key)]
        if len(row) != 1 or int(flags.sum()) != int(row.iloc[0].n_measured_and_variable_filter_genes):
            raise ValueError("Gene membership and matched sensitivity summary disagree")
        ds = matched_donors.loc[matched_donors["filter"].eq(key)]
        if len(ds) != receipt["n_donors"] or not np.isclose(
                ds.M3_minus_Other_pooled_gene_z.mean(),
                row.iloc[0].mean_M3_minus_Other_pooled_gene_z,
                rtol=0, atol=1e-10):
            raise ValueError("Paired source donor score summary cannot be reconstructed")
    if not matched.n_paired_original_donors.eq(receipt["n_donors"]).all():
        raise ValueError("Sensitivity comparisons changed the matched donor population")
    if matched_donors.duplicated(["donor", "filter"]).any() or len(matched_donors) != 3*receipt["n_donors"]:
        raise ValueError("Sensitivity donor effects are duplicated or incomplete")
    if matched_donors.donor.nunique() != receipt["n_donors"]:
        raise ValueError("Sensitivity lost original donor identities")
    if not matched_donors.M3_minus_Other_pooled_gene_z.map(np.isfinite).all():
        raise ValueError("Nonfinite sensitivity scores")
    if not filters.get("raw_source_crosswalk_checked") or not all(
        filters.get("historical_control", {}).get(key, False)
        for key in ("mtg_filtered_score_reproduced_exact_tolerance",
                    "mtg_full_score_reproduced_exact_tolerance")
    ):
        raise ValueError("Real UMI crosswalk and original filtered/full MTG score replication not verified")
    if estimands["CAMERA_significant_at_FDR_05"] != (estimands["CAMERA_competitive_q"] < .05):
        raise ValueError("CAMERA q-value interpretation inconsistent")
    if estimands["cellular_senescence_or_functional_marker_proven"]:
        raise ValueError("Transcriptomic signatures cannot prove permanent cellular senescence")
    methods = (ROOT / "reports/senmayo_methods_discussion.md").read_text()
    if not all(x in methods for x in ("## Methods", "## Discussion", "competitive", "self-contained")):
        raise ValueError("CAMERA/fry null hypotheses omitted from Methods/Discussion")
    if not gates.get("SenMayo_matched_gene_filter_sensitivity_executed") or not gates.get(
            "SenMayo_competitive_vs_selfcontained_nulls_reported"):
        raise ValueError("Publication-facing biological interpretation has not been regenerated")
    if (gates["M3_senescent_cell_identity_validated"] or
        gates["external_author_verified_M3_equivalence"] or
        gates["M3_specific_plaque_localization_validated"]):
        raise ValueError("Unsupported mechanistic biological M3 identity claims detected")
    if receipt["n_senmayo_unique"] + receipt["n_overlap"] != receipt["n_senmayo"]:
        raise ValueError("SenMayo/DAM19 shared-gene partition invalid")
    if receipt["n_DAM19_unique"] + receipt["n_overlap"] != receipt["n_DAM19"]:
        raise ValueError("DAM19/SenMayo shared-gene partition invalid")
    if (receipt["n_donors"] < 35 or tests.empty or
            not tests.n_independent_donors.eq(receipt["n_donors"]).all()):
        raise ValueError("Original donor count in disjoint tests unexpected")
    if scores.duplicated(["donor", "signature"]).any() or scores.donor.nunique() != receipt["n_donors"]:
        raise ValueError("Repeated source donor or lost donor identity in signature test")
    if len(scores) != len(tests) * receipt["n_donors"]:
        raise ValueError("Incomplete source donor/signature result grid")
    if not scores.m3_minus_other_pooled_gene_z.map(np.isfinite).all():
        raise ValueError("Nonfinite source gene signature effects")
    if (tests.q_BH_paired_wilcoxon_all_scored_components > 1).any() or (
            tests.q_BH_paired_wilcoxon_all_scored_components < 0).any():
        raise ValueError("Invalid multiple testing adjustment")
    if not coverage.set_index("signature").loc[
        ["SenMayo_full", "DAM19_full", "SenMayo_unique", "DAM19_unique"], "testable"].all():
        raise ValueError("No original-data coverage for one core gene set")
    if original["min_source_nuclei_per_donor_state"] < 20:
        raise ValueError("Original-source state comparison uses too few nuclei")
    if (len(candidates) < 4 or not candidates.execution_status.eq(
            "PROSPECTIVE_NOT_EXECUTED_IN_CORE_WORKFLOW").all()):
        raise ValueError("Unanalysed newly screened cohort incorrectly promoted to analysed")
    eligible = subset.status.eq("EXPLORATORY_ORIGINAL_DONOR_PAIRED")
    if eligible.any() and (subset.loc[eligible, "n_paired_original_donors"] < 12).any():
        raise ValueError("Donor-level comparator includes below-threshold inferential results")
    if (subset.loc[~eligible, "p_paired_wilcoxon"].notna().any()):
        raise ValueError("A non-estimable author subtype received invented p-values")
    if not core_only:
        validate_external_atlas_sensitivities()
    if strict:
        # A analysis receipt cannot replace the historical original-data provenance
        # gates.  Existing analysis strict checks cover transcriptomic edgeR, immune,
        # pathology, external cohorts, spatial source and image-derived protein.
        from validate_marker import validate as check_markers
        check_markers(strict=True)
    print(f"disjoint-program analysis {'STRICT' if strict else 'SOURCE-TABLE'}"
          f"{' CORE' if core_only else ''} PASS: "
          f"{receipt['n_donors']} source matched donors; "
          "no upgraded mechanistic or externally verified M3 identity claims.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--core-only", action="store_true",
                        help="During core regeneration, defer optional atlas audits until final validation")
    args = parser.parse_args()
    validate(args.strict, core_only=args.core_only)
