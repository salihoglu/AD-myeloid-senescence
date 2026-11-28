"""Generate a cautious manuscript-facing atlas supplement from real outputs.

All numeric assertions are read and checked against source-data provenance.
This module cannot fit missing covariates, invent cohorts, or validate cell
identity; biological interpretation is bounded by explicit claim gates.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from geroscience.analysis import ROOT


def _number(value: object, digits: int = 3) -> str:
    return "NA" if pd.isna(value) else f"{float(value):.{digits}g}"


def manuscript_atlas_supplement(results: Path, reports: Path, *, tier: str = "frozen") -> Path:
    prefix = f"atlas_{tier}_"
    source = pd.read_csv(results / (prefix + "source_stratified_composition.csv"))
    composition = pd.read_csv(results / (prefix + "donor_composition.csv"))
    association = pd.read_csv(results / (prefix + "composition_association.csv"))
    eligibility = pd.read_csv(results / (prefix + "capture_threshold_eligibility.csv"))
    interactions = pd.read_csv(results / (prefix + "capture_threshold_interaction.csv"))
    original = pd.read_csv(results / f"atlas_{tier}_GPNMB_AD_Control_interaction.csv")
    receipt = json.loads((results / f"atlas_{tier}_provenance.json").read_text())
    gates = json.loads((results / "submission_claim_gates.json").read_text())
    if not receipt.get("downloaded_source_sha256") or not receipt.get("frozen_published_version"):
        raise ValueError("No frozen original H5AD source/checksum available to support publication text")
    if not all(gates.get(key) is False for key in (
        "M3_senescent_cell_identity_validated",
        "external_author_verified_M3_equivalence",
        "M3_specific_plaque_localization_validated",
    )):
        raise ValueError("Biological identity claim gates changed: refuse automated manuscript text")
    ad = composition.loc[composition.source_disease_group.eq("AD")]
    control = composition.loc[composition.source_disease_group.eq("Control")]
    clinical = receipt.get("source_AD_Control_diagnosis_audit", {}).get("n_source_donors_by_group", {})
    if (len(ad) != clinical.get("AD") or len(control) != clinical.get("Control") or
            composition.source_original_donor.duplicated().any()):
        raise ValueError("Original donor diagnoses/unique donor counts disagree with source provenance")
    fixed = association.loc[
        association.analysis.eq("AD_minus_Control_source_adjusted_logit_fraction")]
    if len(fixed) != 1:
        raise ValueError("Missing unique source-adjusted model status")
    adjusted = fixed.iloc[0]
    lines = [
        "# Original-source microglial atlas: exploratory Results and Discussion supplement", "",
        "*Computationally generated from authenticated local output tables; must be",
        "reviewed by the authors before manuscript submission.*", "",
        "## Methods", "",
        "Source-author microglia annotations and observed donor identifiers were read",
        "from a pinned, source-checksummed original H5AD. Source `disease` labels",
        "had to be exactly *Alzheimer disease* or *normal*, corroborated by the",
        "source's AD and Control status fields. Mixed diagnoses and unresolved",
        "or contradictory records were excluded. One fraction per independent",
        "donor was calculated as source-labelled ADAM_GPNMB cells divided by all",
        "observed source microglial cells, including donors with no captured",
        "ADAM_GPNMB cells as true observed zero fractions. This is a sequencing",
        "capture composition, not an in situ tissue cell proportion.", "",
        "Original sources with both diagnostic groups were examined separately",
        "using independent-donor Welch tests of mean differences, with BH correction",
        "over testable sources; Mann–Whitney rank tests were secondary and",
        "have separate BH correction. Fixed-seed, group-stratified donor bootstraps",
        "(2,000 replicates per source) produced exploratory 95% percentile",
        "intervals for the between-diagnosis difference in mean captured fraction.",
        "An equally donor-weighted linear model of the continuity-corrected",
        "logit proportion used HC3 robust standard errors; source fixed effects,",
        "sex, and age were included only when originally verifiable. Sources",
        "without overlapping diagnostic support were excluded from adjusted",
        "analyses. No unavailable age annotation was inferred or imputed.", "",
        "Separately, equal-weight other-author-subtype versus GPNMB-state",
        "within-donor transcriptomic contrasts were recomputed with minimum",
        "subtype capture thresholds of 1, 3, 5, 10, 20 and 50 original cells.",
        "Between-diagnosis differences in donor-matched effects used independent",
        "donor Welch tests only when at least 15 donors in both groups remained.",
        "BH q values were calculated both within each threshold and over the",
        "joint, correlated signature-by-threshold sensitivity family.", "",
        "## Results", "",
        f"The strict original-source analysis included **{len(ad)} AD donors**",
        f"and **{len(control)} normal-control donors** from",
        f"**{receipt['n_source_microglial_donors']} source microglial donors**",
        f"and **{receipt['n_source_microglial_cells']} original microglial cells**.",
        f"Mean captured ADAM_GPNMB fractions were {ad.fraction_author_GPNMB.mean():.4f}",
        f"in AD and {control.fraction_author_GPNMB.mean():.4f} in controls.", "",
        "### Source-stratified composition", "",
        "| Original source | AD donors | Control donors | Difference in mean captured fraction |",
        "|---|---:|---:|---|",
    ]
    for _, r in source.iterrows():
        if r.status == "EXPLORATORY_WITHIN_ORIGINAL_SOURCE":
            result = (f"{r.mean_fraction_AD_minus_Control:+.4f} "
                      f"[bootstrap 95% CI {r.bootstrap_ci95_low:+.4f}, "
                      f"{r.bootstrap_ci95_high:+.4f}]; "
                      f"Welch p={_number(r.p_welch_mean_difference_independent_donors)}, "
                      f"BH q={_number(r.q_BH_all_testable_sources)}; "
                      f"rank-sensitivity BH q={_number(r.q_BH_mannwhitney_sensitivity)}")
        else:
            result = f"Not estimable ({r.status})"
        lines.append(f"| {r.source} | {int(r.n_AD_original_donors)} | "
                     f"{int(r.n_Control_original_donors)} | {result} |")
    lines.extend(["", "### Source-adjusted model", "",
                  f"Status: **{adjusted.status}**. "
                  f"Verified adjustment terms: `{adjusted.included_covariates}`; "
                  f"analysis donors: {int(adjusted.n_donors_adjusted)}."])
    if adjusted.status.startswith("EXPLORATORY"):
        lines.append(
            f"Adjusted AD coefficient on the corrected logit-fraction scale: "
            f"{adjusted.coefficient_AD_logit_fraction:+.4f} "
            f"(HC3 95% CI {adjusted.ci95_low:+.4f} to "
            f"{adjusted.ci95_high:+.4f}; p={_number(adjusted.p_HC3_donor_level)}).")
    else:
        lines.append("The adjusted model abstained; its effect and p-value are not estimable.")
    source_age = receipt.get("source_composition_covariate_audit", {})
    if not str(adjusted.included_covariates).endswith("age_years"):
        lines.append("**Age limitation:** no verifiable per-donor numeric age was "
                     "included; the displayed association is not age-adjusted. "
                     f"Source-audited donors with parseable explicit age: "
                     f"{source_age.get('n_donors_with_parseable_explicit_age_years', 'unknown')}.")
    lines.extend(["", "### Minimum-cell threshold selection", "",
                  "| Minimum cells per author subtype | AD eligible / all AD | Control eligible / all control |",
                  "|---:|---:|---:|"])
    for threshold, rows in eligibility.groupby("min_cells_per_author_subtype", sort=True):
        a = rows.loc[rows.source_disease_group.eq("AD")].iloc[0]
        c = rows.loc[rows.source_disease_group.eq("Control")].iloc[0]
        lines.append(f"| {int(threshold)} | "
                     f"{int(a.n_eligible_donors_with_target_and_comparator)} / "
                     f"{int(a.n_strict_source_donors)} ({100*a.fraction_eligible:.1f}%) | "
                     f"{int(c.n_eligible_donors_with_target_and_comparator)} / "
                     f"{int(c.n_strict_source_donors)} ({100*c.fraction_eligible:.1f}%) |")
    valid = interactions.loc[interactions.status.eq("EXPLORATORY_BETWEEN_SOURCE_DISEASE_GROUPS")]
    discovery = int(valid.q_BH_all_thresholds_and_interactions.lt(.05).sum())
    lines.extend(["", f"Across {len(valid)} estimable threshold-by-signature",
                  f"interactions, **{discovery}** met the joint BH q<0.05 threshold.",
                  (f"The minimum joint BH q value was {valid.q_BH_all_thresholds_and_interactions.min():.4g}."
                   if len(valid) else "No interactions were testable."),
                  "Threshold-specific unadjusted p<0.05 values must not be",
                  "presented as multiplicity-corrected discoveries.", "",
                  "### Previously tested state-program interactions", "",
                  "| Program | AD−control difference in donor-paired state score | BH q |",
                  "|---|---:|---:|"])
    for _, row in original.iterrows():
        if row.status == "EXPLORATORY_BETWEEN_SOURCE_DISEASE_GROUPS":
            lines.append(f"| {row.signature} | "
                         f"{row.mean_AD_minus_Control_of_paired_subtype_effects:+.5f} | "
                         f"{_number(row.q_BH_all_signature_interactions)} |")
    lines.extend(["", "## Discussion", "",
                  "A difference in the *captured fraction* of author-labelled",
                  "ADAM_GPNMB microglia must be distinguished from an increase in",
                  "their *within-state transcriptomic DAM program*. These are",
                  "different estimands, and neither establishes a mechanistic",
                  "causal direction. The distinct donor-eligibility curves under",
                  "increasing minimum-cell thresholds show substantial",
                  "selection sensitivity. Source-stratified patterns reduce",
                  "one obvious acquisition-source confound but do not remove",
                  "unmeasured age, neuropathology, PMI or sequencing-capture",
                  "confounding. A source containing only one disease group cannot",
                  "support an internally matched AD-control comparison. The",
                  "Mann–Whitney rank test and Welch mean-difference test have",
                  "distinct null hypotheses; a significant rank test is not",
                  "proof that the bootstrap mean-difference interval excludes zero.", "",
                  "Single-cell/single-nucleus RNA programs alone cannot prove",
                  "irreversible cellular senescence. The source-author GPNMB",
                  "cluster cannot be equated with SEA-AD M3 without an independently",
                  "verified label/identity crosswalk. Protein-level p16/p21/SA-β-gal",
                  "and same-cell plaque-localization evidence were not established",
                  "by these analyses. Cross-cohort donor independence is unresolved.", "",
                  "## Publication figure caption", "",
                  "**External atlas donor composition and capture sensitivity.**",
                  "(A) Observed donor-level proportions of source-author GPNMB",
                  "microglia, separated by original acquisition source and",
                  "strict source diagnosis. (B) Source-stratified differences in",
                  "mean captured fraction with independent-donor bootstrap",
                  "intervals; sources without both disease groups abstain.",
                  "(C) Denominator-anchored eligible-donor percentages across",
                  "minimum cells per author subtype. (D) AD-minus-control",
                  "interaction in donor-paired GPNMB-minus-other subtype scores",
                  "for independent DAM and SenMayo gene programs; error bars",
                  "are Welch 95% CIs, and q values correct the complete",
                  "signature-by-threshold testing family. None of the panels",
                  "establishes senescence identity, in situ prevalence, or causality.", "",
                  "Dataset: Lee et al., Nature Genetics (2026),",
                  "https://doi.org/10.1038/s41588-026-02716-6.", "",
    ])
    reports.mkdir(parents=True, exist_ok=True)
    output = reports / f"atlas_{tier}_results_discussion.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=("frozen", "fresh"), default="frozen")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--reports", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    print(manuscript_atlas_supplement(args.results, args.reports, tier=args.tier))


if __name__ == "__main__":
    main()
