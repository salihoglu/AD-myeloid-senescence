"""disjoint-program analysis report generated from real computational outputs, with negative gates."""
from __future__ import annotations

import json

import pandas as pd

from geroscience.analysis import ROOT


RES = ROOT / "results"
REPORTS = ROOT / "reports"


def main() -> None:
    tests = pd.read_csv(RES / "disjoint_donor_tests.csv")
    subtype = pd.read_csv(RES / "original_subtype_specificity_donor_paired.csv")
    overlap = json.loads((RES / "disjoint_provenance.json").read_text())
    filtered = pd.read_csv(RES / "senmayo_filter_sensitivity_summary.csv")
    estimands = json.loads((RES / "senmayo_enrichment_estimand_audit.json").read_text())
    n = int(tests.n_independent_donors.iloc[0])
    atlas_audits = {}
    for tier in ("fresh", "frozen"):
        path = RES / f"atlas_{tier}_provenance.json"
        atlas_audits[tier] = json.loads(path.read_text()) if path.is_file() else None
    lines = [
        "# disjoint-program analysis: GeroScience scientific status (generated; not a manuscript)", "",
        "disjoint-program analysis adds two analyses that **re-use the genuine original SEA-AD UMI source**, not more post hoc labels.",
        "This report supplements `MARKER_SCIENTIFIC_STATUS.md`, retaining all non-significant and contradictory results.", "",
        "## DAM vs senescence: disjoint programs", "",
        f"{n} MTG original human donors provide exactly one matched M3/Other contrast per gene set.",
        f"Source SenMayo and declared DAM19 overlap in {overlap['n_overlap']} genes; their explicit overlap is "
        + (", ".join(overlap["overlap_genes"]) or "none") + ".",
        "No shared gene contributes to both independent components. Components were not selected by p-value.", "",
        "| Program | Mean M3 − Other | 95% CI | Paired Wilcoxon p | BH q |", "|---|---:|---|---:|---:|",
    ]
    for _, row in tests.iterrows():
        lines.append(f"| {row.signature} | {row.mean_M3_minus_other:+.3f} | "
                     f"[{row.ci95_low:+.3f}, {row.ci95_high:+.3f}] | "
                     f"{row.p_paired_wilcoxon:.3g} | {row.q_BH_paired_wilcoxon_all_scored_components:.3g} |")
    lines.extend(["", "The HC3 regression of *SenMayo_unique* on *DAM19_unique*, ADNC, age and sex is **noncausal**; "
                  "it cannot identify irreversible cellular senescence. Contradictory CDKN2A/CDKN1A RNA directions remain relevant.", "",
                  "## Matched-donor SenMayo gene-filter sensitivity", "",
                  "All filter variants are recomputed from the same MTG integer UMIs on the same donor/sample "
                  "universe, with pooled gene z-standardization. This *does not* numerically equate the "
                  "historical 10-region source-discovery analysis score with MTG-only results.", "",
                  "| Filter | Genes | Mean M3 − Other | 95% CI | BH q |",
                  "|---|---:|---:|---|---:|"])
    for _, row in filtered.iterrows():
        lines.append(f"| {row['filter']} | {row.n_measured_and_variable_filter_genes} | "
                     f"{row.mean_M3_minus_Other_pooled_gene_z:+.4f} | "
                     f"[{row.ci95_low:+.4f}, {row.ci95_high:+.4f}] | "
                     f"{row.q_BH_paired_wilcoxon_three_correlated_sensitivity_tests:.3g} |")
    lines.extend(["", f"Original CAMERA SenMayo: {estimands['CAMERA_competitive_direction']} "
                  f"(BH q={estimands['CAMERA_competitive_q']:.3g}); original self-contained fry: "
                  f"{estimands['fry_selfcontained_direction']} "
                  f"(BH q={estimands['fry_selfcontained_q']:.3g}).",
                  "The paired average tests absolute mean signed score; CAMERA tests relative competitive enrichment "
                  "against all other tested genes; fry tests the within-set differential expression null. "
                  "Sign or FDR agreement across these non-equivalent estimands is not required.",
                  "Full journal Methods and Discussion text: `reports/senmayo_methods_discussion.md`.", "",
                  "## M3 compared against each actual source-labelled Micro-PVM subtype", ""])
    by_subtype = subtype.groupby("source_comparator", observed=True).agg(
        max_n_paired=("n_paired_original_donors", "max"),
        testable=("status", lambda s: s.eq("EXPLORATORY_ORIGINAL_DONOR_PAIRED").any())
    ).reset_index()
    lines += ["| Source comparator | Paired donors | Testable |", "|---|---:|---|"]
    for _, row in by_subtype.iterrows():
        lines.append(f"| {row.source_comparator} | {int(row.max_n_paired)} | {bool(row.testable)} |")
    lines.extend(["", "The historical M3-versus-pooled-Other result is retained; subtype comparisons are "
                  "exploratory multiple-testing-controlled sensitivity checks, not new patients.", "",
                  "## External 2026 human atlas", ""])
    for tier in ("frozen", "fresh"):
        a = atlas_audits[tier]
        if a is None:
            lines.append(f"- {tier}: **NOT ANALYSED**. Public atlas metadata verified; the original "
                         "large H5AD and source author annotation still require download/inspection.")
        else:
            lines.append(f"- {tier}: {a['n_source_microglial_donors']} source original donors, "
                         f"{a['n_source_microglial_cells']} microglial cells; "
                         f"reference contrast status {a['reference_status']}. "
                         "This is gene-program concordance, not an author-verified M3 state.")
            marker_path = RES / f"atlas_{tier}_GPNMB_marker_exclusion.csv"
            strata_path = RES / f"atlas_{tier}_GPNMB_AD_Control_stratified.csv"
            interaction_path = RES / f"atlas_{tier}_GPNMB_AD_Control_interaction.csv"
            if all(x.is_file() for x in (marker_path, strata_path, interaction_path)):
                marker = pd.read_csv(marker_path)
                strata = pd.read_csv(strata_path)
                interaction = pd.read_csv(interaction_path)
                lines.extend(["", f"### {tier}: GPNMB marker-exclusion sensitivity", ""])
                eligible = marker.status.eq("EXPLORATORY_SOURCE_AUTHOR_MARKER_EXCLUSION")
                if eligible.any():
                    lines.extend(["| Marker-excluded program | Donors | Mean GPNMB-state − other | Paired Wilcoxon p | BH q |",
                                  "|---|---:|---:|---:|---:|"])
                    for _, row in marker.loc[eligible].iterrows():
                        lines.append(f"| {row.signature} | {int(row.n_paired_original_donors)} | "
                                     f"{row.mean_GPNMB_subtype_minus_other_subtypes:+.5f} | "
                                     f"{row.p_wilcoxon_donor_paired:.3g} | "
                                     f"{row.q_BH_marker_exclusion_tests:.3g} |")
                else:
                    lines.append("ABSTAINED: " + str(marker.status.iloc[0]))
                lines.extend(["", "This removes measured GPNMB from the *score*, not from the author-defined "
                              "cell clustering. Positivity is not an independent phenotype/identity validation.", "",
                              f"### {tier}: original-source AD-versus-Control stratification", ""])
                eligible = strata.status.eq("EXPLORATORY_SOURCE_AD_CONTROL_WITHIN_GROUP")
                if eligible.any():
                    lines.extend(["| Program | Source stratum | Matched donors | Mean within-donor contrast | BH q |",
                                  "|---|---|---:|---:|---:|"])
                    for _, row in strata.loc[eligible].iterrows():
                        lines.append(f"| {row.signature} | {row.source_disease_group} | "
                                     f"{int(row.n_paired_original_donors)} | "
                                     f"{row.mean_GPNMB_subtype_minus_other_subtypes:+.5f} | "
                                     f"{row.q_BH_all_stratum_signature_tests:.3g} |")
                    tests = interaction.loc[interaction.status.eq("EXPLORATORY_BETWEEN_SOURCE_DISEASE_GROUPS")]
                    lines.extend(["", "A separate *unpaired-donor* Welch comparison tests the "
                                  "AD-versus-Control difference in paired-subtype effects (not proof "
                                  "of causality or disease specificity):", "",
                                  "| Program | AD donors | Control donors | AD − Control | Welch BH q |",
                                  "|---|---:|---:|---:|---:|"])
                    for _, row in tests.iterrows():
                        lines.append(f"| {row.signature} | {int(row.n_AD_original_donors)} | "
                                     f"{int(row.n_Control_original_donors)} | "
                                     f"{row.mean_AD_minus_Control_of_paired_subtype_effects:+.5f} | "
                                     f"{row.q_BH_all_signature_interactions:.3g} |")
                else:
                    lines.append("ABSTAINED: " + str(strata.status.iloc[0]) + ". "
                                 "Unknown, other-disease or contradictory diagnoses are never inferred as controls.")
            composition_path = RES / f"atlas_{tier}_composition_association.csv"
            donor_fraction_path = RES / f"atlas_{tier}_donor_composition.csv"
            eligibility_path = RES / f"atlas_{tier}_capture_threshold_eligibility.csv"
            threshold_path = RES / f"atlas_{tier}_capture_threshold_interaction.csv"
            if all(p.is_file() for p in (composition_path, donor_fraction_path,
                                         eligibility_path, threshold_path)):
                composition = pd.read_csv(composition_path)
                donor_fractions = pd.read_csv(donor_fraction_path)
                eligibility = pd.read_csv(eligibility_path)
                threshold = pd.read_csv(threshold_path)
                lines.extend(["", f"### {tier}: source-author GPNMB donor composition", "",
                              "One independent donor contributes one state fraction; all strictly diagnosed "
                              "donors with original microglial cells are retained, including zero target-cell donors.", "",
                              "| Source diagnosis | Donors | Median GPNMB fraction | IQR |",
                              "|---|---:|---:|---|",])
                for label in ("AD", "Control"):
                    subset = donor_fractions.loc[donor_fractions.source_disease_group.eq(label)]
                    lines.append(f"| {label} | {len(subset)} | {subset.fraction_author_GPNMB.median():.4f} | "
                                 f"[{subset.fraction_author_GPNMB.quantile(.25):.4f}, "
                                 f"{subset.fraction_author_GPNMB.quantile(.75):.4f}] |")
                adjusted = composition.loc[composition.analysis.eq("AD_minus_Control_source_adjusted_logit_fraction")].iloc[0]
                lines.extend(["", f"Source-adjusted association: **{adjusted.status}**. "
                              f"Included verified covariates: {adjusted.included_covariates}; "
                              f"independent original donors: {int(adjusted.n_donors_adjusted)}.",
                              "The association is exploratory, sensitive to original source sampling and "
                              "capture; missing age or sex is not imputed. This does not establish a "
                              "cell-state prevalence biomarker or M3 equivalence.", "",
                              f"### {tier}: minimum subtype-cell capture sensitivity", "",
                              "| Cells per subtype | AD eligible / diagnosed | Control eligible / diagnosed | "
                              "Number of estimable disease interactions |",
                              "|---:|---:|---:|---:|"])
                for limit, group in eligibility.groupby("min_cells_per_author_subtype"):
                    ad = group.loc[group.source_disease_group.eq("AD")].iloc[0]
                    control = group.loc[group.source_disease_group.eq("Control")].iloc[0]
                    tested = threshold.loc[
                        (threshold.min_cells_per_author_subtype.eq(limit)) &
                        threshold.status.eq("EXPLORATORY_BETWEEN_SOURCE_DISEASE_GROUPS")]
                    lines.append(f"| {int(limit)} | {int(ad.n_eligible_donors_with_target_and_comparator)} / "
                                 f"{int(ad.n_strict_source_donors)} | "
                                 f"{int(control.n_eligible_donors_with_target_and_comparator)} / "
                                 f"{int(control.n_strict_source_donors)} | {len(tested)} |")
                lines.extend(["", "Eligibility is determined by actual cell capture in each "
                              "source-author subtype; thresholds are correlated selection "
                              "sensitivity analyses. Joint BH correction covers all tested "
                              "thresholds/signatures; non-estimable thresholds receive no p-values."])
                source_file = RES / f"atlas_{tier}_source_stratified_composition.csv"
                if source_file.is_file():
                    source_rows = pd.read_csv(source_file)
                    lines.extend(["", f"### {tier}: within-acquisition-source donor comparisons", "",
                                  "| Source | AD donors | Control donors | Mean difference (AD−Control) | "
                                  "Welch BH q | Rank-test BH q (sensitivity) |",
                                  "|---|---:|---:|---:|---:|---:|"])
                    for _, row in source_rows.iterrows():
                        if row.status == "EXPLORATORY_WITHIN_ORIGINAL_SOURCE":
                            lines.append(f"| {row.source} | {int(row.n_AD_original_donors)} | "
                                         f"{int(row.n_Control_original_donors)} | "
                                         f"{row.mean_fraction_AD_minus_Control:+.5f} | "
                                         f"{row.q_BH_all_testable_sources:.3g} | "
                                         f"{row.q_BH_mannwhitney_sensitivity:.3g} |")
                        else:
                            lines.append(f"| {row.source} | {int(row.n_AD_original_donors)} | "
                                         f"{int(row.n_Control_original_donors)} | Not estimable | — | — |")
                    lines.extend(["", "Mean difference/Welch and stochastic rank-test hypotheses "
                                  "are distinct. The source-specific mean-difference bootstrap "
                                  "interval, source restrictions and age limitations are detailed in "
                                  f"`reports/atlas_{tier}_results_discussion.md`."])
    lines.extend(["", "Lee et al., *Nature Genetics* (2026), https://doi.org/10.1038/s41588-026-02716-6; "
                  "AD Knowledge Portal syn52795287. The original CELLxGENE published-version IDs are pinned in "
                  "`scripts/download_external_atlas.py`; 3.0 GB frozen and 5.2 GB fresh assets are opt-in, "
                  "not bundled. Data-access/attribution terms must be checked before publication.", "",
                  "## Biological claim gates", "",
                  "- **NOT ESTABLISHED:** M3 is a senescent cell identity (no same-cell p16/p21/SA-β-gal evidence).",
                  "- **NOT ESTABLISHED:** external source-author M3-equivalent cell identity or donor independence across anonymized portals.",
                  "- **NOT ESTABLISHED:** spatial cell-to-plaque colocalization or local tau causality.",
                  "- **PRESERVED:** negative GSE254205 donor-level APOE3 contrast and RNA–MERFISH discordance from marker audit.",
                  "- **SUGGESTED FRAMING:** donor-aware cross-study dissection of DAM-like activation "
                  "and heterogeneous senescence-associated RNA, not a validated M3 senescence marker.", "",
                  "## Figure 32 caption (not printed within the figure)", "",
                  f"Figure 32. Original SEA-AD donor-paired MTG (n={n} distinct people) M3 vs pooled Other, "
                  "all and gene-disjoint SenMayo/DAM19 signatures. Points indicate donor mean, bars 95% t CI, "
                  "analyses use pooled logCPM gene standardization. Wilcoxon p-values adjusted across tested components "
                  "using BH; figure is post hoc and does not diagnose cellular senescence.", ""])
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "SCIENTIFIC_STATUS.md").write_text("\n".join(lines))
    gates = {"source_matched_MTG_donors": n,
             "DAM_SenMayo_disjoint_sensitivity_executed": True,
             "SenMayo_matched_gene_filter_sensitivity_executed": True,
             "SenMayo_competitive_vs_selfcontained_nulls_reported": True,
             "original_M3_vs_individual_source_subtypes_executed": True,
             "external_atlas_status": {tier: "NOT_ANALYSED" if a is None else a["reference_status"]
                                       for tier, a in atlas_audits.items()},
             "external_GPNMB_marker_exclusion_status": {
                 tier: "NOT_ANALYSED" if a is None else a.get("GPNMB_marker_exclusion_status", "NOT_ANALYSED")
                 for tier, a in atlas_audits.items()},
             "external_source_AD_Control_status": {
                 tier: "NOT_ANALYSED" if a is None else a.get("source_AD_Control_stratification_status", "NOT_ANALYSED")
                 for tier, a in atlas_audits.items()},
             "external_donor_composition_status": {
                 tier: "NOT_ANALYSED" if a is None else a.get("source_composition_status", "NOT_ANALYSED")
                 for tier, a in atlas_audits.items()},
             "external_source_stratified_composition_status": {
                 tier: "NOT_ANALYSED" if a is None else a.get("source_stratified_composition_status", "NOT_ANALYSED")
                 for tier, a in atlas_audits.items()},
             "external_capture_threshold_status": {
                 tier: "NOT_ANALYSED" if a is None else a.get("source_cell_capture_threshold_sensitivity", "NOT_ANALYSED")
                 for tier, a in atlas_audits.items()},
             "M3_senescent_cell_identity_validated": False,
             "external_author_verified_M3_equivalence": False,
             "M3_specific_plaque_localization_validated": False,
             "submission_guidance": "Revise biological claims and legends; numerical code completion is not sufficient for a senescent M3 biomarker claim"}
    (RES / "submission_claim_gates.json").write_text(json.dumps(gates, indent=2) + "\n")
    print(json.dumps(gates, indent=2), flush=True)


if __name__ == "__main__":
    main()
