"""Source-derived cohort identity and non-overclaiming eligibility audit.

Every statement about an executed cohort is obtained from the existing
real-data outputs; candidate GEO records are never counted as analysed.
"""
from __future__ import annotations

import json

import pandas as pd

from geroscience.analysis import ROOT


RES = ROOT / "results"


def _json(name: str) -> dict | None:
    path = RES / name
    return json.loads(path.read_text()) if path.is_file() else None


def _row(accession: str, measured_unit: str, biological_question: str,
         status: str, n: int | None, limitation: str, source_url: str) -> dict:
    return {"GEO_accession_or_atlas": accession, "source_url": source_url,
            "genuine_sample_unit": measured_unit, "testable_question": biological_question,
            "n_verified_independent_donors": n, "analysis_status": status,
            "limitation": limitation}


def cohort_eligibility() -> tuple[pd.DataFrame, dict]:
    rows = []
    specificity = _json("specificity_source_audit.json")
    if specificity:
        source = next(x for x in specificity["datasets"] if x["source"] == "GSE249315")
        if not (source["original_libraries"] == 398 and
                source["original_donor_labels_in_raw_counts"] == 69 and
                source["original_publication_reports_donors"] == 67):
            raise ValueError("Unexpected GSE249315 source identity discrepancy; inspect original metadata")
        if source["fraction_input_quantifications_noninteger"] <= .1:
            raise ValueError("GSE249315 estimated-count nonintegrality guard no longer matches source")
        gsm_verified = source.get("original_GEO_GSM_titles_verified_against_count_columns") is True
        if gsm_verified and (source.get("n_GSM_accessions_verified") != 398 or
                             source.get("original_raw_vs_GEO_abbreviation_mismatch_n") != 79):
            raise ValueError("GSE249315 expected 79 IFNy/IFNgamma authentic title aliases not reconciled")
        rows.append(_row("GSE249315", "donor-region paired ex vivo stimulus libraries",
                         "Inflammatory stimulation specificity, not AD donor replication",
                         "EXECUTED_GSM_VERIFIED_DONOR_CROSSWALK_UNRESOLVED" if gsm_verified else
                         "REVALIDATION_PENDING_GSM_TITLE_IDENTITY", None,
                         "398 GEO libraries; 79 IFNy count-title labels correctly mapped to source GEO IFNgamma GSM; 69 unique textual donor prefixes versus 67 authors' persons; do not infer 69 independent persons or fit integer-count edgeR",
                         "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE249315"))
        rows.append(_row("GSE254205_iPSC", "isogenic iPSC culture replicates",
                         "A-beta/lipid perturbation of gene programs",
                         "EXECUTED_IN_VITRO_NOT_HUMAN_DONOR_REPLICATION", None,
                         "9 and 8 distinct culture libraries; cultures do not provide 17 independent human patients",
                         "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE254205"))
    else:
        for accession, unit, question in (
            ("GSE249315", "donor-region", "Ex vivo specificity"),
            ("GSE254205_iPSC", "culture", "In-vitro perturbation")):
            rows.append(_row(accession, unit, question, "NOT_EXECUTED", None,
                             "Run original source downloads and make specificity first",
                             "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=" + accession.split("_")[0]))

    ext = _json("GSE254205_external_M3_transfer_audit.json")
    if ext:
        status = ext.get("external_transfer_status", "")
        if status.startswith("EXPLORATORY_PUTATIVE_SUBTYPE"):
            if ext.get("n_external_donors") != 26:
                raise ValueError("GSE254205 patient count unexpectedly changed")
            external_status = "EXECUTED_PUTATIVE_ONLY_NO_AUTHOR_M3_LABELS"
        else:
            external_status = "ABSTAINED_OR_BLOCKED"
    else:
        external_status = "NOT_EXECUTED"
    rows.append(_row("GSE254205_human_brain", "original human brain donor",
                     "Held-out source-supervised putative M3 transfer and APOE3-only AD comparison",
                     external_status, ext.get("n_external_donors") if ext else None,
                     "No ground-truth M3 labels, cannot call external state replication; APOE4 cases lack matched controls; preserve negative APOE3 comparison",
                     "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE254205"))

    geo39 = _json("GSE260461_provenance.json")
    if geo39:
        if geo39.get("source_original_donors") != 39 or not geo39.get("celltype_labels_own_gate_not_authors"):
            raise ValueError("Independent 39-donor FANS lineage-label provenance changed")
    rows.append(_row("GSE260461", "original human brain donor",
                     "DAM/age/sex/APOE/capture-adjusted M3 gene-program transfer",
                     "EXECUTED_PROGRAM_ONLY_NOT_AUTHOR_M3_STATE" if geo39 else "NOT_EXECUTED",
                     39 if geo39 else None,
                     "Source-original cell labels unavailable; marker-gated microglia and RNA programs cannot validate the M3 cell subtype",
                     "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE260461"))

    geo15 = _json("GSE243292_provenance.json")
    comparison = RES / "GSE243292_ARM_vs_homeostatic_paired.csv"
    if geo15:
        if geo15.get("n_original_donors") != 15:
            raise ValueError("GSE243292 independent donor count changed")
        if comparison.is_file():
            table = pd.read_csv(comparison)
            if len(table) != 0:
                # This dataset may be rerun in the future with paired cells.
                status = "ORIGINAL_PAIRED_COMPARISON_REQUIRES_REVIEW"
            else:
                status = "EXECUTED_PAIRED_STATE_TEST_NOT_ESTIMABLE"
        else:
            status = "EXECUTED_BUT_PAIRED_STATE_TEST_MISSING"
    else:
        status = "NOT_EXECUTED"
    rows.append(_row("GSE243292", "15 source human donors, nuclei nested within donor",
                     "Normal/pathological-aging/AD stage trends; paired ARM versus homeostatic only when shared donors exist",
                     status, 15 if geo15 else None,
                     "Only two source normal donors; no inferable within-donor paired state contrast in current output; no source-author M3 identity",
                     "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE243292"))

    protein = _json("GSE264648_IMC_provenance.json")
    rows.append(_row("GSE264648", "donor-averaged imaging-mass-cytometry ROI",
                     "IBA1/p16/GLB1 contextual AD association",
                     "EXECUTED_NOT_SAME_CELL_M3_PROTEIN" if protein else "NOT_EXECUTED",
                     20 if protein else None,
                     "ROI and donor not matched to SEA-AD source M3; microglial p16 cannot be labelled M3-specific",
                     "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE264648"))

    # Prospective candidates only. A GEO listing is not a download, a donor
    # crosswalk, nor validation; this registry prevents accidental promotion.
    rows.extend([
        _row("GSE204702", "human primary microglia, autopsy/surgical brain",
             "Prospective author-labelled cross-disease microglial reference",
             "CANDIDATE_UNDOWNLOADED_NOT_VALIDATION", None,
             "Must verify human donor identifiers, source author subtype definitions, overlap with SEA-AD, assay genes and AD/control contrasts before adoption",
             "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE204702"),
        _row("GSE282928", "human postmortem spatial transcriptomics",
             "Prospective immunization-associated microglial spatial response",
             "CANDIDATE_UNDOWNLOADED_NO_M3_SPATIAL_REPLICATION", None,
             "Treatment and disease confounded; no registered SEA-AD M3 plaque mask or proven matched M3 state map",
             "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE282928"),
    ])
    frame = pd.DataFrame(rows)
    summary = {
        "genuine_external_author_annotated_M3_cell_state_validation_cohorts": 0,
        "unresolved_GSE249315_donor_alias_crosswalk": True,
        "GSE249315_integer_count_based_edgeR_permitted": False,
        "GSE254205_external_cell_identity": "PUTATIVE_SOURCE_SUPERVISED_ONLY",
        "GSE243292_paired_ARM_test": status,
        "new_external_candidates_used_for_inference": 0,
        "spatial_M3_plaque_localization": "UNVALIDATED",
        "interpretation": "Executed source cohort analyses and prospective GEO screen remain separate; no invented donor labels, merged persons, author states or patient-level results",
    }
    return frame, summary


def main() -> None:
    RES.mkdir(exist_ok=True)
    table, summary = cohort_eligibility()
    table.to_csv(RES / "cohort_eligibility_provenance.csv", index=False)
    (RES / "cohort_eligibility_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
