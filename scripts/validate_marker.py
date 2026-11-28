"""Fail-closed checks for biological identity, source provenance and marker audit outputs."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def require(path: str) -> Path:
    file = ROOT / path
    if not file.is_file() or file.stat().st_size == 0:
        raise FileNotFoundError("Genuine original-data marker audit product absent: " + path)
    return file


def validate(strict: bool = False) -> list[str]:
    expected = [
        "results/GSE249315_independent_GSM_title_check.csv",
        "results/canonical_senescence_DAM_marker_audit.csv",
        "results/canonical_marker_provenance.json",
        "results/cohort_eligibility_provenance.csv",
        "results/cohort_eligibility_summary.json",
        "results/marker_submission_claim_gates.json",
        "reports/MARKER_SCIENTIFIC_STATUS.md",
        "reports/FIGURE_LEGENDS.md",
        "figures/Fig31_senescence_DAM_markers.pdf",
    ]
    missing = [path for path in expected if not (ROOT / path).is_file()]
    if strict and missing:
        raise FileNotFoundError("marker audit original-data pipeline not finished: " + ", ".join(missing))
    if not missing:
        source = pd.read_csv(require("results/MTG_M3_vs_other_donor_paired_edger_QLF.csv.gz"))
        marker = pd.read_csv(require("results/canonical_senescence_DAM_marker_audit.csv"))
        if marker.gene.duplicated().any() or not marker.gene.isin(source.gene).eq(
                marker.gene_tested_by_original_QLF).all():
            raise ValueError("Prespecified canonical-marker source identity/source filtering inconsistent")
        match = marker.loc[marker.gene_tested_by_original_QLF].merge(
            source[["gene", "logFC", "FDR"]], on="gene", validate="one_to_one")
        if not np.allclose(match.measured_effect_log2FC, match.logFC) or not np.allclose(
                match.original_transcriptome_BH_FDR, match.FDR):
            raise ValueError("Canonical-marker table modifies the source QLF result")
        gsms = pd.read_csv(require("results/GSE249315_independent_GSM_title_check.csv"))
        titles = pd.read_csv(require("results/GSE249315_GEO_source_libraries.csv"))
        if len(gsms) != 398 or gsms.GSM.nunique() != 398 or set(gsms.library) != set(titles.library):
            raise ValueError("GSE249315 source GSM title identity check failed")
        if titles.donor.nunique() != 69:
            raise ValueError("Never guess GSE249315 author-donor crosswalk 69→67")
        cohort = pd.read_csv(require("results/cohort_eligibility_provenance.csv"))
        if (cohort.loc[cohort.GEO_accession_or_atlas.eq("GSE249315"),
                       "n_verified_independent_donors"].notna().any()):
            raise ValueError("69 GSE249315 donor prefixes misrepresented as 69 verified persons")
        if any(str(x).startswith("EXECUTED") for x in cohort.loc[
                cohort.GEO_accession_or_atlas.isin(["GSE204702", "GSE282928"]), "analysis_status"]):
            raise ValueError("Unanalysed prospective external data misrepresented as executed")
        gates = json.loads(require("results/marker_submission_claim_gates.json").read_text())
        if (gates["claims_allowed"]["M3_specific_senescence_cell_identity"] or
            gates["claims_allowed"]["external_author_verified_M3_subtype"] or
            gates["claims_allowed"]["M3_plaque_proximity_or_specific_spatial_mechanism"]):
            raise ValueError("Unverified M3 disease/cellular/spatial claims improperly promoted")
        spatial = json.loads(require("results/main_hypothesis_provenance.json").read_text())
        if spatial["spatial_rna_atac"]["RNA_MERFISH_concordance_supported"] is not False:
            raise ValueError("Unresolved source spatial discordance hidden")
    if strict:
        # The full analysis validator checks authenticated donor, QLF, expression,
        # pathology and external-source integrity rather than CSV presence.
        from validate_crossfit import validate as validate_original_pipeline
        validate_original_pipeline(strict=True)
        if missing:
            raise FileNotFoundError(", ".join(missing))
        receipts = {}
        for name in expected:
            with require(name).open("rb") as handle:
                receipts[name] = hashlib.file_digest(handle, "sha256").hexdigest()
        (RES / "marker_validation_receipt.json").write_text(json.dumps({
            "strict_pass": True,
            "validated_utc": datetime.now(timezone.utc).isoformat(),
            "generated_output_sha256": receipts,
            "biological_senescence_M3_identity_confirmed": False,
            "external_author_M3_subtype_confirmed": False,
            "spatial_M3_plaque_specificity_confirmed": False,
        }, indent=2) + "\n")
    print("marker audit scientific status:", "STRICT PASS (biology remains unvalidated)" if strict else
          ("PENDING " + ", ".join(missing) if missing else "SOURCE-TABLE QC PASS (strict full rerun not requested)"))
    return missing


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--strict", action="store_true")
    validate(args.parse_args().strict)
