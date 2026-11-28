"""robustness analysis scientific provenance, donor independence and status-gate validator."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def require(filename: str) -> Path:
    path = ROOT / filename
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Genuine original-data analysis not executed: {filename}")
    return path


def validate(strict: bool = False) -> list[str]:
    from validate_donor import validate as old_validate
    # On a clean public GitHub source bundle, not all original raw data will
    # have been downloaded yet. Strict mode requires every genuine source.
    if strict:
        old_validate(require_edger=True)
    else:
        print("robustness analysis preliminary audit; external-evidence analysis raw GEO/edgeR source validation requires --strict")
    missing = []
    for file in ("results/M3_DAM_senescence_pathology_conditional.csv",
                 "results/M3_conditional_provenance.json",
                 "reports/ROBUSTNESS_SCIENTIFIC_STATUS.md"):
        if not (ROOT / file).is_file():
            missing.append(file)
    if (RES / "M3_DAM_senescence_pathology_conditional.csv").is_file():
        result = pd.read_csv(RES / "M3_DAM_senescence_pathology_conditional.csv")
        needed = {"model", "outcome", "predictor", "n_donors", "n_donor_regions",
                  "beta", "ci_low", "ci_high", "p_cluster_donor", "q_BH_within_predictor_family"}
        if not needed <= set(result):
            raise ValueError("robustness analysis conditional test original model fields missing")
        if not result.n_donors.ge(40).all() or not result.n_donor_regions.gt(result.n_donors).all():
            raise ValueError("Pseudoreplicated or undersized regional study")
        if not result.q_BH_within_predictor_family.between(0, 1).all():
            raise ValueError("Invalid donor-clustered significance values")
        if not {"tau_within", "tau_between", "amyloid_within", "amyloid_between"} <= set(result.predictor):
            raise ValueError("Within/between pathology Mundlak model absent")
    annotation = RES / "specificity_source_audit.json"
    if annotation.is_file():
        data = json.loads(annotation.read_text())
        assert data["gene_symbol_mapping"]["gene_ids"] > 40000, "Partial old annotation still in use"
        assert data["datasets"][0]["fraction_original_features_mapped"] >= .65
        assert data["datasets"][0]["fraction_input_quantifications_noninteger"] > .10
        for assay in data["datasets"][1]["assays"]:
            assert assay["fraction_original_features_mapped"] >= .65
    else:
        missing.append(str(annotation.relative_to(ROOT)))
    held = RES / "M3_heldout_donor_scores.csv"
    if held.exists():
        df = pd.read_csv(held)
        if len(df) < 50 or df.donor.duplicated().any() or df.fold.nunique() != 5:
            raise ValueError("Source gene discovery leaked donor identities into validation")
        assert df.n_source_selected_up.ge(10).all() and df.n_source_selected_down.ge(10).all()
        require("results/M3_discovery_validation_audit.json")
    else:
        missing.append(str(held.relative_to(ROOT)))
    cross = RES / "MTG_score_CAMERA_fry_direction_reconciliation.csv"
    if cross.exists():
        data = pd.read_csv(cross)
        if set(data.signature) != {"SenMayo", "DAM19", "Reactome_Cellular_Senescence",
                                   "Reactome_DNA_Damage_Senescence", "Reactome_SASP"}:
            raise ValueError("CAMERA gene sets differ from declared robustness analysis comparison")
        if not (data.paired_score_BH_FDR.between(0,1).all() and data.camera_competitive_FDR.between(0,1).all()):
            raise ValueError("Invalid source FDR values")
        if strict and "fry_selfcontained_FDR" not in data:
            raise ValueError("Self-contained fry missing from robustness analysis direction reconciliation")
    else:
        missing.append(str(cross.relative_to(ROOT)))
    transfer = RES / "GSE254205_external_M3_transfer_audit.json"
    if transfer.exists():
        audit = json.loads(transfer.read_text())
        if strict and not audit["external_transfer_status"].startswith("EXPLORATORY_PUTATIVE_SUBTYPE"):
            raise ValueError("Original source donor-held-out M3 remapping failed: " + audit["external_transfer_status"])
        if audit["external_transfer_status"].startswith("EXPLORATORY"):
            df = pd.read_csv(require("results/GSE254205_external_putative_M3_by_donor.csv"))
            if df.donor.duplicated().any() or df.donor.nunique() != 26:
                raise ValueError("Original external patient labels were not preserved")
    else:
        missing.append(str(transfer.relative_to(ROOT)))
    spatial = RES / "main_hypothesis_provenance.json"
    if spatial.exists():
        guard = json.loads(spatial.read_text())["spatial_rna_atac"]
        assert guard["RNA_MERFISH_concordance_supported"] is False
        assert guard["n_matched_donors"] == 27
    else:
        missing.append(str(spatial.relative_to(ROOT)))
    # Strict mode is an integrity check, not a license to call unannotated
    # external cells M3 or to convert negative disease comparisons to positives.
    genewise = RES / "SenMayo_gene_direction_provenance.json"
    if genewise.exists():
        gene_audit = json.loads(genewise.read_text())
        genes = pd.read_csv(require("results/SenMayo_original_gene_direction_audit.csv"))
        if len(genes) != gene_audit["n_SenMayo_genes_after_original_edgeR_filter"]:
            raise ValueError("Reported original SenMayo source genes do not match executed QLF audit")
        if genes.gene.duplicated().any() or len(genes) < 50:
            raise ValueError("Original SenMayo gene audit invalid")
        if strict and not gene_audit["source_MTG_gene_paired_scores_executed"]:
            raise ValueError("Original MTG UMIs needed to reconstruct gene-level paired-score contradiction")
        if gene_audit["source_MTG_gene_paired_scores_executed"]:
            if not {"mtg_only_mean_paired_gene_zscore", "mtg_only_gene_paired_BH_within_SenMayo"} <= set(genes):
                raise ValueError("Original gene-wise MTG donor paired scores missing")
            if not gene_audit.get("mtg_only_program_mean_reconstruction_verified"):
                raise ValueError("MTG-only donor program mean not cross-validated with gene contributions")
    else:
        missing.append(str(genewise.relative_to(ROOT)))
    ext = RES / "external_M3_robustness_provenance.json"
    if ext.exists():
        ext_audit = json.loads(ext.read_text())
        table = pd.read_csv(require("results/external_M3_donor_threshold_sensitivity.csv"))
        influence = pd.read_csv(require("results/external_M3_leave_one_donor_out.csv"))
        if table.minimum_gated_nuclei.tolist() != [10, 20, 30, 50]:
            raise ValueError("External threshold sensitivity unexpectedly respecified")
        if not table.q_BH_across_four_nested_nucleus_thresholds.between(0,1).all():
            raise ValueError("External donor FDR invalid")
        if not table.donor_bootstrap95CI_low.le(table.donor_bootstrap95CI_high).all():
            raise ValueError("External donor bootstrap intervals invalid")
        if influence.removed_original_donor.duplicated().any() or len(influence) < 10:
            raise ValueError("Missing original independent donor deletion checks")
        original = json.loads(require("results/GSE254205_external_M3_transfer_audit.json").read_text())
        if abs(ext_audit["primary_APOE3_p"] - original["independent_APOE3_AD_vs_control_p_exploratory"]) > 1e-10:
            raise ValueError("GSE254205 original primary negative result was changed")
        if ext_audit["source_classifier_frozen"] is not True:
            raise ValueError("External disease labels are not allowed to retrain the source state classifier")
    else:
        missing.append(str(ext.relative_to(ROOT)))
    design = RES / "model_robustness_provenance.json"
    if design.exists():
        d = pd.read_csv(require("results/conditional_model_design_diagnostics.csv"))
        leave = pd.read_csv(require("results/SenMayo_conditional_leave_one_donor_out.csv"))
        if d.standardized_VIF.isna().any() or not d.design_rank_nonconstant_columns.eq(
                d.n_nonconstant_covariate_columns).all():
            raise ValueError("Original pathology design has singular or incomplete VIF audit")
        if leave.removed_original_donor.nunique() != 84:
            raise ValueError("Not all original source donors were left out exactly once")
        if not leave.n_remaining_independent_donors.eq(83).all():
            raise ValueError("Donor LODO tests pseudoreplicated or partial donor deletion")
    else:
        missing.append(str(design.relative_to(ROOT)))
    if strict and missing:
        raise FileNotFoundError("Source-verified robustness analysis workflow incomplete: " + ", ".join(missing))
    if strict:
        manifest = json.loads(require("results/run_status_manifest.json").read_text())
        if not manifest.get("required_outputs_present"):
            raise ValueError("Strict robustness analysis source outputs not all present; consult current status manifest")
        hashes = {}
        for name, entry in manifest["files"].items():
            source_file = require(entry["filename"])
            with source_file.open("rb") as handle:
                sha = hashlib.file_digest(handle, "sha256").hexdigest()
            if sha != entry["sha256"]:
                raise ValueError(f"Source file changed since robustness analysis manifest creation: {name}")
            hashes[name] = sha
        (RES / "robustness_validation_receipt.json").write_text(json.dumps({
            "strict_pass": True, "validated_utc": datetime.now(timezone.utc).isoformat(),
            "required_file_hashes": hashes,
            "interpretation": "Pass means source execution/integrity; external biological subtype replication and spatial claims remain unvalidated"},
            indent=2) + "\n")
    print("robustness analysis status:", "STRICT PASS" if strict and not missing else
          ("PENDING: " + ", ".join(missing) if missing else "NON-STRICT scientific audit passed"))
    return missing


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--strict", action="store_true")
    validate(args.parse_args().strict)
