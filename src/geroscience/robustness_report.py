"""Single current scientific status, entirely derived from executed source tables.

Absence of any analysis is reported as PENDING, never silently substituted
with legacy source-discovery analysis text or synthetic data.
"""
from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from geroscience.analysis import ROOT

RES, REP = ROOT / "results", ROOT / "reports"


def audit_file(path: str) -> dict:
    file = ROOT / path
    digest = None
    if file.is_file():
        with file.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"exists": file.is_file(), "filename": path, "sha256": digest}


def format_p(row, col="q_BH_within_predictor_family") -> str:
    val = float(getattr(row, col) if hasattr(row, col) else row[col])
    return f"{val:.3g}" if np.isfinite(val) else "NA"


def main():
    RES.mkdir(exist_ok=True)
    REP.mkdir(exist_ok=True)
    required = {
        "original_SEAAD_M3_UMIs": "data/processed/seaad_MTG_M3_other_raw_UMIs.tsv.gz",
        "donor_paired_edgeR_QLF": "results/MTG_M3_vs_other_donor_paired_edger_QLF.csv.gz",
        "competitive_CAMERA": "results/MTG_M3_edger_camera_gene_set_enrichment.csv",
        "selfcontained_fry": "results/MTG_M3_edger_fry_selfcontained.csv",
        "CAMERA_score_reconciliation": "results/MTG_score_CAMERA_fry_direction_reconciliation.csv",
        "donor_heldout_marker_validation": "results/M3_discovery_validation_audit.json",
        "GENCODE_annotation_reanalysis": "results/specificity_source_audit.json",
        "external_M3_remapping": "results/GSE254205_external_M3_transfer_audit.json",
        "DAM_conditioned_pathology": "results/M3_DAM_senescence_pathology_conditional.csv",
        "spatial_concordance_guard": "results/main_hypothesis_provenance.json",
        "IMC_independent_protein": "results/GSE264648_IMC_provenance.json",
        "SenMayo_genewise_direction_audit": "results/SenMayo_gene_direction_provenance.json",
        "external_APOE3_donor_robustness": "results/external_M3_robustness_provenance.json",
        "conditional_model_design_and_donor_influence": "results/model_robustness_provenance.json",
    }
    files = {key: audit_file(value) for key, value in required.items()}
    for key, entry in files.items():
        entry["status"] = "EXECUTED" if entry["exists"] else "PENDING"
    transfer_audit = RES / "GSE254205_external_M3_transfer_audit.json"
    if transfer_audit.exists():
        transfer_status = json.loads(transfer_audit.read_text()).get("external_transfer_status", "")
        if not transfer_status.startswith("EXPLORATORY_PUTATIVE_SUBTYPE"):
            files["external_M3_remapping"]["status"] = "BLOCKED / ABSTAINED"
    if files["donor_paired_edgeR_QLF"]["exists"] and not files["original_SEAAD_M3_UMIs"]["exists"]:
        files["donor_paired_edgeR_QLF"]["status"] = "PRIOR USER R RESULT (REBUILD PENDING)"
    gene_file = RES / "SenMayo_gene_direction_provenance.json"
    if gene_file.exists() and not json.loads(gene_file.read_text()).get("source_MTG_gene_paired_scores_executed"):
        files["SenMayo_genewise_direction_audit"]["status"] = "PARTIAL: QLF ONLY (ORIGINAL UMIs NOT RECHECKED)"
    text = ["# GeroScience AD Senescence — robustness current scientific status",
            "", "**This report supersedes historical source-discovery analyses narrative summaries.** "
            "Results are actual outputs, not proof of cellular senescence or a microglial mechanism.", "",
            "## Completion of the original analytical pipeline", "",
            "| Analysis | Execution in this workspace | Output |", "|---|---|---|"]
    for key, entry in files.items():
        text.append(f"| {key.replace('_', ' ')} | {entry['status']} | `{entry['filename']}` |")
    text += ["", "## Main falsifiable hypothesis and guards", "",
             "**H1:** Micro-PVM_3 reflects disease-associated activation; its RNA-level "
             "senescence component must be shown independent of DAM, technical covariates "
             "and regional pathology before claiming senescence specificity.", "",
             "### SenMayo score versus CAMERA", ""]
    reconciliation = RES / "MTG_score_CAMERA_fry_direction_reconciliation.csv"
    if reconciliation.exists():
        data = pd.read_csv(reconciliation)
        text += ["| Set | Paired mean M3−Other (z) | Paired-score FDR | CAMERA direction | CAMERA FDR | Direction mismatch |",
                 "|---|---:|---:|---|---:|---|"]
        for row in data.itertuples(index=False):
            text.append(f"| {row.signature} | {row.mean_M3_minus_other_zscore:+.3f} | {row.paired_score_BH_FDR:.3g} | {row.camera_competitive_direction} | {row.camera_competitive_FDR:.3g} | {row.discordance_direction} |")
        text.append("\nCAMERA is **competitive** relative-to-background enrichment; the paired-score null is a within-donor mean z-score of a predefined gene set. Different signs do not imply interchangeable estimands. Self-contained fry is reported separately. The original source-discovery analysis donor score standardized genes jointly across all SEA-AD regions before subsetting MTG, whereas QLF/CAMERA fit MTG only.\n")
        if "mtg_only_paired_FDR" in data:
            text.extend(["**Matched-MTG gene-universe sensitivity** (original MTG UMI counts; genes filtered by executed edgeR QLF):", "",
                         "| Signature | MTG-only mean paired z-score | FDR | Sign changes relative to original pooled-region scaling |",
                         "|---|---:|---:|---|"])
            for row in data.itertuples(index=False):
                text.append(f"| {row.signature} | {row.mtg_only_paired_mean_zscore:+.3f} | {row.mtg_only_paired_FDR:.3g} | {row.source_MTG_restandardization_changes_sign} |")
    else:
        text.append("**PENDING:** genuine edgeR/CAMERA/fry output, execute `make edger-paired` followed by `make reconcile`. Do not infer concordance from absent data.\n")
    if gene_file.exists():
        gene_audit = json.loads(gene_file.read_text())
        text.extend(["### Original SenMayo gene-level direction decomposition", "",
                     f"The original fixed SenMayo source has {gene_audit['n_original_SenMayo_genes']} genes; "
                     f"{gene_audit['n_SenMayo_genes_after_original_edgeR_filter']} survived the source MTG edgeR filter. "
                     f"Of those, **{gene_audit['n_QLF_positive_log2FC']} positive** and "
                     f"**{gene_audit['n_QLF_negative_log2FC']} negative** log2FC; genome-wide QLF FDR<0.05: "
                     f"{gene_audit['n_QLF_positive_transcriptome_FDR_lt_0_05']} positive and "
                     f"{gene_audit['n_QLF_negative_transcriptome_FDR_lt_0_05']} negative. "
                     "Mixed per-gene effects establish neither a globally elevated senescence state nor an error in fry/CAMERA.\n"])
        if gene_audit["source_MTG_gene_paired_scores_executed"]:
            text.append(f"The original MTG-only donor-paired score reconstructs to "
                        f"{gene_audit['mean_paired_SenMayo_zscore']:+.4f} from single-gene contributions "
                        "(directly checked against original robustness analysis program score).\n")
        else:
            text.append("**PENDING source count-level recheck:** original MTG UMI table is absent here; "
                        "QLF gene-direction counts are genuine, but per-gene donor-paired standardized scores "
                        "must be regenerated on the full local dataset.\n")
    markers = RES / "M3_discovery_validation_audit.json"
    if markers.exists():
        summary = json.loads(markers.read_text())
        text.append(f"**Original donor-held-out marker validation:** {summary['n_original_independent_heldout_donors']} unique donors scored once; "
                    f"positive paired difference in {summary['positive_heldout_fraction']:.1%}; "
                    f"Wilcoxon p={summary['p_wilcoxon_heldout']:.3g}. This is **internal**, not an external disease cohort.\n")
    else:
        text.append("**Internal M3 marker validation pending:** execute `make crossfit`. Previous source-discovery analysis marker plots are source discovery, not independent validation.\n")
    specificity = RES / "specificity_source_audit.json"
    if specificity.exists():
        audit = json.loads(specificity.read_text())
        if audit.get("gene_symbol_mapping", {}).get("gene_ids", 0) > 40000:
            text.append("**GEO gene mapping corrected:** GENCODE v46 full GRCh38 Ensembl mapping; previous Fancy S3 partial mapping is retained only for concordance audit. GSE249315 includes non-integer estimated counts, so only exploratory program tests are performed. GSE254205 iPSC contrasts are cultures, not human donor replication.\n")
        else:
            text.append("**Gene mapping NOT YET VERIFIED:** prior partial mapping may still contaminate exported results.\n")
    transfer = RES / "GSE254205_external_M3_transfer_audit.json"
    if transfer.exists():
        audit = json.loads(transfer.read_text())
        text.append(f"**External subtype-label transfer:** {audit['external_transfer_status']}. "
                    "GSE254205 has no author-provided M3 labels; any cell labels remain *putative* even if the source-held-out gate passes.\n")
        if audit["external_transfer_status"].startswith("EXPLORATORY"):
            text.append(f"**APOE3-matched donor-level disease contrast (exploratory):** "
                        f"{audit.get('independent_APOE3_AD_vs_control_n_AD', 'NA')} AD versus "
                        f"{audit.get('independent_APOE3_AD_vs_control_n_control', 'NA')} controls; "
                        f"Mann–Whitney p={audit.get('independent_APOE3_AD_vs_control_p_exploratory', float('nan')):.3g}. "
                        "A source classifier passing held-out quality gates does NOT establish an external AD phenotype.\n")
    else:
        text.append("**External subtype-label transfer PENDING:** gene-program association cannot be called state replication.\n")
    robustness = RES / "external_M3_donor_threshold_sensitivity.csv"
    if robustness.exists():
        sub = pd.read_csv(robustness)
        text.extend(["**External nucleus-capture minimum sensitivity** (original APOE3 donors, no cell-level pseudoreplication):", "",
                     "| Min. microglial nuclei/donor | AD donors | Control donors | Δ patient-mean M3 fraction (donor-bootstrap 95% CI) | p | BH q |",
                     "|---:|---:|---:|---:|---:|---:|"])
        for row in sub.itertuples(index=False):
            text.append(f"| {row.minimum_gated_nuclei} | {row.n_AD_APOE3_donors} | {row.n_control_APOE3_donors} | "
                        f"{row.AD_minus_control_donor_mean_fraction:+.3f} ({row.donor_bootstrap95CI_low:+.3f}, "
                        f"{row.donor_bootstrap95CI_high:+.3f}) | {row.p_Mann_Whitney_donor:.3g} | "
                        f"{row.q_BH_across_four_nested_nucleus_thresholds:.3g} |")
        text.append("\nAPOE4 AD donors have no matching APOE4 healthy controls; pooled unadjusted disease contrasts are not estimable as independent of genotype.\n")
    text += ["", "### DAM-adjusted regional tau/Aβ (between versus within)", ""]
    path = RES / "M3_DAM_senescence_pathology_conditional.csv"
    if path.exists():
        table = pd.read_csv(path)
        focus = table[(table.model == "local_within_between") &
                      (table.outcome.isin(["SenMayo", "Reactome_SASP"]))]
        text += ["| Outcome | Exposure | Adjusted beta (95% CI) | Clustered FDR | Donors / donor-regions |",
                 "|---|---|---:|---:|---:|"]
        for row in focus.itertuples(index=False):
            text.append(f"| {row.outcome} | {row.predictor} | {row.beta:+.3g} ({row.ci_low:+.3g}, {row.ci_high:+.3g}) | {format_p(row)} | {row.n_donors} / {row.n_donor_regions} |")
        text.append("\nBetween-donor mean uses all measured original donor regions **before** selecting eligible M3 RNA regions. Within-donor deviations are based on these original regional measurements. Donor-clustered robust SE; nonrandomized association, not causal mediation.\n")
    else:
        text.append("**PENDING:** original quantitative regional pathology + DAM-conditioned model.\n")
    diag_path = RES / "model_robustness_provenance.json"
    if diag_path.exists():
        d = json.loads(diag_path.read_text())
        text.append(f"**Conditional model design audit:** standardized maximum condition number "
                    f"{d['max_standardized_condition_number']:.2f} and maximum VIF "
                    f"{d['max_standardized_VIF']:.2f}. Raw design condition numbers "
                    "reflect predictor scaling and must not be interpreted alone.\n")
        lodo = RES / "SenMayo_conditional_leave_one_donor_out.csv"
        if lodo.exists():
            infl = pd.read_csv(lodo).groupby('predictor').agg(
                donors_flip=('sign_flips_from_full_cohort', 'sum'),
                min_beta=('beta_without_donor', 'min'),
                max_beta=('beta_without_donor', 'max')).reset_index()
            text.extend(["**Leave-one-original-donor-out sensitivity of SenMayo local model** (all regions from one donor removed):", "",
                         "| Predictor | Direction flips across 84 removals | β range |",
                         "|---|---:|---:|"])
            for row in infl.itertuples(index=False):
                text.append(f"| {row.predictor} | {int(row.donors_flip)} | {row.min_beta:+.4g} to {row.max_beta:+.4g} |")
            text.append("\nA direction flip for a null/near-zero within-donor coefficient is a sensitivity warning, not positive evidence of a mechanism.\n")
    sp = RES / "main_hypothesis_provenance.json"
    if sp.exists():
        spatial = json.loads(sp.read_text()).get("spatial_rna_atac", {})
        text.append(f"**UNVALIDATED SPATIAL MECHANISM:** matched RNA–MERFISH concordance rho={spatial.get('rho', 'NA')}, "
                    f"p={spatial.get('p', 'NA')}, n={spatial.get('n_matched_donors', 'NA')}. "
                    "The M3 plaque-proximity and M3-specific TF/ATAC mechanistic claims are unsupported.\n")
    text += ["", "### Protein evidence is contextual, not an M3-specific validation", "",
             "GSE264648 original imaging-mass-cytometry IBA1/p16/GLB1 analysis uses 20 separate donors "
             "(10 AD, 10 control). IBA1-positive microglia cannot be mapped to SEA-AD M3 cells "
             "across unpaired donors. ROI-level measurements are averaged before donor inference.", "",
             "## Source independence and reproducibility", "",
             "- Do not pool SEA-AD regions as independent donors; do not treat iPSC replicates as 26 people.",
             "- GSE249315 has 69 text donor prefixes whereas the publication lists 67 persons. IDs are not guessed/merged.",
             "- The source-FDR-significant M3 marker gene list cannot be validated in the same donors on which it was discovered; see robustness analysis donor-holdout.",
             "- Ambient RNA correction without empty droplets is not claimed; nuclei QC sensitivities remain observational.",
             "- Prior `reports/*` / `reports/*` are chronological snapshots; this is the only current synthesis.",
             "- Strict scientific completion requires `make validate-robustness-strict`; a generated report does not imply a full run.", ""]
    (REP / "ROBUSTNESS_SCIENTIFIC_STATUS.md").write_text("\n".join(text) + "\n")
    receipt = RES / "robustness_validation_receipt.json"
    validated = False
    if receipt.is_file():
        previous = json.loads(receipt.read_text())
        validated = (previous.get("strict_pass") is True and
                     previous.get("required_file_hashes") ==
                     {name: item["sha256"] for name, item in files.items()})
    report = {"created_utc": datetime.now(timezone.utc).isoformat(),
              "python": platform.python_version(), "files": files,
              "n_required_outputs_executed": sum(e["status"] == "EXECUTED" for e in files.values()),
              "n_required_outputs": len(files),
              "required_outputs_present": all(e["status"] == "EXECUTED" for e in files.values()),
              "strict_fully_executed": validated,
              "strict_validation_receipt_current": validated,
              "validation_note": "Manifest creation is NOT strict scientific validation; run make validate-robustness-strict"}
    (RES / "run_status_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"executed": report["n_required_outputs_executed"],
                      "required": report["n_required_outputs"], "strict_fully_executed": report["strict_fully_executed"]}, indent=2))


if __name__ == "__main__":
    main()
