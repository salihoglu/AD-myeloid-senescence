"""Single current journal-facing synthesis, generated from genuine analysis outputs.

The manuscript decision is deliberately independent of computational success:
an authentic completed workflow is not external proof of an M3 senescent cell.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from geroscience.analysis import ROOT


RES, REPORTS = ROOT / "results", ROOT / "reports"


def _read_json(name: str) -> dict | None:
    p = RES / name
    return json.loads(p.read_text()) if p.is_file() else None


def _pretty(v: float | None, decimal: int = 3) -> str:
    return f"{v:+.{decimal}g}" if v is not None and np.isfinite(v) else "not estimable"


def journal_synthesis() -> tuple[str, dict]:
    base = _read_json("run_status_manifest.json")
    cohort = _read_json("cohort_eligibility_summary.json")
    markers = _read_json("canonical_marker_provenance.json")
    transfer = _read_json("GSE254205_external_M3_transfer_audit.json")
    robustness = _read_json("external_M3_robustness_provenance.json")
    spatial = _read_json("main_hypothesis_provenance.json")
    qlf = RES / "MTG_M3_vs_other_donor_paired_edger_QLF.csv.gz"
    if not cohort or not markers:
        raise FileNotFoundError("Missing marker audit original-data cohort or prespecified marker audit")
    computed = bool(base and base.get("n_required_outputs_executed") == base.get("n_required_outputs")
                    and base.get("n_required_outputs") == 14 and base.get("required_outputs_present"))
    required_files = ["MTG_score_CAMERA_fry_direction_reconciliation.csv",
                      "M3_DAM_senescence_pathology_conditional.csv",
                      "external_M3_donor_threshold_sensitivity.csv",
                      "M3_heldout_donor_scores.csv"]
    computed &= all((RES / f).is_file() for f in required_files) and qlf.is_file()
    claims_allowed = {
        "source_donor_M3_state_discriminability": bool((RES / "M3_heldout_donor_scores.csv").exists()),
        "source_SenMayo_gene_level_direction": qlf.is_file(),
        "GSE254205_external_putative_M3_prediction": bool(transfer and
            transfer.get("external_transfer_status", "").startswith("EXPLORATORY_PUTATIVE_SUBTYPE")),
        "external_author_verified_M3_subtype": False,
        "M3_specific_senescence_cell_identity": False,
        "M3_plaque_proximity_or_specific_spatial_mechanism": False,
        "causal_M3_DAM_pathology_link": False,
    }
    if spatial and spatial["spatial_rna_atac"].get("RNA_MERFISH_concordance_supported") is not False:
        raise ValueError("Spatial source guard no longer matches original RNA/MERFISH data")
    if cohort["genuine_external_author_annotated_M3_cell_state_validation_cohorts"] != 0:
        raise ValueError("Unsupported external author-labelled state validation has been introduced")
    lines = [
        "# GeroScience AD: marker audit current source-verified submission evaluation", "",
        "This document supersedes earlier earlier source and robustness analyses scientific status snapshots. It is regenerated from the current genuine source outputs; no previously written conclusion is treated as a new experiment.", "",
        "## Outcome and admissible main claim", "",
        "**Candidate article framing:** Disentangling disease-associated microglial activation from senescence-associated transcriptional programs in Alzheimer’s disease: a donor-aware cross-cohort analysis.", "",
        "**Interpretation:** Source Micro-PVM_3 is a transcriptionally distinct DAM-related state, but a senescent microglial cell identity is **not demonstrated**. An observational *reassessment of senescence-RNA specificity*, including a biologically negative conclusion, may be publishable after appropriate wording, figure curation and disclosure.", "",
        f"**Computational output availability:** {'14/14 source-file gates present, with dependent analyses detected' if computed else 'INCOMPLETE in this workspace; a clean code-only clone must run make run-marker-evidence first'}. Source-file existence is not proof that every biological claim is validated.", "",
        "## Fixed contextual source gene evidence (post hoc, descriptive)", "",
        f"The panel includes {markers['n_prespecified_markers']} predefined contextual marker genes, "
        f"of which {markers['n_qlf_tested_markers']} passed original transcriptome QLF filtering; "
        f"{markers['n_qlf_significant_up']} are up and {markers['n_qlf_significant_down']} down at source-wide BH FDR<0.05. "
        "Untested genes stay explicitly missing, never assigned zero effects. This is a post hoc descriptive biological interpretation panel, **not** preregistered confirmation; every listed gene is retained regardless of its effect direction or FDR. GLB1 RNA is not a SA-β-gal functional assay.", "",
        "| Marker | Original donor-paired log2FC (M3−Other) | Original transcriptome-wide BH FDR |",
        "|---|---:|---:|",
    ]
    for marker in ("CDKN2A", "CDKN1A"):
        record = markers[marker]
        marker_q = record["genome_wide_FDR"]
        marker_q_text = f"{marker_q:.3g}" if marker_q is not None else "not estimable"
        lines.append(f"| {marker} | {_pretty(record['log2FC'])} | "
                     f"{marker_q_text} |")
    lines.extend(["", "The opposing p16/p21 RNA directions are not equivalent to demonstrating protein co-expression, irreversible growth arrest or a senescent microglial state. GPNMB/LPL/DAM activation is interpreted separately.", "",
                  "## SenMayo, CAMERA and donor-paired original RNA", ""])
    reconciliation = RES / "MTG_score_CAMERA_fry_direction_reconciliation.csv"
    if reconciliation.is_file():
        data = pd.read_csv(reconciliation)
        row = data.loc[data.signature.eq("SenMayo")]
        if len(row) != 1:
            raise ValueError("No unique frozen source SenMayo test")
        row = row.iloc[0]
        lines.append(f"SenMayo donor-paired M3−Other: {_pretty(row.mean_M3_minus_other_zscore)} "
                     f"(95% CI {_pretty(row.paired_zscore_95CI_low)} to {_pretty(row.paired_zscore_95CI_high)}), "
                     f"within-family BH q={row.paired_score_BH_FDR:.3g}; "
                     f"competitive CAMERA direction={row.camera_competitive_direction}, q={row.camera_competitive_FDR:.3g}. "
                     "Distinct gene-set null hypotheses cannot be reconciled by selecting the significant method post hoc. "
                     "See source gene-wise signs and MTG-only restandardization audit for a complete sensitivity analysis.")
    else:
        lines.append("Not executed in this code-only workspace.")
    lines.extend(["", "## Donor-held-out state model and external validity", "",
                  "- Five-fold marker selection and normalization are conducted **only within training SEA-AD donors**. This is internal M3-versus-other discrimination, not external cell-state validation.",
                  "- GSE254205 original human donors are held out of source training. Without author M3 labels, the transferred state is called **putative M3**. APOE3 AD versus APOE3 controls is a donor-level exploratory test; APOE4 cases are excluded from the disease contrast because matched controls are absent."])
    if transfer and robustness:
        lines.append(f"- GSE254205 original APOE3 disease test: Δ putative-M3 fraction={_pretty(robustness['primary_APOE3_AD_minus_control_delta'])}, "
                     f"donor-level p={robustness['primary_APOE3_p']:.3g}. Negative results must be retained without a beneficial threshold search.")
    lines.extend(["", "## DAM-conditioned regional pathology and spatial guard", "",
                  "- Report within-donor regional tau/Aβ deviations separately from between-donor mean pathology; use donor-clustered standard errors and donor-level leave-one-out sensitivity. Do not infer disease mechanism from a between-donor correlation."])
    if spatial:
        g = spatial["spatial_rna_atac"]
        lines.append(f"- **UNVALIDATED SPATIAL:** original matched RNA–MERFISH correlation rho={g['rho']:.3f}, "
                     f"p={g['p']:.3g}, n={g['n_matched_donors']} donor pairs. Do not claim M3-specific plaque localization or chromatin target identity.")
    lines.extend(["", "## Cohort and provenance limitations", "",
                  "- Original GSE249315: 398 authentic RNA quantifications and 69 unique textual donor prefixes, versus 67 individuals in the publication. The 69→67 identity crosswalk is **unresolved** and is not replaced by guessed alias merges. Noninteger estimated quantifications are never fit using integer-only edgeR models.",
                  "- Original GSE254205 iPSC Aβ and lipid perturbation samples are **culture replicates**, not 17 independent patients; separate from the 26 authentic postmortem donor cohort.",
                  "- GSE260461 (39 donors) supports gene-program transport with source marker-gated microglia, not original author M3 state labels.",
                  "- GSE243292 (15 donors; only two normal) lacks the required donor-matched ARM/homeostatic contrasts. The current empty paired output means **not estimable**, not zero effect.",
                  "- GSE264648 IBA1/p16/GLB1 imaging supports context (20 independent donors), not M3-protein colocalization in the source SEA-AD cells.",
                  "- Screened GSE204702 (human cross-disease microglia) and GSE282928 (human Aβ immunization spatial) are prospective accessions only, **not** downloaded or inferentially analysed in this release. Before use, author subtype labels, overlap, covariates and modality must pass source validation.", "",
                  "## Submission decision", "",
                  "**DO NOT SUBMIT** a manuscript claiming a validated senescent Micro-PVM_3 subtype or specific M3 plaque-associated spatial mechanism. A carefully reframed, reproducible observational analysis with explicit negative and unvalidated findings can be prepared for GeroScience after manuscript/figure revision and full strict rerun.", "",
                  "The *pipeline scientific-integrity pass* and *manuscript-specific biological sufficiency* are separate decisions. See `results/marker_submission_claim_gates.json`, `results/cohort_eligibility_provenance.csv`, and `reports/FIGURE_LEGENDS.md`.", ""])
    summary = {"source_pipeline_required_gate_count": 14,
               "all_source_file_outputs_detected": bool(computed),
               "scientific_manuscript_ready_as_M3_senescence_identity_claim": False,
               "scientific_manuscript_possible_as_observational_reframing": True,
               "claims_allowed": claims_allowed,
               "cohort_eligibility": cohort,
               "summary_caveat": "Only a full original-data run and strict receipt can establish computational execution; unvalidated biology never becomes validated by a strict pass"}
    return "\n".join(lines), summary


def figure_legends() -> str:
    """Submission legends outside PDF panels; n derives from current source."""
    donor_file = RES / "M3_heldout_donor_scores.csv"
    external_file = RES / "external_M3_donor_threshold_sensitivity.csv"
    gene_file = RES / "SenMayo_original_gene_direction_audit.csv"
    regional_file = RES / "M3_DAM_senescence_pathology_conditional.csv"
    donor_n = pd.read_csv(donor_file).donor.nunique() if donor_file.is_file() else "pending"
    ext = pd.read_csv(external_file) if external_file.is_file() else None
    twenty = ext.loc[ext.minimum_gated_nuclei.eq(20)].iloc[0] if ext is not None else None
    gene_n = len(pd.read_csv(gene_file)) if gene_file.is_file() else "pending"
    reg = pd.read_csv(regional_file) if regional_file.is_file() else None
    regional_n = int(reg.n_donors.min()) if reg is not None else "pending"
    regional_obs = int(reg.n_donor_regions.min()) if reg is not None else "pending"
    ext_n = (f"{int(twenty.n_AD_APOE3_donors)} AD and {int(twenty.n_control_APOE3_donors)} control donors"
             if twenty is not None else "primary donor counts pending")
    lines = ["# marker audit suggested figure legends (separate from PDF/PDF panels)", "",
             "These are draft legends for the corresponding real-data PDF figures."
             " Significance is exploratory and manuscript placement must be curated.", "",
             "**Figure 25. Internal donor-held-out M3 gene discriminability.** "
             f"Source SEA-AD middle temporal gyrus, n={donor_n} original matched donors; five-fold "
             "donor-blocked marker re-discovery and training-only scaling. Bars represent M3 minus Other "
             "held-out score per donor, never per nucleus. This validates source discrimination only.", "",
             "**Figure 26. Different SenMayo/DAM gene-set estimands.** Original SEA-AD donor-paired "
             "z-score effect and 95% confidence interval, paired-score BH q, competitive CAMERA "
             "direction and CAMERA BH q. Non-concordant directions are preserved; a CAMERA direction "
             "is not a donor-level effect estimate.", "",
             "**Figure 27. Regional pathology conditioned on microglial DAM activation.** "
             f"n={regional_n} original human donors and {regional_obs} donor-regions. "
             "Coefficient estimates and 95% donor-clustered confidence intervals, pTau/Aβ donor-within "
             "and donor-between terms, DAM19 adjustment, BH q printed next to each outcome. "
             "Regional observations are not independent donors.", "",
             "**Figure 28. Original GSE254205 APOE3-only sensitivity.** "
             f"Primary threshold includes {ext_n}; original patient is the unit. "
             "Black/blue estimates show donor-mean AD−control putative-M3 fraction differences "
             "with donor-bootstrap 95% confidence intervals; nested capture thresholds have "
             "explicit BH-adjusted q and are exploratory. Cells lack true author M3 labels.", "",
             "**Figure 29. Source SenMayo gene-wise direction.** "
             f"Only {gene_n} of the frozen original 125 SenMayo genes survived original "
             "transcriptome-wide QLF filtering. Effects are source donor-paired M3-versus-Other "
             "log2 fold change; vertical coordinate is genome-wide edgeR BH FDR. Gene-wise "
             "signs do not reproduce fry or CAMERA nulls.", "",
             "**Figure 30. Leave-one-original-donor-out robustness of DAM-conditioned SenMayo.** "
             f"Refit after removing all regions of each of {regional_n} donors; no nuclei used "
             "as independent deletion units. Sign flips of near-zero within-donor tau/Aβ "
             "associations are sensitivity warnings, not discovery claims.", "",
             "**Figure 31. Canonical cellular-senescence and DAM markers.** Post hoc fixed biological context panel of p16/CDKN2A, "
             "p21/CDKN1A, lysosomal/nuclear, inflammatory and microglial activation RNA markers; "
             "each dot is the authentic donor-paired original edgeR QLF log2 fold change "
             "and each right-column q is source transcriptome-wide BH FDR. Untested genes "
             "are explicitly marked. Neither RNA expression nor these source-independent "
             "marker families demonstrate p16/p21 protein colocalization or SA-β-gal activity.", "",
             "**Spatial images/plots (historical figures):** RNA–MERFISH agreement is not established "
             "(27 original paired donors); do not select any figure that implies M3-specific "
             "plaque localization as a verified mechanism.", ""]
    return "\n".join(lines)


def main() -> None:
    RES.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    report, gates = journal_synthesis()
    (REPORTS / "MARKER_SCIENTIFIC_STATUS.md").write_text(report)
    (REPORTS / "FIGURE_LEGENDS.md").write_text(figure_legends())
    (RES / "marker_submission_claim_gates.json").write_text(json.dumps(gates, indent=2) + "\n")
    print(json.dumps({"all_output_gates_present": gates["all_source_file_outputs_detected"],
                      "M3_senescence_identity_claim_ready": False}, indent=2))


if __name__ == "__main__":
    main()
