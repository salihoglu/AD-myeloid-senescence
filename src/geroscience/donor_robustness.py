"""Conservative study-identity, hypothesis-family, and replication audits.

No observational association is rebranded as a preregistered or causal result.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from geroscience.analysis import ROOT, bh_adjust, markdown_table


def primary_family(audit: pd.DataFrame) -> pd.DataFrame:
    """Single main age+sex-adjusted AD/control SenMayo estimate per site.

    The whole family is a POST-HOC transparent sensitivity analysis in donor-level analysis;
    it is not a prospective confirmatory design for archived exploratory cohorts datasets.
    """
    allowed = {"AD + age + sex", "contrast + age + sex", "disease + age + sex"}
    picked = audit.loc[(audit.signature == "SenMayo") &
                       (audit.contrast == "AD-vs-Control") &
                       audit.model.isin(allowed)].copy()
    if picked.duplicated(["dataset", "region", "contrast", "signature"]).any():
        raise ValueError("Duplicate within-site main contrast; refuse to cherry-pick")
    if len(picked) < 25:
        raise ValueError("Unexpected scarcity of genuine AD/Control region models")
    picked["fdr_posthoc_primary_family"] = bh_adjust(picked.p.to_numpy())
    return picked.sort_values(["dataset", "region"])


def audit_sources() -> pd.DataFrame:
    return pd.DataFrame([
        {"pair": "GSE33000 | GSE44770", "source_relation": "Both Harvard Brain Tissue Resource Center",
         "assay": "Agilent GPL4372-family; matched original bank and overlapping study investigators",
         "known_unique_donors": False, "direct_patient_crosswalk": "unavailable",
         "cross_study_replication_allowed": False,
         "reason": "Donor disjointness not proven; genewise effect rho~0.958 is not proof of unique patients"},
        {"pair": "GSE33000 | GSE84422", "source_relation": "HBTRC vs Mount Sinai Brain Bank",
         "assay": "heterogeneous array technology and sample preparation",
         "known_unique_donors": True, "direct_patient_crosswalk": "not shared by either source",
         "cross_study_replication_allowed": True,
         "reason": "Disease-effect comparison informative but signatures not transferable without technical sensitivity"},
        {"pair": "GSE29378 CA1 | GSE29378 CA3", "source_relation": "Same verified original donors",
         "assay": "one study, two anatomical subdivisions", "known_unique_donors": False,
         "direct_patient_crosswalk": "available within source", "cross_study_replication_allowed": False,
         "reason": "Repeated regions cannot be treated as independent patients"},
        {"pair": "GSE84422 brain regions", "source_relation": "118 verified donors across up to 19 regions",
         "assay": "GPL96/GPL570; anatomical repeats", "known_unique_donors": False,
         "direct_patient_crosswalk": "available within source", "cross_study_replication_allowed": False,
         "reason": "Region-wise estimates share donors; no pooling or label permutation at GSM level"},
        {"pair": "GSE264648 glial cell types", "source_relation": "Three cell classes from the same 17 donors",
         "assay": "single-nucleus 10x pseudobulk", "known_unique_donors": False,
         "direct_patient_crosswalk": "available within source", "cross_study_replication_allowed": False,
         "reason": "Cell types are distinct but donor-level re-use forbids treating them as independent replications"},
    ])


def run() -> None:
    data = ROOT / "results"
    audit = pd.read_csv(data / "all_cohort_signature_audit.csv")
    if len(audit) != 341:
        raise ValueError("Prior source audit was changed without review")
    family = primary_family(audit)
    family.to_csv(data / "posthoc_senmayo_main_family.csv", index=False)
    source = audit_sources()
    source.to_csv(data / "donor_independence_audit.csv", index=False)

    gene = pd.read_csv(data / "expanded_cross_cohort_gene_concordance.csv")
    high = gene.loc[(gene.dataset_a == "GSE33000") & (gene.dataset_b == "GSE44770")]
    if len(high) != 1 or float(high.spearman_rho.iloc[0]) < .9:
        raise ValueError("Original near-duplicate HBTRC effects no longer match this audit")

    glia = pd.read_csv(data / "donor_pseudobulk_signatures.csv")
    glia_senmayo = glia.loc[glia.signature == "SenMayo"].copy()
    controls = pd.read_csv(data / "glial_confounder_sensitivity.csv")
    if len(glia_senmayo) != 3 or controls.cell_type.nunique() != 3:
        raise ValueError("Pseudobulk glial and confounding stages missing")

    stats = pd.DataFrame([
        {"metric": "prior_signature_family_n", "value": len(audit)},
        {"metric": "prior_signature_family_q_lt_005", "value": int((audit.fdr_all_tests < .05).sum())},
        {"metric": "posthoc_main_AdControl_SenMayo_n", "value": len(family)},
        {"metric": "posthoc_main_AdControl_SenMayo_q_lt_005", "value": int((family.fdr_posthoc_primary_family < .05).sum())},
        {"metric": "new_cohort_signatures_q_lt_005_new_family", "value": int((pd.read_csv(
            data / "new_cohort_signature_associations.csv").fdr_new_family < .05).sum())},
        {"metric": "donor_aware_glial_signatures_n", "value": len(glia)},
        {"metric": "donor_aware_glial_signatures_q_lt_005", "value": int((glia.fdr_18_glial_signature_tests < .05).sum())},
    ])
    stats.to_csv(data / "robustness_summary.csv", index=False)

    (ROOT / "reports" / "reproducibility_gap_analysis.md").write_text(
        "# donor-level analysis scientific replication and design-gap audit\n\n"
        "## Original molecular cohort independence\n\n"
        "GSE33000/GSE44770 are not documented as donor-disjoint. Their very high gene\n"
        "effect correlation (rho>0.95) is NOT independent patient-level validation.\n"
        "No pooled prefrontal meta-effect involving both is reported. GSE84422 DLPFC\n"
        "has a near-null SenMayo estimate and is retained prominently.\n\n"
        "## A single, explicitly POST-HOC AD/control main family\n\n"
        "donor-level analysis selects one nontechnical age/sex-adjusted AD-vs-Control SenMayo\n"
        "model per dataset-region and transparently recalculates BH. This rule\n"
        "was written after exploratory cohorts results were examined, and must not be called\n"
        "preregistered confirmation. AD-vs-AsymAD and AD-vs-NonAD remain\n"
        "distinct clinical hypotheses and are excluded from this family.\n\n"
        + markdown_table(stats) + "\n\n"
        "## Orthogonal source and remaining uncertainty\n\n"
        "GSE264648 supports donor-aware microglia/astrocyte/oligodendrocyte\n"
        "analyses, but is itself the already published Fancy et al. 2024 dataset.\n"
        "SEA-AD currently contributes 84 genuine donor metadata records only;\n"
        "its matched expression/ATAC/spatial files were NOT executed.\n"
        "No analysis here measures p16/p21 protein, SA-beta-gal or causal senescence.\n"
        "Donor-adjusted transcription and tissue composition can support or\n"
        "challenge a proxy but cannot prove cellular senescence.\n"
    )
    print(f"donor-level analysis DESIGN AUDIT PASS: {len(family)} post-hoc main models; donor-overlap flags; no pooled pseudoreplication")


if __name__ == "__main__":
    run()
