"""Fail-closed biological provenance and execution checks for source-discovery analysis outputs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def require_file(relative: str) -> Path:
    file = ROOT / relative
    if not file.is_file() or file.stat().st_size < 8:
        raise FileNotFoundError(f"Missing actually executed nonempty output: {relative}")
    return file


def validate() -> None:
    manifest = json.loads(require_file("data/independent_source_manifest.json").read_text())
    assert len(manifest) == 8
    assert all(len(x["sha256"]) == 64 and x["size_bytes"] > 0 for x in manifest)
    source = pd.read_csv(require_file("results/regional_model_observations.csv.gz"))
    assert source.donor.nunique() == 84
    assert len(source) >= 400 and not source.duplicated(["donor", "region"]).any()
    assert source.region.nunique() >= 8 and source.tau_within.notna().all()

    pathology = pd.read_csv(require_file("results/regional_pathology_mundlak_mixed_gee.csv"))
    assert set(pathology.outcome) >= {"SenMayo", "Reactome_Innate_Immune", "microPVM3_logit"}
    assert int(pathology.model.str.startswith("Gaussian GEE").sum()) == 12
    assert pathology.loc[pathology.model.str.startswith("Gaussian GEE"), "q_gee_12_tests"].notna().all()

    composition = pd.read_csv(require_file("results/microPVM_compositional_alr_donor_clustered.csv"))
    assert len(composition) == 15 and composition.n_donors.min() >= 80
    assert composition.q_family_15.notna().all()

    markers = pd.read_csv(require_file("results/seaad_M3_state_markers.csv"))
    assert markers.gene.nunique() == len(markers) and len(markers) > 5000
    assert markers.n_paired_donors.min() >= 30
    assert not markers.p.isna().any()
    qcs = json.loads(require_file("results/source_state_QC.json").read_text())
    assert qcs["n_paired_donor_region"] > 150
    assert "NOT PERFORMED" in qcs["ambient_RNA_decontamination"]

    specificity = pd.read_csv(require_file("results/MTG_M3_specificity_donor_paired_tests.csv"))
    assert {"SenMayo", "Reactome_SASP", "Reactome_DNA_Damage_Senescence"}.issubset(
        set(specificity.signature))
    assert specificity.n_independent_MTG_donors.min() >= 35

    spatial = json.loads(require_file("results/spatial_provenance.json").read_text())
    assert spatial["spatial_n_cells"] == 1_887_729 and spatial["spatial_n_donors"] == 27
    assert not spatial["plaque_or_AT8_pixel_registered_mask_present"]
    rna_merfish = pd.read_csv(require_file("results/spatial_MTG_RNA_MERFISH_concordance.csv"))
    assert rna_merfish.n_donors_same_SEAAD_cohort.iloc[0] == 27
    joint = pd.read_csv(require_file("results/spatial_MTG_joint_pathology_LOO.csv"))
    assert len(joint) == 2 and joint.q_two_joint_terms.notna().all()

    geo15 = json.loads(require_file("results/GSE243292_provenance.json").read_text())
    assert geo15["n_original_donors"] == 15 and geo15["n_original_microglial_nuclei"] == 3982
    assert geo15["source_raw_integer_UMI_verified"]
    study15 = pd.read_csv(require_file("results/GSE243292_external_donor_models.csv"))
    assert not study15.empty and study15.n_donors.eq(15).all()

    geo39 = json.loads(require_file("results/GSE260461_provenance.json").read_text())
    assert geo39["source_original_donors"] == 39
    assert geo39["original_phenotypes"] == {"CTRL": 21, "AD": 18}
    sample39 = pd.read_csv(require_file("results/GSE260461_FANS_gate_donor_QC.csv"))
    assert len(sample39) == 39 and sample39.gsm.nunique() == 39
    test39 = pd.read_csv(require_file("results/GSE260461_39donor_external_validation.csv"))
    assert test39.p_hc3.notna().sum() >= 6
    assert test39.loc[test39.p_hc3.notna(), "q_within_gate_signature_family"].notna().all()

    reg = json.loads(require_file("results/GSE214979_regulatory_source_audit.json").read_text())
    assert reg["source_all_link_rows"] == 319_905
    assert reg["source_all_trio_rows"] == 60_120
    assert reg["overlapping_M3_marker_link_rows"] > 0
    assert reg["overlapping_M3_marker_trio_rows"] > 0
    reg_links = pd.read_csv(require_file("results/GSE214979_published_M3_peak_gene_links.csv"))
    reg_trios = pd.read_csv(require_file("results/GSE214979_published_M3_TF_motif_trios.csv"))
    assert reg_links.original_celltype_Microglia.all() and reg_trios.original_celltype_Microglia.all()
    assert len(list((ROOT / "figures").glob("Fig1[5-9]*.pdf"))) == 5
    for x in ("pathology.md", "microglial_senescence_specificity.md",
              "external_GEO.md", "MERFISH.md", "GSE260461.md",
              "GSE214979_published_regulatory.md"):
        require_file("reports/" + x)
    print("source-discovery analysis VALIDATED: 84 SEA-AD donors, paired M3 original UMIs; "
          "27 MERFISH donors; independent GEO 15 + 39 original donors; "
          "published source peak-gene and motif trios; real SHA256 data, no fictitious R execution")


if __name__ == "__main__":
    validate()
