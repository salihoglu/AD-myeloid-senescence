"""Fail-closed external-evidence analysis scientific output validation; no fictional edgeR completion."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def source(name):
    file = ROOT / name
    if not file.is_file() or file.stat().st_size == 0:
        raise FileNotFoundError(f"Not actually executed: {file}")
    return file


def validate(require_edger: bool = False):
    manifest = json.loads(source("data/extended_source_manifest.json").read_text())
    files = {r["filename"]: r for r in manifest}
    for name in ("GSE160936_RAW.tar", "GSE249315_Raw_Counts.txt.gz",
                 "GSE254205_ad_raw.h5ad.gz",
                 "GSE264648_Fancy_2024_supplementary_data.xlsx",
                 "Saul2022_MOESM4.xlsx", "ReactomePathways.gmt.zip"):
        if name not in files or len(files[name]["sha256"]) != 64:
            raise ValueError(f"Original authentic downloaded external-evidence analysis source not verified: {name}")
    for row in files.values():
        original = ROOT / "data/external" / row["filename"]
        if not original.is_file():
            raise FileNotFoundError(f"Required public original external-evidence analysis source missing: {original.name}. Run 'make download-extended'.")
        if original.stat().st_size != row["size_bytes"]:
            raise ValueError(f"Original GEO source file length changed since SHA verification: {original.name}")

    protein = json.loads(source("results/GSE264648_IMC_provenance.json").read_text())
    assert (protein["n_donors"], protein["n_AD"], protein["n_Control"], protein["n_IMC_ROIs"]) == (20, 10, 10, 80)
    imc = pd.read_csv(source("results/GSE264648_donor_level_IMC_group_tests.csv"))
    assert imc.n_AD_donors.eq(10).all() and imc.n_control_donors.eq(10).all()
    assert imc.q_BH.between(0, 1).all()

    gse160936 = json.loads(source("results/GSE160936_provenance.json").read_text())
    assert gse160936["n_original_donors"] == 12
    assert gse160936["n_source_GSM_donor_regions"] == 24
    assert gse160936["n_gated_regions"] == 24
    meta160 = pd.read_csv(source("results/GSE160936_original_GEO_12donor_24region_metadata.csv"))
    assert meta160.donor.nunique() == 12 and meta160.groupby("donor").region.nunique().eq(2).all()

    human = json.loads(source("results/GSE254205_human_provenance.json").read_text())
    assert human["n_original_human_donors"] == 26 and human["n_original_nuclei"] == 121165
    assert sum(human["original_strata"].values()) == 26
    assert human["microglia_donor_pseudobulks"] >= 20
    hm = pd.read_csv(source("results/GSE254205_human_26donor_original_QC.csv"))
    assert len(hm) == 26 and hm.donor.nunique() == 26
    assert hm.n_original_nuclei.sum() == 121165

    specificity = json.loads(source("results/specificity_source_audit.json").read_text())
    donor = specificity["datasets"][0]
    assert donor["original_libraries"] == 398 and donor["original_donor_labels_in_raw_counts"] == 69
    assert donor["original_publication_reports_donors"] == 67
    assert donor["fraction_input_quantifications_noninteger"] > .1
    assert specificity["datasets"][1]["assays"][0]["n_culture_libraries"] == 9
    assert specificity["datasets"][1]["assays"][1]["n_culture_libraries"] == 8
    evidence = pd.read_csv(source("results/GSE249315_donor_region_paired_stimuli.csv"))
    assert evidence.n_paired_donor_regions.ge(3).all()
    assert (evidence.n_paired_donor_label_clusters <= evidence.n_paired_donor_regions).all()
    assert evidence.n_paired_donor_label_clusters.le(69).all()

    state = pd.read_csv(source("results/MTG_original_donor_DAM_vs_senescence_hypothesis.csv"))
    assert len(state) == 4 and state.n_original_MTG_donors.eq(66).all()
    geo39 = pd.read_csv(source("results/GSE260461_DAM_capture_adjusted_M3_programs.csv"))
    assert geo39.n_original_donors.eq(39).all()
    spatial = json.loads(source("results/main_hypothesis_provenance.json").read_text())
    assert spatial["spatial_rna_atac"]["RNA_MERFISH_concordance_supported"] is False
    assert spatial["spatial_rna_atac"]["n_matched_donors"] == 27
    for i in range(20, 25):
        if not list((ROOT / "figures").glob(f"Fig{i}_*.pdf")):
            raise FileNotFoundError(f"Original-data external-evidence analysis publication figure {i} not generated")

    edgeR = RES / "MTG_M3_vs_other_donor_paired_edger_QLF.csv.gz"
    if edgeR.is_file():
        ql = pd.read_csv(edgeR)
        if not {"gene", "logFC", "PValue", "FDR", "F"} <= set(ql):
            raise ValueError("edgeR output lacks original quasi-likelihood test columns")
        if not (ql.FDR.between(0, 1).all() and len(ql) > 1000):
            raise ValueError("edgeR results are too small or invalid")
        source("results/MTG_M3_edger_camera_gene_set_enrichment.csv")
        source("reports/edger_executed.md")
        status = "executed original donor-paired edgeR QLF + CAMERA"
    else:
        status = "PENDING: original SEA-AD integer pseudobulk and R/Bioconductor edgeR execution"
        if require_edger:
            raise RuntimeError(
                "Strict external-evidence analysis requires actual source-count edgeR. Run "
                "'make setup-r' then 'make download-multiregion' / 'make state' "
                "and 'make edger-paired'. Python marker t tests do NOT replace edgeR.")
    print("external-evidence analysis VALIDATED real source: 12 GSE160936 donors/24 brain regions;"
          " 26 GSE254205 human donors/121,165 nuclei; GSE249315 398 stimulation"
          " libraries; GSE264648 20 donor IMC; 66 SEA-AD MTG donor contrasts.")
    print("edgeR STATUS:", status)
    return status


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-edger", action="store_true")
    args = ap.parse_args()
    validate(args.require_edger)
