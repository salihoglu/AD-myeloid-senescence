"""Fail-closed validation of new authentic source and executed analyses."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from download_multiregion import SOURCES, sha256

ROOT = Path(__file__).resolve().parents[1]
results = ROOT / "results"
manifest = json.loads((ROOT / "data/multiregion_source_manifest.json").read_text())
assert len(manifest) == len(SOURCES) == 4
assert set(x["filename"] for x in manifest) == set(SOURCES)
for row in manifest:
    name = row["filename"]
    assert row["sha256"] == SOURCES[name][1] == sha256(ROOT / "data/external" / name)
    assert row["size_bytes"] == (ROOT / "data/external" / name).stat().st_size

qc = pd.read_csv(results / "seaad_source_qc.csv")
assert len(qc) == 1
assert qc.loc[0, "n_source_donors"] == 84
assert qc.loc[0, "n_source_nuclei_immune"] == 240651
assert qc.loc[0, "n_source_brain_regions"] == 10
assert qc.loc[0, "n_original_genes"] == 36601
clinical = pd.read_csv(results / "seaad_micro_donor_region_metadata.csv")
assert len(clinical) == qc.loc[0, "n_micro_donor_region_libraries"]
assert clinical.donor.nunique() == 84 and clinical.region.nunique() == 10
assert not clinical.duplicated(["donor", "region"]).any()
assert clinical.n_nuclei.sum() == qc.loc[0, "n_source_micro_PVM_nuclei"]
assert set(clinical.adnc_numeric) == {0, 1, 2, 3}

assoc = pd.read_csv(results / "seaad_multiregion_signature_associations.csv")
assert len(assoc) == 140 and set(assoc.outcome) == {"adnc_numeric", "braak_numeric"}
assert assoc.groupby("outcome").size().eq(70).all()
assert assoc["n_donors"].le(84).all() and assoc.region.nunique() == 10
assert assoc[["p", "p_hc3", "fdr_endpoint_family", "fdr_hc3_endpoint_family"]].apply(
    lambda col: col.between(0, 1)).all().all()
assert ((assoc.ci_low <= assoc.beta) & (assoc.beta <= assoc.ci_high)).all()
for _, subgroup in assoc.groupby("outcome"):
    order = np.argsort(subgroup.p.to_numpy())
    assert np.diff(subgroup.fdr_endpoint_family.to_numpy()[order]).min() >= -1e-10

mtg = pd.read_csv(results / "seaad_designated_MTG_primary.csv")
assert len(mtg) == 1 and mtg.loc[0, "n_donors"] == 84
assert mtg.loc[0, "region"] == "MTG" and mtg.loc[0, "signature"] == "SenMayo"
assert mtg.loc[0, "outcome"] == "adnc_numeric"
assert 0 < mtg.loc[0, "p_freedman_lane_999"] <= 1
assert mtg.loc[0, "bootstrap_valid_replicates"] >= 900
assert not bool(mtg.loc[0, "historically_preregistered"])
loo = pd.read_csv(results / "seaad_MTG_donor_leave_one_out.csv")
assert len(loo) == 84 and loo.excluded_donor.is_unique
assert loo.n_remaining_donors.eq(83).all()
gene = pd.read_csv(results / "seaad_MTG_gene_differential_expression.csv.gz")
assert gene.gene.is_unique and len(gene) >= 15000
assert gene.fdr_MTG_genes.between(0, 1).all()
subtype = pd.read_csv(results / "seaad_regional_captured_subtype_models.csv")
assert len(subtype) == 60 and subtype.region.nunique() == 10
assert set(subtype.supertype.str.startswith("Micro-PVM")) == {True}
assert subtype[["p", "p_hc3", "fdr_captured_subtype_family",
                "fdr_hc3_captured_subtype_family"]].apply(
    lambda c: c.between(0, 1)).all().all()
focused = pd.read_csv(results / "seaad_MTG_microPVM3_posthoc_focused.csv")
assert len(focused) == 1 and focused.loc[0, "n_donors"] == 84
assert focused.loc[0, "supertype"] == "Micro-PVM_3-SEAAD"
assert bool(focused.loc[0, "selected_posthoc_from_subtype_family"])
assert not bool(focused.loc[0, "preregistered"])
assert focused.loc[0, "bootstrap_valid_replicates"] >= 900
sub_loo = pd.read_csv(results / "seaad_MTG_microPVM3_posthoc_LOO.csv")
assert len(sub_loo) == 84 and sub_loo.excluded_donor.is_unique
assert sub_loo.n_remaining_donors.eq(83).all()

qc_geo = pd.read_csv(results / "gse214979_source_qc.csv")
assert qc_geo.loc[0, "n_nuclei"] == 105332
assert qc_geo.loc[0, "independent_donors"] == 15
assert qc_geo.loc[0, "RNA_genes"] == 36601
assert qc_geo.loc[0, "ATAC_peaks"] == 150614
geo_clinical = pd.read_csv(results / "gse214979_source_donor_clinical.csv")
assert len(geo_clinical) == 15 and geo_clinical.original_donor_id.is_unique
audit = pd.read_csv(results / "gse214979_nonidentifiability_audit.csv")
assert audit.loc[0, "AD_BA46_donors"] == 7 and audit.loc[0, "control_BA46_donors"] == 1
assert not bool(audit.loc[0, "identifiable_region_stratified_AD_effect"])
assert not bool(audit.loc[0, "AD_case_control_model_in_primary_replication"])
pair = pd.read_csv(results / "gse214979_matched_rna_atac_correlations.csv")
assert len(pair) >= 9 and set(pair.cell_type) == {"Microglia", "Astrocytes", "Oligodendrocytes"}
assert pair.n_original_donors.between(14, 15).all() and pair.n_paired_gene_loci.ge(10).all()
assert pair.loc[pair.cell_type == "Microglia", "n_original_donors"].eq(14).all()
assert pair[["p_nominal", "fdr_cross_modality_family"]].apply(
    lambda col: col.between(0, 1)).all().all()
assert not pair.disease_inference_allowed.any()
for fig in ("Fig12_SEAAD_micro_multiregion", "Fig13_GSE214979_RNA_ATAC_pairing",
            "Fig14_SEAAD_MicroPVM3_captured_state"):
    for extension in ("png", "pdf", "tiff"):
        assert (ROOT / "figures" / f"{fig}.{extension}").stat().st_size > 5000
print("multiregion analysis REAL-DATA VALIDATION PASSED: 84 SEAAD donors, 15 GSE214979 donors, paired RNA/ATAC, audit checks")
