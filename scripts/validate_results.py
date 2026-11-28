"""Check real-data artifact integrity and biological-unit reporting invariants."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
coh = pd.read_csv(ROOT / "results/cohort_counts.csv")
assert set(coh.dataset) == {"GSE48350", "GSE5281"}
assert set(coh.columns) >= {"donors_verified", "independent_samples_assumed"}
assert coh.loc[coh.dataset == "GSE5281", "donors_verified"].isna().all(), "Never assert unverified donor counts"
assert (coh.AD + coh.control == coh.samples_age_65_plus).all()
assert (coh.loc[coh.dataset == "GSE48350", "donors_verified"] ==
        coh.loc[coh.dataset == "GSE48350", "samples_age_65_plus"]).all()
signature = pd.read_csv(ROOT / "results/signature_associations.csv")
assert signature.shape[0] >= 30
assert signature[["p", "fdr_all_signature_tests"]].apply(lambda col: col.between(0, 1)).all().all()
assert np.isfinite(signature[["beta", "ci_low", "ci_high"]].to_numpy()).all()
assert (signature.ci_low <= signature.beta).all() and (signature.beta <= signature.ci_high).all()
pools = pd.read_csv(ROOT / "results/GSE138852_pool_celltype_counts.csv")
assert pools.n_nuclei.sum() == 13214
assert pools.pool.nunique() == 6
assert set(pools.condition) == {"AD", "Control"}
descriptive = pd.read_csv(ROOT / "results/GSE138852_celltype_descriptive_deltas.csv")
assert descriptive.statistical_p.isna().all(), "Unsupported biological P values in donor-pooled scRNA data"
assert not descriptive.cell_type.isin(["doublet", "unID"]).any()

# Source-to-analysis identity audit for the three new studies.
expanded_meta = {}
for acc, original, unit_count in [("GSE118553", 401, 352), ("GSE33000", 624, 624),
                                   ("GSE44770", 230, 230)]:
    m = pd.read_csv(ROOT / "results" / f"{acc}_analysis_metadata.csv")
    assert len(m) == unit_count, f"Unexpected {acc} biological-unit count"
    assert m.unit_id.is_unique, f"Duplicated analysis units in {acc}"
    assert m.n_source_gsms.sum() == original
    assert m.groupby(["donor", "region"]).size().max() == 1, "Donor pseudoreplication"
    expanded_meta[acc] = m
source118 = pd.read_csv(ROOT / "results/GSE118553_source_gsm_metadata.csv")
assert len(source118) == 401 and source118.gsm.is_unique
assert source118.donor.nunique() == 112
assert set(source118.group) == {"AD", "Control", "AsymAD"}
assert expanded_meta["GSE118553"].n_source_gsms.gt(1).any()
assert (expanded_meta["GSE33000"].group == "Excluded_HD").sum() == 157
assert (expanded_meta["GSE44770"].group == "AD").sum() == 129
qc = pd.read_csv(ROOT / "results/expanded_source_qc.csv")
assert set(qc.dataset) == set(expanded_meta)
assert (qc.probes_original - qc.probes_removed_any_nonfinite == qc.probes_complete).all()
assert set(qc.imputation) == {"none"}
expanded = pd.read_csv(ROOT / "results/expanded_signature_associations.csv")
assert set(expanded.dataset) == set(expanded_meta)
assert expanded.shape[0] >= 35
assert (expanded.n == expanded.n_exposed + expanded.n_reference).all()
assert expanded[["p", "fdr_expanded_family"]].apply(lambda c: c.between(0, 1)).all().all()
assert (expanded.ci_low <= expanded.beta).all() and (expanded.beta <= expanded.ci_high).all()
assert not expanded.contrast.str.contains("HD").any()
audit = pd.read_csv(ROOT / "results/all_cohort_signature_audit.csv")
assert len(audit) == len(expanded) + len(signature) == 95
assert set(audit.source_stage) == {"initial", "expanded"}
assert np.isfinite(audit[["p", "fdr_all_exploratory_tests"]]).all().all()
order = np.argsort(audit.p.to_numpy())
assert (np.diff(audit.fdr_all_exploratory_tests.to_numpy()[order]) >= -1e-12).all()
cor = pd.read_csv(ROOT / "results/expanded_cross_cohort_gene_concordance.csv")
assert len(cor) == 3 and (cor.shared_genes >= 5000).all()
meta = pd.read_csv(ROOT / "results/expanded_frontal_exploratory_meta.csv")
assert len(meta) == 4 and set(meta.n_cohorts) == {2, 3}

manifest = json.loads((ROOT / "data/manifest.json").read_text())
provenance = json.loads((ROOT / "results/provenance.json").read_text())
assert len(manifest) == 22
for entry in manifest:
    assert entry["sha256"] == provenance["input_sha256"][entry["filename"]]
# Third-wave source authenticity and observed independent biological unit audits.
third = pd.read_csv(ROOT / "results/new_cohort_signature_associations.csv")
assert third.shape[0] >= 120
assert set(third.dataset) == {"GSE84422", "GSE29378", "GSE1297", "GSE36980"}
assert third[["p", "p_hc3", "fdr_new_family", "fdr_new_hc3_family"]].apply(
    lambda col: col.between(0, 1)).all().all()
assert (third.ci_low <= third.beta).all() and (third.beta <= third.ci_high).all()
assert not third.contrast.str.contains("Possible|HD").any()
assert set(third.loc[third.dataset == "GSE36980", "contrast"]) == {"AD-vs-NonAD"}
new_qc = pd.read_csv(ROOT / "results/new_cohort_source_qc.csv")
assert len(new_qc) == 5 and new_qc.source_gsms.sum() == 1227
assert (new_qc.source_probes - new_qc.probes_excluded_missing == new_qc.probes_complete).all()
assert set(new_qc.imputation) == {"none"}
clinical_new = pd.read_csv(ROOT / "results/new_cohort_audit_metadata.csv")
assert len(clinical_new) == 1227
assert clinical_new.gsm.is_unique
assert clinical_new.groupby(["dataset", "donor", "region"]).size().max() == 1
msbb = clinical_new.loc[clinical_new.dataset == "GSE84422"]
assert len(msbb) == 1053 and msbb.donor.nunique() == 118
assert msbb.age.ge(65).sum() == 1007
assert set(msbb.group) == {"Control", "AD", "ExcludedPossible"}
assert clinical_new.loc[clinical_new.dataset == "GSE29378", "donor"].nunique() == 33
assert clinical_new.loc[clinical_new.dataset == "GSE1297", "donor"].nunique() == 31
assert len(clinical_new.loc[clinical_new.dataset == "GSE36980"]) == 80
audit = pd.read_csv(ROOT / "results/all_cohort_signature_audit.csv")
assert len(audit) == len(signature) + len(expanded) + len(third) == 341
order = np.argsort(audit.p.to_numpy())
assert (np.diff(audit.fdr_all_tests.to_numpy()[order]) >= -1e-12).all()
gene_concordance = pd.read_csv(ROOT / "results/cross_study_gene_concordance.csv")
assert len(gene_concordance) == 7 and (gene_concordance.n_shared_genes >= 5000).all()
assert gene_concordance.spearman_effect_rho.between(-1, 1).all()
assert len(pd.read_csv(ROOT / "results/hippocampal_cross_study_context.csv")) == 6
assert len(pd.read_csv(ROOT / "results/frontal_cross_study_context.csv")) == 5

for name in ["Fig1_senmayo_regional_forest", "Fig2_sample_counts", "Fig3_GSE138852_celltype_descriptive",
             "Fig4_expanded_senmayo_forest", "Fig5_asymad_senmayo_contrasts",
             "Fig6_GSE84422_braak_forest", "Fig7_new_hippocampal_cohorts",
             "Fig8_cross_study_heterogeneity"]:
    for extension in ("pdf", "tiff", "png"):
        f = ROOT / "figures" / (name + "." + extension)
        assert f.is_file() and f.stat().st_size > 1000, f
print("REAL-DATA VALIDATION: PASS — authentic source hashes, metadata, samples, P values and figure artifacts")

# analysis genuine independent-donor pseudobulk + source-conditional interpretation.
from download_seaad import EXPECTED, sha256

extra = json.loads((ROOT / "data/seaad_source_manifest.json").read_text())
assert len(extra) == len(EXPECTED) == 8
for source in extra:
    name = source["filename"]
    assert name in EXPECTED and source["sha256"] == EXPECTED[name]
    assert sha256(ROOT / "data/raw" / name) == EXPECTED[name]
counts = pd.read_csv(ROOT / "results/pseudobulk_source_qc.csv")
assert len(counts) == 3 and set(counts.cell_type) == {"microglia", "astrocytes", "oligodendrocytes"}
assert counts.n_source_nuclei.sum() == 89771
assert counts.n_original_libraries.eq(49).all() and counts.n_original_donors.eq(17).all()
assert counts.n_AD_donors.eq(9).all() and counts.n_control_donors.eq(8).all()
scores = pd.read_csv(ROOT / "results/donor_signature_scores.csv")
assert scores.donor.nunique() == 17
assert scores.groupby(["cell_type", "signature"]).size().eq(17).all()
donor_results = pd.read_csv(ROOT / "results/donor_pseudobulk_signatures.csv")
assert len(donor_results) == 18 and donor_results.n_donors.eq(17).all()
assert donor_results.n_AD.eq(9).all() and donor_results.n_control.eq(8).all()
assert donor_results[["p", "p_hc3", "fdr_18_glial_signature_tests", "fdr_18_hc3_tests",
           "p_random_genes"]].apply(lambda c: c.between(0, 1)).all().all()
assert (donor_results.ci_low <= donor_results.beta).all() and (donor_results.beta <= donor_results.ci_high).all()
order = np.argsort(donor_results.p.to_numpy())
assert (np.diff(donor_results.fdr_18_glial_signature_tests.to_numpy()[order]) >= -1e-12).all()
region = pd.read_csv(ROOT / "results/regional_donor_signatures.csv")
assert region.brain_region.nunique() == 3 and region.cell_type.nunique() == 3
assert region.n_distinct_donors.le(17).all()
clinical = pd.read_csv(ROOT / "results/cell_type_composition_by_donor_region.csv")
assert len(clinical) == 49 and clinical.donor.nunique() == 17
assert (clinical.n_all_nuclei > 0).all()
assert clinical.n_all_nuclei.sum() == 203970
composition = pd.read_csv(ROOT / "results/cell_type_composition_by_donor.csv")
assert len(composition) == 17 and composition.donor.is_unique
for name in ["microglia", "astrocytes", "oligodendrocytes"]:
    assert composition[f"fraction_{name}"].between(0, 1).all()
captured = pd.read_csv(ROOT / "results/cell_type_composition_associations.csv")
assert set(captured.cell_type) == {"Astro", "Exc", "Inh", "Micro", "OPC", "Oligo", "Vasc"}
assert captured.n_donors.eq(17).all() and captured.n_source_nuclei.sum() == 203970
assert captured[["p", "p_hc3", "fdr_7_cell_fractions"]].apply(
    lambda c: c.between(0, 1)).all().all()
assert (captured.ci_low <= captured.beta_log_odds_fraction).all()
assert (captured.beta_log_odds_fraction <= captured.ci_high).all()
assert (np.diff(captured.fdr_7_cell_fractions.to_numpy()[
    np.argsort(captured.p.to_numpy())]) >= -1e-12).all()
sen = pd.read_csv(ROOT / "results/glial_confounder_sensitivity.csv")
assert len(sen) == 30 and sen.cell_type.nunique() == 3
de = pd.read_csv(ROOT / "results/glial_differential_expression.csv.gz")
assert de.cell_type.nunique() == 3 and de.groupby("cell_type").size().ge(10000).all()
assert de[["p", "fdr_within_cell_type"]].apply(lambda c: c.between(0, 1)).all().all()
seaad = pd.read_csv(ROOT / "results/seaad_donor_metadata_catalog.csv")
assert len(seaad) == 84 and seaad.donor_id.is_unique
family = pd.read_csv(ROOT / "results/posthoc_senmayo_main_family.csv")
assert len(family) >= 25 and not family.duplicated(["dataset", "region"]).any()
assert set(family.contrast) == {"AD-vs-Control"} and set(family.signature) == {"SenMayo"}
ind = pd.read_csv(ROOT / "results/donor_independence_audit.csv")
assert not ind.loc[ind.pair == "GSE33000 | GSE44770", "cross_study_replication_allowed"].iloc[0]
influence = pd.read_csv(ROOT / "results/donor_influence_bootstrap.csv")
deleted = pd.read_csv(ROOT / "results/donor_leave_one_out_detail.csv")
assert len(influence) == 18 and len(deleted) == 18 * 17
assert influence.n_unique_donors.eq(17).all() and influence.n_AD.eq(9).all()
assert influence.n_control.eq(8).all()
assert influence.bootstrap_draws_requested.eq(1000).all()
assert influence.bootstrap_draws_valid.ge(900).all()
assert influence.loo_sign_flip_count.between(0, 17).all()
assert influence.bootstrap_fraction_beta_positive.between(0, 1).all()
assert (influence.bootstrap_95pct_low <= influence.bootstrap_95pct_high).all()
assert (influence.loo_min_beta <= influence.loo_max_beta).all()
assert deleted.n_remaining_independent_donors.eq(16).all()
assert deleted.groupby(["cell_type", "signature"]).excluded_donor.nunique().eq(17).all()
for ext in ("pdf", "png", "tiff"):
    for stem in ("Fig9_GSE264648_donor_aware_glia", "Fig10_GSE264648_nuclear_composition",
                 "Fig11_GSE264648_donor_stability"):
        f = ROOT / "figures" / f"{stem}.{ext}"
        assert f.is_file() and f.stat().st_size > 1000
assert (ROOT / "reports/scientific_status.md").stat().st_size > 3000
assert (ROOT / "reports/donor_stability.md").stat().st_size > 500
print("donor-level analysis VERIFIED — 30 pinned real sources; 17 donors; 89,771 glial nuclei;"
      " 203,970 total atlas nuclei; 306 one-donor-out checks; 84 SEA-AD METADATA-ONLY donors")
