"""Regression tests using only authentic already-downloaded source outputs.

No generated donor, cell, gene-count or clinical fixture is used. Fresh clones
skip source-dependent tests until original public data are downloaded.
"""
from __future__ import annotations

import json
import unittest

import numpy as np
import pandas as pd

from geroscience.analysis import ROOT


RES = ROOT / "results"
EXT = ROOT / "data/external"


class MarkerScienceTests(unittest.TestCase):
    def test_frozen_canonical_markers_against_actual_edgeR_QLF(self):
        source = RES / "MTG_M3_vs_other_donor_paired_edger_QLF.csv.gz"
        if not source.exists():
            self.skipTest("Authentic original SEA-AD edgeR QLF unavailable")
        from geroscience.marker_evidence import make_marker_audit
        qlf = pd.read_csv(source)
        markers, provenance = make_marker_audit(qlf)
        self.assertEqual(provenance["n_prespecified_markers"], len(markers))
        self.assertEqual(set(markers.gene), set(markers.gene.unique()))
        self.assertTrue({"CDKN2A", "CDKN1A", "GLB1", "LMNB1", "GPNMB", "LPL"} <= set(markers.gene))
        measured = markers[markers.gene_tested_by_original_QLF].merge(
            qlf, on="gene", validate="one_to_one")
        np.testing.assert_allclose(measured.measured_effect_log2FC, measured.logFC)
        np.testing.assert_allclose(measured.original_transcriptome_BH_FDR, measured.FDR)
        self.assertTrue((markers.loc[~markers.gene_tested_by_original_QLF,
                                 "original_transcriptome_BH_FDR"].isna()).all())

    def test_249315_GEO_and_count_source_sample_identity(self):
        path = EXT / "GSE249315_family.soft.gz"
        meta = RES / "GSE249315_GEO_source_libraries.csv"
        if not path.exists() or not meta.exists():
            self.skipTest("Authentic GSE249315 GEO SOFT and count provenance unavailable")
        from geroscience.perturbation_specificity import geo_titles_and_accessions
        libraries = pd.read_csv(meta)
        crosswalk = geo_titles_and_accessions(path, pd.Index(libraries.library))
        self.assertEqual(len(crosswalk), 398)
        self.assertEqual(crosswalk.GSM.nunique(), 398)
        self.assertEqual(libraries.donor.nunique(), 69)
        self.assertEqual(set(crosswalk.library), set(libraries.library))

    def test_39_donor_program_does_not_become_author_M3_subtype(self):
        source = RES / "GSE260461_provenance.json"
        if not source.is_file():
            self.skipTest("GSE260461 source not analysed")
        detail = json.loads(source.read_text())
        self.assertEqual(detail["source_original_donors"], 39)
        self.assertTrue(detail["celltype_labels_own_gate_not_authors"])
        self.assertNotIn("M3 author subtype validated", detail.get("m3_program_transferred", ""))

    def test_spatial_discordance_is_preserved(self):
        source = RES / "main_hypothesis_provenance.json"
        if not source.is_file():
            self.skipTest("Original 27-paired-donor spatial data missing")
        spatial = json.loads(source.read_text())["spatial_rna_atac"]
        self.assertFalse(spatial["RNA_MERFISH_concordance_supported"])
        self.assertEqual(spatial["n_matched_donors"], 27)

    def test_candidate_cohorts_are_not_inferential_data(self):
        source = RES / "cohort_eligibility_provenance.csv"
        if not source.is_file():
            self.skipTest("marker audit cohort audit not yet run")
        table = pd.read_csv(source)
        for accession in ("GSE204702", "GSE282928"):
            row = table.loc[table.GEO_accession_or_atlas.eq(accession)]
            self.assertEqual(len(row), 1)
            self.assertTrue(row.analysis_status.iloc[0].startswith("CANDIDATE_UNDOWNLOADED"))
            self.assertTrue(pd.isna(row.n_verified_independent_donors.iloc[0]))


if __name__ == "__main__":
    unittest.main()
