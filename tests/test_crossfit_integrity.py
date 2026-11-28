"""Check authentic archived study tables, without synthetic cohort generation."""
from __future__ import annotations

import json
import unittest

import pandas as pd

from geroscience.analysis import ROOT


RES = ROOT / "results"


class OriginalDataIntegrity(unittest.TestCase):
    def test_original_source_donor_independence(self):
        path = RES / "M3_vs_other_paired_senescence_signatures.csv"
        if not path.exists():
            self.skipTest("Authentic original SEA-AD analysis not executed")
        df = pd.read_csv(path)
        mtg = df.loc[df.region.eq("MTG")]
        self.assertEqual(mtg.donor.nunique(), 66)
        self.assertFalse(mtg.duplicated(["donor", "signature"]).any())

    def test_genomewide_annotation_and_estimated_counts(self):
        path = RES / "specificity_source_audit.json"
        if not path.exists():
            self.skipTest("Genuine GSE249315/GSE254205 not yet downloaded")
        audit = json.loads(path.read_text())
        self.assertGreater(audit["gene_symbol_mapping"]["gene_ids"], 40000)
        stimulus = audit["datasets"][0]
        self.assertEqual(stimulus["original_libraries"], 398)
        self.assertEqual(stimulus["original_donor_labels_in_raw_counts"], 69)
        self.assertGreater(stimulus["fraction_original_features_mapped"], .95)
        self.assertGreater(stimulus["fraction_input_quantifications_noninteger"], .10)
        for assay in audit["datasets"][1]["assays"]:
            self.assertGreater(assay["fraction_original_features_mapped"], .95)

    def test_DAM_adjusted_between_within_original_pathology(self):
        path = RES / "M3_DAM_senescence_pathology_conditional.csv"
        if not path.exists():
            self.skipTest("Genuine original donor-region pathology not yet processed")
        table = pd.read_csv(path)
        self.assertTrue({"tau_within", "tau_between", "amyloid_within", "amyloid_between"} <= set(table.predictor))
        self.assertTrue(table.n_donors.ge(40).all())
        self.assertTrue(table.n_donor_regions.gt(table.n_donors).all())
        self.assertTrue(table.q_BH_within_predictor_family.between(0, 1).all())

    def test_spatial_specificity_not_misreported(self):
        path = RES / "main_hypothesis_provenance.json"
        if not path.exists():
            self.skipTest("Genuine original spatial metadata not yet processed")
        spatial = json.loads(path.read_text())["spatial_rna_atac"]
        self.assertEqual(spatial["n_matched_donors"], 27)
        self.assertFalse(spatial["RNA_MERFISH_concordance_supported"])

    def test_donor_heldout_no_reuse_if_executed(self):
        path = RES / "M3_heldout_donor_scores.csv"
        if not path.exists():
            self.skipTest("Original source UMIs needed to execute honest held-out discovery")
        df = pd.read_csv(path)
        self.assertEqual(df.donor.nunique(), len(df))
        self.assertEqual(df.fold.nunique(), 5)
        self.assertTrue(df.n_source_selected_up.ge(10).all())
        self.assertTrue(df.n_source_selected_down.ge(10).all())

    def test_external_unmeasured_gene_is_removed_before_marker_selection(self):
        """Unit-check only genuine original QLF gene names; no synthetic cohort."""
        source_file = RES / "MTG_M3_vs_other_donor_paired_edger_QLF.csv.gz"
        if not source_file.exists():
            self.skipTest("Original executed R QLF gene identities not available")
        from geroscience.state_transfer import common_gene_mask
        gene_names = pd.Index(pd.read_csv(source_file, usecols=["gene"]).gene.astype(str))
        self.assertGreater(len(gene_names), 15000)
        # Deterministically hide the last 100 genuine original genes from
        # the assay-availability set: none can enter a trained model.
        externally_measurable = set(gene_names[:-100])
        mask = common_gene_mask(gene_names, externally_measurable)
        self.assertEqual(int(mask.sum()), len(gene_names)-100)
        self.assertFalse(mask[-100:].any())


if __name__ == "__main__":
    unittest.main()
