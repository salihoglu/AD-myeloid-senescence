"""source-discovery analysis software-only statistical fixtures; NOT biological study results."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from geroscience.pathology_associations import add_mundlak, decompose_within_between
from geroscience.geo39_validation import MARGINS, MICRO, OTHER
from geroscience.regulatory_networks import source_gene_class


class SourceIntegrityFixtures(unittest.TestCase):
    def test_mundlak_within_donor_is_centered_and_between_is_constant(self):
        d = pd.DataFrame({"donor": ["a", "a", "b", "b"],
                          "region": ["A", "B", "A", "B"],
                          "at8_percent": [0., 3., 1., 2.],
                          "abeta_percent": [2., 4., 0., 6.],
                          "age": [78., 78., 89., 89.],
                          "sex": ["Male", "Male", "Female", "Female"],
                          "apoe_e4_dosage": [0, 0, 1, 1]})
        out = add_mundlak(d)
        for column in ("tau", "amyloid"):
            within = out.groupby("donor")[f"{column}_within"].mean()
            self.assertTrue(np.allclose(within.to_numpy(), 0))
            between = out.groupby("donor")[f"{column}_between"].nunique()
            self.assertTrue(between.eq(1).all())

    def test_mundlak_refuses_single_region_donor(self):
        frame = pd.DataFrame({"donor": ["a", "a", "b"], "at8_percent": [0, 1, 2]})
        result = decompose_within_between(frame, "at8_percent")
        self.assertEqual(set(result.donor), {"a"})

    def test_prespecified_gating_is_not_celltype_ground_truth(self):
        self.assertTrue(set(MICRO).isdisjoint(OTHER["neurons"]))
        self.assertIn(0.0, MARGINS)
        self.assertGreater(len(OTHER), 2)

    def test_qnp_pathology_is_not_binary_diagnosis(self):
        source = pd.DataFrame({"donor": ["a", "a"], "region": ["MTG", "STG"],
                               "at8_percent": [.1, 2.4]})
        result = decompose_within_between(source, "at8_percent")
        self.assertEqual(len(result), 2)
        self.assertNotEqual(result.at8_percent_within.iloc[0],
                            result.at8_percent_within.iloc[1])

    def test_published_regulatory_overlay_restricts_to_source_M3_gene_sets(self):
        markers = {"SEAAD_M3_up_transferred": {"GPNMB", "CTSD"},
                   "SEAAD_M3_down_transferred": {"P2RY12"}}
        self.assertEqual(source_gene_class("GPNMB", markers), "SEAAD_M3_up_transferred")
        self.assertIsNone(source_gene_class("MAFB", markers))
        self.assertEqual(source_gene_class("P2RY12", markers), "SEAAD_M3_down_transferred")

    def test_published_regulatory_overlay_refuses_conflicting_state_marker(self):
        with self.assertRaises(ValueError):
            source_gene_class("GPNMB", {"up": {"GPNMB"}, "down": {"GPNMB"}})


if __name__ == "__main__":
    unittest.main()
