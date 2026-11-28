"""Purely structural, in-memory unit checks; no released synthetic dataset."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from geroscience.senmayo_filter_sensitivity import (
    analysis, audit_previous_outputs, historical_multiregion_filter, paired_delta
)
from geroscience.senmayo_interpretation import evidence_summary


class TestSenMayoFilterSensitivity(unittest.TestCase):
    def test_common_mtg_scale_and_donor_unit(self):
        n = 35
        genes = np.array([f"GENE{i:02}" for i in range(20)])
        # Test-only structural fixture; not patient data or manuscript results.
        counts = np.arange(1, 70*20+1, dtype=float).reshape(70, 20)
        signature = set(genes[:17])
        historic = set(genes[:12])
        edge = set(genes[5:16])
        membership, effects, summary = analysis(
            counts, genes, [f"id{i:02}" for i in range(n)],
            signature, historic, edge)
        self.assertEqual(len(membership), 17)
        self.assertEqual(len(effects), 3*n)
        self.assertEqual(list(summary.n_measured_and_variable_filter_genes), [17, 12, 11])
        self.assertTrue(summary.n_paired_original_donors.eq(n).all())
        self.assertTrue(np.isfinite(summary.mean_M3_minus_Other_pooled_gene_z).all())

    def test_empty_and_duplicate_filter_abstains(self):
        z = np.ones((70, 20))
        with self.assertRaises(ValueError):
            paired_delta(z, np.arange(9), 35)
        with self.assertRaises(ValueError):
            paired_delta(z, np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 8]), 35)

    def test_reconstruction_checks_original_integer_umi_crosswalk(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary) / "source.npz"
            captured = Path(temporary) / "captured.csv"
            genes = np.array([f"GENE{i:02}" for i in range(18)])
            records, labels, rows = [], [], []
            for i in range(152):
                donor, region = f"d{i:03}", "MTG" if i < 35 else "ITG"
                records.append({"donor": donor, "region": region,
                                "Micro-PVM_3-SEAAD": 22, "Micro-PVM_1": 32})
                for condition in ("M3", "Other"):
                    labels.append(f"{donor}|{region}|{condition}")
                    rows.append(np.arange(10, 28)+i+(condition == "M3"))
            order = np.argsort(labels)
            labels = np.array(labels)[order]
            raw = np.array(rows, dtype=int)[order]
            np.savez_compressed(cache, labels=labels, genes=genes, counts=raw)
            pd.DataFrame(records).to_csv(captured, index=False)
            matched = [f"d{i:03}" for i in range(35)]
            keys = {label: idx for idx, label in enumerate(labels)}
            mtg = np.r_[np.array([raw[keys[f"{d}|MTG|M3"]] for d in matched]),
                        np.array([raw[keys[f"{d}|MTG|Other"]] for d in matched])]
            found = historical_multiregion_filter(
                cache=cache, captured_path=captured, mtg_genes=genes,
                mtg_counts=mtg, mtg_donors=matched, signature=set(genes))
            self.assertEqual(found, set(genes))
            damaged = mtg.copy()
            damaged[0, 0] += 1
            with self.assertRaisesRegex(ValueError, "UMI identities"):
                historical_multiregion_filter(
                    cache=cache, captured_path=captured, mtg_genes=genes,
                    mtg_counts=damaged, mtg_donors=matched, signature=set(genes))

    def test_old_source_reproduction_required(self):
        scores = pd.DataFrame({
            "filter": ["MTG_all_variable_assayed", "MTG_historical_multiregion_filter",
                       "MTG_edgeR_filterByExpr"],
            "n_measured_and_variable_filter_genes": [118, 72, 76],
            "n_paired_original_donors": [66, 66, 66],
            "mean_M3_minus_Other_pooled_gene_z": [-.16, -.14, -.13]})
        original = pd.DataFrame({"donor": [f"d{i}" for i in range(66)],
                                 "region": ["MTG"]*66, "signature": ["SenMayo"]*66,
                                 "n_covered": [72]*66})
        rec = pd.DataFrame({"signature": ["SenMayo"],
                            "mtg_only_n_QLF_filtered_set_genes": [76],
                            "mtg_only_n_original_paired_donors": [66],
                            "mtg_only_paired_mean_zscore": [-.13]})
        current = pd.DataFrame({"signature": ["SenMayo_full"],
                                "n_independent_donors": [66],
                                "mean_M3_minus_other": [-.16]})
        check = audit_previous_outputs(scores, original, rec, current)
        self.assertEqual(check["historical_10_region_SenMayo_genes"], 72)
        self.assertEqual(check["edgeR_MTG_filterByExpr_SenMayo_genes"], 76)
        rec.loc[0, "mtg_only_paired_mean_zscore"] = -.11
        with self.assertRaisesRegex(ValueError, "could not be reproduced"):
            audit_previous_outputs(scores, original, rec, current)

    def test_competitive_null_must_not_be_called_significant(self):
        summary = pd.DataFrame({
            "filter": ["MTG_all_variable_assayed", "MTG_historical_multiregion_filter",
                       "MTG_edgeR_filterByExpr"],
            "n_measured_and_variable_filter_genes": [118, 72, 76],
            "n_paired_original_donors": [66]*3,
            "mean_M3_minus_Other_pooled_gene_z": [-.16, -.14, -.13],
            "ci95_low": [-.2, -.18, -.17], "ci95_high": [-.12, -.10, -.09],
            "q_BH_paired_wilcoxon_three_correlated_sensitivity_tests": [.01]*3})
        source = pd.DataFrame({"signature": ["SenMayo"],
                               "paired_score_BH_FDR": [.001],
                               "camera_competitive_FDR": [.0808],
                               "fry_selfcontained_FDR": [.0001],
                               "camera_competitive_direction": ["Up"],
                               "fry_selfcontained_direction": ["Up"],
                               "mean_M3_minus_other_zscore": [-.1255],
                               "n_original_paired_donors": [66],
                               "n_source_score_genes_covered": [72],
                               "n_camera_tested_genes": [76]})
        receipt = {"raw_source_crosswalk_checked": True,
                   "historical_control": {"mtg_filtered_score_reproduced_exact_tolerance": True}}
        audit, report = evidence_summary(source, summary, receipt)
        self.assertFalse(audit["CAMERA_significant_at_FDR_05"])
        self.assertTrue(audit["direction_discordant"])
        self.assertIn("statistically\nnot significant", report)
        self.assertIn("competitive", report)
        self.assertIn("self-contained", report)


if __name__ == "__main__":
    unittest.main()
