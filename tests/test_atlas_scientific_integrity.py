"""Unit tests for disjoint-program analysis source identity/estimand guards (not biological data)."""
from __future__ import annotations

import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from geroscience.disjoint_programs import (disjoint_sets, source_matrix,
                                         score_matrix, paired_statistics)
from geroscience.subtype_specificity import subtype_design
from geroscience.atlas_reference import (_source_gene_index, donor_subtype_means,
                                    gpnmb_matched_reference, refresh_atlas_diagnosis)
from geroscience.analysis import ROOT
from geroscience.atlas_program_sensitivity import (
    _parse_source_flag, _parse_nullable_source_flag, audit_donor_diagnoses, diagnosis_stratified_reference,
    marker_exclusion_sensitivity, marker_exclusion_sets, paired_donor_deltas,
)


class TestAtlasIntegrity(unittest.TestCase):
    def test_gene_disjointness_and_overlap(self):
        a = disjoint_sets({"A", "B", "C", "D"}, {"C", "D", "E", "F"})
        self.assertEqual(a["SenMayo_unique"], {"A", "B"})
        self.assertEqual(a["DAM19_unique"], {"E", "F"})
        self.assertEqual(a["SenMayo_DAM19_shared"], {"C", "D"})
        self.assertFalse(a["SenMayo_unique"] & a["DAM19_unique"])

    def test_source_paired_order_and_duplicate_rejection(self):
        donors = [f"donor_{i:02d}" for i in range(35)]
        design = pd.DataFrame([{"sample_id": f"m_{i}", "donor": donor,
                                "state_class": "M3", "region": "MTG"}
                               for i, donor in enumerate(donors)] +
                              [{"sample_id": f"o_{i}", "donor": donor,
                                "state_class": "Other", "region": "MTG"}
                               for i, donor in enumerate(donors)])
        counts = pd.DataFrame(np.arange(1, 141).reshape(2, 70),
                              index=pd.Index(["A", "B"], name="gene"),
                              columns=design.sample_id[::-1])
        matrix, names, matched = source_matrix(counts, design)
        self.assertEqual(matrix.shape, (70, 2))
        self.assertEqual(matched, sorted(donors))
        self.assertEqual(set(names), {"A", "B"})
        bad = design.copy()
        bad.loc[bad.sample_id.eq("o_1"), "donor"] = "donor_00"
        with self.assertRaises(ValueError):
            source_matrix(counts, bad)
        floating = counts.astype(float)
        floating.iloc[0, 0] = 1.5
        with self.assertRaises(ValueError):
            source_matrix(floating, design)

    def test_pooled_standardization_zero_variance(self):
        matrix = np.asarray([[10, 10, 10, 0], [20, 10, 20, 0],
                             [30, 10, 30, 0], [40, 10, 40, 0]], dtype=float)
        scores, coverage = score_matrix(matrix, np.asarray(["A", "B", "C", "D"]),
                                        {"program": {"A", "B", "C", "D"},
                                         "unmeasured": {"X", "Y", "Z"}})
        self.assertEqual(coverage.set_index("signature").loc["unmeasured", "n_assayed"], 0)
        self.assertNotIn("unmeasured", scores)
        # Constant raw expression B changes after library-size normalization;
        # only the all-zero D feature is correctly excluded.
        self.assertIn("program", scores)
        self.assertEqual(int(coverage.set_index("signature").loc["program", "n_variable_assayed"]), 3)

    def test_per_donor_statistics_not_cell_pseudoreplication(self):
        n = 35
        scores = {"G": np.r_[np.linspace(1, 2, n), np.linspace(.5, 1, n)]}
        donors = [f"d{i}" for i in range(n)]
        long, table = paired_statistics(scores, donors)
        self.assertEqual(len(long), n)
        self.assertEqual(len(table), 1)
        self.assertEqual(int(table.n_independent_donors.iloc[0]), n)
        self.assertGreater(table.mean_M3_minus_other.iloc[0], 0)

    def test_source_original_microglia_labels_and_threshold(self):
        # Purely structural fixture: it never becomes a result or external cohort.
        donors = [f"id_{i}" for i in range(35)]
        rows = []
        for donor in donors:
            for label in ("Micro-PVM_3-SEAAD", "Micro-PVM_2"):
                rows.extend([{"donor": donor, "region": "MTG", "supertype": label}] * 20)
        codes, labels, metadata = subtype_design(pd.DataFrame(rows))
        self.assertEqual(len(labels), 70)
        self.assertEqual((codes >= 0).sum(), 35*2*20)
        self.assertTrue(metadata.n_nuclei.eq(20).all())

    def test_gpnmb_reference_abstains_without_author_label(self):
        data = pd.DataFrame({"source_original_donor": ["d1", "d1"],
                             "source_author_subtype": ["source_A", "source_B"],
                             "n_author_cells": [15, 12],
                             "mean_logCP10k_SenMayo_unique": [.3, .2]})
        result = gpnmb_matched_reference(data)
        self.assertEqual(result.status.iloc[0], "ABSTAINED_AUTHOR_GPNMB_SUBTYPE_UNIDENTIFIED")

    def test_atlas_duplicate_gene_aliases_are_excluded_with_provenance(self):
        # In-memory annotation-only fixture: no generated biological results.
        with h5py.File("source_features.h5", "w", driver="core", backing_store=False) as h5:
            var = h5.create_group("raw/var")
            names = ["GPNMB", "GENEA", "GENEB", "GENEA", "GENEC", "GENED"]
            identifiers = ["ENSG01", "ENSG02", "ENSG03", "ENSG04", "ENSG05", "ENSG05"]
            var.create_dataset("feature_name", data=names, dtype=h5py.string_dtype())
            var.create_dataset("_index", data=identifiers, dtype=h5py.string_dtype())
            mapping, audit = _source_gene_index(var, set(names) | {"NOT_PRESENT"})
        self.assertEqual(mapping, {"GPNMB": 0, "GENEB": 2})
        self.assertEqual(audit["n_source_duplicate_symbol_aliases"], 1)
        self.assertEqual(audit["n_source_duplicate_feature_identifiers"], 1)
        self.assertEqual(audit["requested_excluded_ambiguous_or_invalid_symbols"],
                         ["GENEA", "GENEC", "GENED"])
        self.assertEqual(audit["requested_not_in_source_symbols"], ["NOT_PRESENT"])

    def test_atlas_unmapped_ensembl_ids_cannot_be_used_as_gene_symbols(self):
        with h5py.File("source_ids.h5", "w", driver="core", backing_store=False) as h5:
            var = h5.create_group("var")
            var.create_dataset("_index", data=["ENSG00001", "ENSG00002"],
                               dtype=h5py.string_dtype())
            with self.assertRaisesRegex(ValueError, "verified feature_name mapping"):
                _source_gene_index(var, {"GPNMB"})

    def test_original_marker_exclusion_definitions_are_not_refitted(self):
        sets = {"DAM19_full": {"GPNMB", "AXL", "CD9", "P2RY12"},
                "DAM19_unique": {"GPNMB", "P2RY12"}}
        extra = marker_exclusion_sets(sets)
        self.assertEqual(extra["DAM19_full_no_GPNMB"], {"AXL", "CD9", "P2RY12"})
        self.assertEqual(extra["DAM19_unique_no_GPNMB"], {"P2RY12"})
        self.assertEqual(sets["DAM19_full"], {"GPNMB", "AXL", "CD9", "P2RY12"})
        with self.assertRaises(ValueError):
            marker_exclusion_sets({"DAM19_full": {"AXL"}, "DAM19_unique": {"P2RY12"}})

    def test_original_source_diagnosis_must_be_binary_exclusive_and_donor_constant(self):
        for true_value in [True, 1, "1", "1.0", "1.00", "AD", "yes"]:
            self.assertTrue(_parse_source_flag(true_value, "AD"))
        for false_value in [False, 0, "0", "0.0", "0.00"]:
            self.assertFalse(_parse_source_flag(false_value, "Control"))
        for bad_value in ["unspecified", "NA", "Other disease", 2, "0.5", "2.0", "nan"]:
            with self.assertRaises(ValueError):
                _parse_source_flag(bad_value, "AD")
        self.assertIsNone(_parse_nullable_source_flag("nan", "AD"))
        self.assertIsNone(_parse_nullable_source_flag(float("nan"), "AD"))
        with h5py.File("diagnosis.h5", "w", driver="core", backing_store=False) as h5:
            obs = h5.create_group("obs")
            obs.create_dataset("AD", data=["1.0", "1.0", "nan", "nan"],
                               dtype=h5py.string_dtype())
            obs.create_dataset("Control", data=np.array([0, 0, 1, 1]))
            obs.create_dataset("disease", data=["Alzheimer disease"]*2 + ["normal"]*2,
                               dtype=h5py.string_dtype())
            obs.create_dataset("Source", data=["studyA"]*4, dtype=h5py.string_dtype())
            labels, receipt = audit_donor_diagnoses(
                obs, np.array(["d1", "d1", "d2", "d2"]), np.ones(4, dtype=bool))
            self.assertEqual(receipt["status"], "SOURCE_STRICT_DISEASE_CASE_CONTROL_AUDITED")
            self.assertEqual(labels, {"d1": "AD", "d2": "Control"})
            obs["Control"][0] = 1
            filtered, invalid = audit_donor_diagnoses(
                obs, np.array(["d1", "d1", "d2", "d2"]), np.ones(4, dtype=bool))
            self.assertEqual(filtered["d1"], "Other_or_unclassified")
            self.assertEqual(filtered["d2"], "Control")
            self.assertEqual(invalid["n_excluded_source_donors_by_reason"],
                             {"conflicting_donor_metadata_or_source": 1})
            obs["Control"][0] = 0
            obs["disease"][0] = "Alzheimer disease || Lewy body dementia"
            filtered, invalid = audit_donor_diagnoses(
                obs, np.array(["d1", "d1", "d2", "d2"]), np.ones(4, dtype=bool))
            self.assertEqual(filtered["d1"], "Other_or_unclassified")

    def test_original_donor_paired_marker_out_and_source_ad_control(self):
        # Computational-only fixture. No patient/atlas measurements are generated.
        rows = []
        for i in range(40):
            d = f"source_donor_{i:03d}"
            disease = "AD" if i < 20 else "Control"
            diff = (.4 if disease == "AD" else .1) + (i % 10) * .004
            for subtype, offset in (("ADAM_GPNMB", diff), ("Homeo_PICALM", 0.)):
                rows.append({"source_original_donor": d, "source_disease_group": disease,
                             "source_author_subtype": subtype, "n_author_cells": 25,
                             "mean_logCP10k_DAM19_full_no_GPNMB": 1. + offset,
                             "mean_logCP10k_DAM19_unique_no_GPNMB": 1. + offset,
                             "mean_logCP10k_DAM19_full": 1. + offset + (.5 if offset else 0),
                             "mean_logCP10k_DAM19_unique": 1. + offset + (.5 if offset else 0)})
        data = pd.DataFrame(rows)
        deltas = paired_donor_deltas(data)
        self.assertEqual(len(deltas), 40)
        self.assertEqual(deltas.source_original_donor.nunique(), 40)
        coverage = {"DAM19_full": 17, "DAM19_full_no_GPNMB": 16,
                    "DAM19_unique": 14, "DAM19_unique_no_GPNMB": 13}
        marker = marker_exclusion_sensitivity(data, coverage)
        self.assertTrue(marker.status.eq("EXPLORATORY_SOURCE_AUTHOR_MARKER_EXCLUSION").all())
        self.assertEqual(len(marker), 2)
        self.assertEqual(marker.n_paired_original_donors.tolist(), [40, 40])
        strata, interaction = diagnosis_stratified_reference(data)
        self.assertTrue(strata.status.eq("EXPLORATORY_SOURCE_AD_CONTROL_WITHIN_GROUP").all())
        self.assertTrue(interaction.status.eq("EXPLORATORY_BETWEEN_SOURCE_DISEASE_GROUPS").all())
        self.assertTrue(np.allclose(interaction.mean_AD_minus_Control_of_paired_subtype_effects, .3))
        duplicate = pd.concat([data, data.iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError):
            paired_donor_deltas(duplicate)
        bad_coverage = dict(coverage, DAM19_unique_no_GPNMB=14)
        self.assertTrue(marker_exclusion_sensitivity(data, bad_coverage).status.iloc[0].startswith("ABSTAINED"))
        data.loc[data.source_disease_group.eq("Control"), "source_disease_group"] = "UNRESOLVED"
        strata, interaction = diagnosis_stratified_reference(data)
        self.assertEqual(strata.status.iloc[0], "ABSTAINED_DIAGNOSIS_UNVERIFIED")
        self.assertEqual(interaction.status.iloc[0], "ABSTAINED_DIAGNOSIS_UNVERIFIED")

    def test_count_scanner_integrates_original_feature_and_diagnosis_audit(self):
        # Temporary software-only sparse H5AD fixture; never treated as research data.
        with TemporaryDirectory(dir=ROOT) as tempdir:
            path = Path(tempdir) / "structural_count_fixture.h5ad"
            n_donors, cells_per_state = 40, 20
            donor_values, subtype_values, ad_values, control_values = [], [], [], []
            for i in range(n_donors):
                for subtype in ("ADAM_GPNMB", "Homeo_PICALM", "Adapt_IFI44L", "Adapt_HIF1A"):
                    for _ in range(cells_per_state):
                        donor_values.append(f"source_{i:02d}")
                        subtype_values.append(subtype)
                        ad_values.append("1.0" if i < n_donors // 2 else
                                         "nan" if i < 30 else "0.0")
                        control_values.append(int(i >= n_donors // 2))
            matrix = np.ones((len(donor_values), 10), dtype=np.int32)
            matrix[:, 0] = np.where(np.array(subtype_values) == "ADAM_GPNMB", 6, 2)
            csr = sparse.csr_matrix(matrix)
            with h5py.File(path, "w") as h5:
                obs = h5.create_group("obs")
                for name, values in (("donor_id", donor_values), ("subtype", subtype_values),
                                     ("cell_type", ["microglial cell"]*len(donor_values)),
                                     ("Source", ["PsychAD"]*len(donor_values))):
                    obs.create_dataset(name, data=values, dtype=h5py.string_dtype())
                # Mirror the actual atlas's observed text encoding: "1.0"/"0.0".
                obs.create_dataset("AD", data=ad_values,
                                   dtype=h5py.string_dtype())
                obs.create_dataset("Control", data=[str(float(x)) for x in control_values],
                                   dtype=h5py.string_dtype())
                obs.create_dataset("disease", data=[
                    "Alzheimer disease" if x == "1.0" else "normal" for x in ad_values
                ], dtype=h5py.string_dtype())
                raw = h5.create_group("raw")
                var = raw.create_group("var")
                names = ["GPNMB", "AXL", "CD9", "P2RY12", "C1QA", "C1QB",
                         "GENEA", "GENEB", "GENEC", "GENED"]
                var.create_dataset("feature_name", data=names, dtype=h5py.string_dtype())
                var.create_dataset("_index", data=[f"ENSG_{i}" for i in range(10)],
                                   dtype=h5py.string_dtype())
                expression = raw.create_group("X")
                expression.attrs["encoding-type"] = "csr_matrix"
                expression.attrs["shape"] = csr.shape
                expression.create_dataset("data", data=csr.data)
                expression.create_dataset("indices", data=csr.indices)
                expression.create_dataset("indptr", data=csr.indptr)
            genes = {"SenMayo_full": {"AXL", "CD9", "GENEA"},
                     "DAM19_full": {"GPNMB", "AXL", "CD9", "P2RY12"},
                     "SenMayo_unique": {"GENEA", "GENEB", "GENEC"},
                     "DAM19_unique": {"GPNMB", "P2RY12", "C1QA", "C1QB"}}
            genes.update(marker_exclusion_sets(genes))
            scores, receipt = donor_subtype_means(path, "subtype", genes)
            # Metadata-only refresh must not depend on the original count CSR.
            output = Path(tempdir) / "results"
            output.mkdir()
            receipt.update(input=str(path.relative_to(ROOT)),
                           frozen_published_version="test-fixture-version",
                           downloaded_source_sha256="fixture-source-sha")
            scores.to_csv(output / "atlas_frozen_original_donor_subtype_scores.csv", index=False)
            (output / "atlas_frozen_provenance.json").write_text(json.dumps(receipt))
            with h5py.File(path, "r+") as h5:
                del h5["raw/X"]
            with patch("geroscience.atlas_reference.RESULTS", output):
                new_receipt = refresh_atlas_diagnosis(
                    path, "frozen", {"dataset_version_id": "test-fixture-version",
                                     "sha256_local_original_bytes": "fixture-source-sha"})
            self.assertEqual(new_receipt["source_AD_Control_stratification_status"],
                             "EXPLORATORY_STRATIFIED_AND_INTERACTION_EXECUTED")
            self.assertEqual(len(pd.read_csv(
                output / "atlas_frozen_GPNMB_AD_Control_interaction.csv")), 6)
            self.assertTrue((output / "atlas_frozen_donor_composition.csv").is_file())
            self.assertTrue((output / "atlas_frozen_composition_association.csv").is_file())
            self.assertTrue((output / "atlas_frozen_capture_threshold_eligibility.csv").is_file())
            self.assertTrue((output / "atlas_frozen_capture_threshold_interaction.csv").is_file())
            eligible = pd.read_csv(output / "atlas_frozen_capture_threshold_eligibility.csv")
            self.assertEqual(set(eligible.min_cells_per_author_subtype), {1, 3, 5, 10, 20, 50})
            self.assertEqual(set(eligible.source_disease_group), {"AD", "Control"})
            restored = pd.read_csv(output / "atlas_frozen_original_donor_subtype_scores.csv")
            self.assertEqual(restored.source_disease_group.value_counts().to_dict(),
                             {"AD": 80, "Control": 80})
        self.assertEqual(len(scores), 160)
        self.assertEqual(scores.source_original_donor.nunique(), 40)
        self.assertEqual(receipt["n_source_microglial_cells"], 3200)
        self.assertEqual(receipt["source_AD_Control_diagnosis_audit"]["n_source_donors_by_group"],
                         {"AD": 20, "Control": 20})
        self.assertEqual(receipt["measured_genes_in_signatures"]["DAM19_unique_no_GPNMB"], 3)
        self.assertTrue(marker_exclusion_sensitivity(
            scores, receipt["measured_genes_in_signatures"]).status.eq(
                "EXPLORATORY_SOURCE_AUTHOR_MARKER_EXCLUSION").all())
        strata, interaction = diagnosis_stratified_reference(scores)
        self.assertTrue(strata.status.eq("EXPLORATORY_SOURCE_AD_CONTROL_WITHIN_GROUP").all())
        self.assertTrue(interaction.status.eq("EXPLORATORY_BETWEEN_SOURCE_DISEASE_GROUPS").all())


if __name__ == "__main__":
    unittest.main()
