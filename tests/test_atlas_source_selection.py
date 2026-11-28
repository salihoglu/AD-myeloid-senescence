"""Structural reproducibility tests; these fixtures are not scientific data."""
from __future__ import annotations

import unittest

import h5py
import numpy as np
import pandas as pd

from geroscience.atlas_composition import (
    source_donor_covariates, donor_state_composition, composition_association,
)
from geroscience.atlas_capture_sensitivity import capture_threshold_sensitivity
from geroscience.atlas_source_robustness import source_stratified_composition


class TestAtlasSourceSelection(unittest.TestCase):
    @staticmethod
    def fixtures() -> tuple[pd.DataFrame, pd.DataFrame]:
        rows, covariates = [], []
        for i in range(48):
            donor = f"structural_donor_{i:03d}"
            disease = "AD" if i < 24 else "Control"
            target_n = 20 + (i % 4) if i < 24 else 3 + (i % 4)
            baseline_n = 30 + i % 7
            for label, cells, offset in (("ADAM_GPNMB", target_n, .4 if i < 24 else .15),
                                         ("Homeo_PICALM", baseline_n, 0.)):
                marker_score = offset + ((i % 7) * .002 if label == "ADAM_GPNMB" else 0.)
                rows.append({"source_original_donor": donor,
                             "source_disease_group": disease,
                             "source_author_subtype": label,
                             "n_author_cells": cells,
                             "mean_logCP10k_DAM19_full": 1. + marker_score,
                             "mean_logCP10k_SenMayo_unique": .4 + marker_score / 3})
            covariates.append({"source_original_donor": donor,
                               "source": "study_x" if i % 2 else "study_y",
                               "sex": "female" if (i // 2) % 2 else "male",
                               "age_source_label": f"{70 + i % 8}-year-old human stage",
                               "age_years": float(70 + i % 8)})
        return pd.DataFrame(rows), pd.DataFrame(covariates)

    def test_donor_fraction_includes_zero_target_donors(self):
        scores, covariates = self.fixtures()
        # A source donor with no target-subtype nuclei must be a zero, not excluded.
        scores = scores.loc[~((scores.source_original_donor == "structural_donor_000") &
                              scores.source_author_subtype.eq("ADAM_GPNMB"))]
        result = donor_state_composition(scores, covariates)
        self.assertEqual(len(result), 48)
        self.assertEqual(result.loc[result.source_original_donor.eq("structural_donor_000"),
                                    "fraction_author_GPNMB"].iloc[0], 0.)
        self.assertEqual(len(result.source_original_donor.unique()), 48)

    def test_composition_association_adjusts_only_observed_source_fields(self):
        scores, covariates = self.fixtures()
        donors = donor_state_composition(scores, covariates)
        association, provenance = composition_association(donors)
        fit = association.loc[association.analysis.eq("AD_minus_Control_source_adjusted_logit_fraction")].iloc[0]
        self.assertEqual(fit.status, "EXPLORATORY_SOURCE_ADJUSTED_HC3")
        self.assertEqual(fit.included_covariates, "source,sex,age_years")
        self.assertEqual(int(fit.n_donors_adjusted), 48)
        self.assertGreater(fit.coefficient_AD_logit_fraction, 0)
        self.assertEqual(provenance["n_by_group"], {"AD": 24, "Control": 24})
        donors["age_years"] = np.nan
        limited, _ = composition_association(donors)
        row = limited.loc[limited.analysis.eq("AD_minus_Control_source_adjusted_logit_fraction")].iloc[0]
        self.assertEqual(row.status, "EXPLORATORY_PARTIAL_COVARIATE_ADJUSTMENT")
        self.assertNotIn("age_years", row.included_covariates)
        donors.loc[donors.source_disease_group.eq("AD"), "source"] = "AD_only"
        donors.loc[donors.source_disease_group.eq("Control"), "source"] = "Control_only"
        no_overlap, _ = composition_association(donors)
        row = no_overlap.loc[no_overlap.analysis.eq("AD_minus_Control_source_adjusted_logit_fraction")].iloc[0]
        self.assertEqual(row.status, "ABSTAINED_INADEQUATE_SHARED_SOURCE_SUPPORT")

    def test_capture_thresholds_track_case_control_selection(self):
        scores, _ = self.fixtures()
        eligible, within, between = capture_threshold_sensitivity(scores, (1, 5, 20, 50))
        for threshold in (1, 5, 20, 50):
            row = eligible.loc[(eligible.min_cells_per_author_subtype.eq(threshold)) &
                               eligible.source_disease_group.eq("AD")].iloc[0]
            self.assertEqual(int(row.n_strict_source_donors), 24)
        self.assertEqual(eligible.loc[(eligible.min_cells_per_author_subtype.eq(1)) &
                                      eligible.source_disease_group.eq("Control"),
                                      "n_eligible_donors_with_target_and_comparator"].iloc[0], 24)
        self.assertEqual(eligible.loc[(eligible.min_cells_per_author_subtype.eq(20)) &
                                      eligible.source_disease_group.eq("Control"),
                                      "n_eligible_donors_with_target_and_comparator"].iloc[0], 0)
        self.assertFalse(between.loc[between.min_cells_per_author_subtype.eq(20),
                                     "p_welch_donor_independent"].notna().any())
        self.assertFalse(within.loc[within.min_cells_per_author_subtype.eq(50),
                                    "p_wilcoxon_donor_paired"].notna().any())
        valid = between.p_welch_donor_independent.notna()
        self.assertTrue(between.loc[valid, "q_BH_all_thresholds_and_interactions"].between(0, 1).all())

    def test_covariates_require_donor_constant_and_explicit_age(self):
        with h5py.File("covariate_fixture.h5", "w", driver="core", backing_store=False) as h5:
            obs = h5.create_group("obs")
            obs.create_dataset("Source", data=["A", "A", "B", "C"], dtype=h5py.string_dtype())
            obs.create_dataset("sex", data=["female", "female", "male", "male"], dtype=h5py.string_dtype())
            obs.create_dataset("development_stage", data=["75-year-old human stage",
                                                          "75-year-old human stage", "old adult", "66-year-old"],
                               dtype=h5py.string_dtype())
            frame, audit = source_donor_covariates(obs, np.array(["d1", "d1", "d2", "d2"]),
                                                   np.ones(4, dtype=bool))
        self.assertEqual(frame.loc[frame.source_original_donor.eq("d1"), "age_years"].iloc[0], 75)
        self.assertIsNone(frame.loc[frame.source_original_donor.eq("d2"), "source"].iloc[0])
        self.assertTrue(np.isnan(frame.loc[frame.source_original_donor.eq("d2"), "age_years"].iloc[0]))
        self.assertEqual(audit["conflicting_donors_by_field"], {"Source": 1, "development_stage": 1})

    def test_source_stratification_abstains_without_both_diagnoses(self):
        scores, covariates = self.fixtures()
        donors = donor_state_composition(scores, covariates)
        # Structural-only source with no AD donors cannot estimate an AD effect.
        donors.loc[(donors.source_disease_group.eq("Control")) &
                   (donors.source_original_donor.str.endswith("030")), "source"] = "control_only"
        source = source_stratified_composition(donors, min_donors_per_group=5,
                                                n_bootstrap=200)
        self.assertEqual(source.loc[source.source.eq("control_only"), "status"].iloc[0],
                         "ABSTAINED_INSUFFICIENT_BOTH_SOURCE_GROUPS")
        self.assertTrue(np.isnan(source.loc[source.source.eq("control_only"),
                                               "q_BH_all_testable_sources"].iloc[0]))
        estimated = source.loc[source.status.eq("EXPLORATORY_WITHIN_ORIGINAL_SOURCE")]
        self.assertTrue(estimated.q_BH_all_testable_sources.between(0, 1).all())
        self.assertTrue(estimated.q_BH_mannwhitney_sensitivity.between(0, 1).all())
        again = source_stratified_composition(donors, min_donors_per_group=5,
                                              n_bootstrap=200)
        self.assertTrue(np.allclose(source.bootstrap_ci95_low, again.bootstrap_ci95_low,
                                    equal_nan=True))


if __name__ == "__main__":
    unittest.main()
