"""Regression coverage for literal source age labels; not study data."""
import tempfile
import unittest
from pathlib import Path
import h5py
import numpy as np
from geroscience.atlas_composition import source_donor_covariates

class AgeLabelRegression(unittest.TestCase):
    def test_exact_topcoded_and_infant_source_labels(self):
        labels = ["76-year-old stage", "76-year-old human stage", "76-year-old",
                  "90 year-old and over stage", "4-month-old stage"]
        with tempfile.TemporaryDirectory() as tmp:
            with h5py.File(Path(tmp) / "fixture.h5", "w") as h5:
                obs = h5.create_group("obs")
                obs.create_dataset("development_stage", data=labels,
                                   dtype=h5py.string_dtype())
                frame, _ = source_donor_covariates(obs, np.array(list("abcde")),
                                                   np.ones(5, dtype=bool))
        ages = frame.set_index("source_original_donor").age_years
        self.assertEqual(ages.loc[list("abc")].tolist(), [76., 76., 76.])
        self.assertTrue(ages.loc[list("de")].isna().all())
