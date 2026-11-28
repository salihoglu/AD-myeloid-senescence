"""In-memory deterministic algebraic QA; no simulated scientific result output."""
import unittest

import numpy as np
import pandas as pd

from geroscience.perturbation_specificity import parse_stimulus_title, paired_delta
from geroscience.source_signatures import gene_symbol_counts


class TestSourceGuardrails(unittest.TestCase):
    def test_donor_region_stimulus_identity(self):
        got = parse_stimulus_title("17-097-SVZ-IFNy")
        self.assertEqual(got["donor"], "17-097")
        self.assertEqual(got["donor_region"], "17-097|SVZ")
        self.assertEqual(got["stimulus"], "IFNgamma")

    def test_reject_duplicate_paired_condition(self):
        data = pd.DataFrame({"donor_region": ["x", "x", "x"],
                             "signature": ["S", "S", "S"],
                             "stimulus": ["unstim", "LPS", "LPS"],
                             "score": [0.0, .2, .5]})
        with self.assertRaisesRegex(ValueError, "Duplicated"):
            paired_delta(data)

    def test_integer_counts_reject_fractional_estimates(self):
        data = pd.DataFrame({"s1": [2.3, 1], "s2": [2, 4]},
                            index=["ENSG1", "ENSG2"])
        with self.assertRaisesRegex(ValueError, "integer"):
            gene_symbol_counts(data, {"ENSG1": "A", "ENSG2": "B"})
        out, qc = gene_symbol_counts(data, {"ENSG1": "A", "ENSG2": "B"},
                                     require_integer=False)
        self.assertEqual(len(out), 2)
        self.assertGreater(qc["fraction_input_quantifications_noninteger"], 0)

    def test_collapse_original_duplicate_symbols(self):
        data = pd.DataFrame({"s1": [1, 3, 2], "s2": [4, 0, 2]},
                            index=["A", "A", "B"])
        out, qc = gene_symbol_counts(data, {}, already_symbols=True)
        self.assertEqual(out.loc["A", "s1"], 4)
        self.assertEqual(qc["duplicate_original_gene_symbol_rows_collapsed"], 1)


if __name__ == "__main__":
    unittest.main()
