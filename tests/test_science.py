"""Software fixtures are numerical tests, not experimental patient data."""
import unittest

import numpy as np

from geroscience.analysis import bh_adjust, regress
from geroscience.expanded import aggregate_donor_region, fixed_effects, parse_clinical_rows
from geroscience.new_cohorts import clinical as clinical_new_cohort, hc3_inference
from geroscience.donor_pseudobulk import (sum_by_group, model_design,
                                         random_signature_empirical,
                                         cell_composition_associations)
from geroscience.donor_robustness import primary_family
from geroscience.donor_influence import donor_influence
from scipy import sparse
import pandas as pd
import h5py
import tempfile
from pathlib import Path
from geroscience.sparse_h5ad import pseudobulk_csr, pseudobulk_csc, decode_h5ad_field
from geroscience.seaad_multiregion import make_design, freedman_lane, stratified_bootstrap
from geroscience.multiome import peak_loci


class StatisticalTests(unittest.TestCase):
    def test_sparse_csr_real_file_layout_fixture(self):
        with tempfile.TemporaryDirectory() as temporary:
            with h5py.File(Path(temporary) / "fixture.h5", "w") as f:
                a = f.create_group("matrix")
                a.attrs["encoding-type"] = "csr_matrix"
                a.attrs["shape"] = [4, 3]
                values = sparse.csr_matrix([[1, 0, 2], [3, 4, 0], [0, 2, 1], [5, 0, 0]])
                a.create_dataset("data", data=values.data)
                a.create_dataset("indices", data=values.indices)
                a.create_dataset("indptr", data=values.indptr)
                got = pseudobulk_csr(a, np.array([0, 0, 1, -1]), 2, chunk=2)
                np.testing.assert_allclose(got, [[4, 4, 2], [0, 2, 1]])

    def test_sparse_csc_paired_gene_and_peak_fixture(self):
        with tempfile.TemporaryDirectory() as temporary:
            with h5py.File(Path(temporary) / "fixture.h5", "w") as f:
                a = f.create_group("matrix")
                original = sparse.csc_matrix([[1, 5, 7], [3, 4, 9]])
                a.create_dataset("shape", data=[2, 3])
                a.create_dataset("data", data=original.data)
                a.create_dataset("indices", data=original.indices)
                a.create_dataset("indptr", data=original.indptr)
                got = pseudobulk_csc(a, np.array([0, 0, 1]), 2, chunk=2)
                np.testing.assert_allclose(got, [[6, 7], [7, 9]])

    def test_h5ad_original_category_bytes_decode(self):
        with tempfile.TemporaryDirectory() as temporary:
            with h5py.File(Path(temporary) / "fixture.h5", "w") as f:
                a = f.create_group("obs").create_group("region")
                a.attrs["encoding-type"] = "categorical"
                a.create_dataset("categories", data=np.array([b"MTG", b"DFC"]))
                a.create_dataset("codes", data=np.array([0, 1, 0]))
                self.assertEqual(decode_h5ad_field(f["obs"], "region").tolist(),
                                 ["MTG", "DFC", "MTG"])

    def test_84_donor_permutation_and_bootstrap_fixture(self):
        n = 84
        m = pd.DataFrame({"adnc_numeric": np.repeat([0, 1, 2, 3], 21),
                          "age": 65 + np.arange(n) % 19,
                          "sex": np.tile(["Male", "Female"], 42)})
        X = make_design(m)
        y = .07 * m.adnc_numeric.to_numpy() + np.sin(np.arange(n))
        self.assertEqual(freedman_lane(y, X, 39, seed=2),
                         freedman_lane(y, X, 39, seed=2))
        lo, hi, count = stratified_bootstrap(y, X, m.adnc_numeric.to_numpy(), 40, 2)
        self.assertTrue(np.isfinite([lo, hi]).all())
        self.assertEqual(count, 40)

    def test_proximal_peaks_only_from_original_coordinates(self):
        genes = np.array(["GENE1", "GENE2", "chr1:990-1100", "chr1:4900-5100"])
        intervals = np.array(["chr1:1000-1200", "chr1:8000-8500",
                              "chr1:990-1100", "chr1:4900-5100"])
        assay = np.array(["Gene Expression", "Gene Expression", "Peaks", "Peaks"])
        loc = peak_loci(genes, intervals, assay, {"GENE1", "GENE2"}, flank=100)
        self.assertEqual(loc["GENE1"].tolist(), [2])
        self.assertNotIn("GENE2", loc)

    def test_bh_monotone(self):
        got = bh_adjust(np.array([0.01, 0.04, 0.03, np.nan]))
        np.testing.assert_allclose(got[:3], [0.03, 0.04, 0.04], atol=1e-12)
        self.assertTrue(np.isnan(got[3]))

    def test_ols_recovers_fixture_coefficient(self):
        x = np.arange(20, dtype=float)
        X = np.column_stack([np.ones(20), x])
        y = 2 + 3 * x + np.sin(x) * 0.01
        result = regress(y, X)
        self.assertAlmostEqual(float(result["beta"][0]), 3, places=2)
        self.assertLess(float(result["p"][0]), 1e-20)

    def test_refuse_rank_deficient_model(self):
        X = np.column_stack([np.ones(12), np.ones(12)])
        with self.assertRaises(ValueError):
            regress(np.arange(12), X)

    def test_authentic_assay_channel_decoding_fixture(self):
        fields = {"!Sample_geo_accession": [["GSM_A", "GSM_B"]],
                  "!Sample_title": [["a", "b"]],
                  "!Sample_characteristics_ch1": [["sample type: reference", "sample type: reference"]],
                  "!Sample_characteristics_ch2": [["disease: A", "disease: N"],
                                                      ["age: 80", "age: 70"]]}
        data = parse_clinical_rows(fields, "ch2")
        self.assertEqual(data.disease.to_list(), ["A", "N"])
        self.assertEqual(data.age.to_list(), ["80", "70"])
        self.assertNotIn("sample_type", data.columns)

    def test_same_donor_region_collapses_only_within_region(self):
        meta = pd.DataFrame({"gsm": ["A", "B", "C"], "donor": ["P1", "P1", "P1"],
                             "region": ["cortex", "cortex", "hippocampus"],
                             "group": ["AD"] * 3, "age": [80.] * 3,
                             "sex": ["female"] * 3}, index=["A", "B", "C"])
        genes = pd.DataFrame([[2., 8., 20.], [3., 9., 30.]], index=["GENE_A", "GENE_B"],
                             columns=["A", "B", "C"])
        patients, result = aggregate_donor_region(meta, genes)
        self.assertEqual(len(patients), 2)
        self.assertEqual(int(patients.n_source_gsms.sum()), 3)
        self.assertAlmostEqual(result.loc["GENE_A", "P1__cortex"], 5.)
        self.assertAlmostEqual(result.loc["GENE_A", "P1__hippocampus"], 20.)

    def test_donor_clinical_disagreement_rejected(self):
        meta = pd.DataFrame({"gsm": ["A", "B"], "donor": ["P1", "P1"],
                             "region": ["cortex", "cortex"],
                             "group": ["AD", "Control"], "age": [80., 80.],
                             "sex": ["female", "female"]}, index=["A", "B"])
        genes = pd.DataFrame([[2., 8.]], index=["GENE_A"], columns=["A", "B"])
        with self.assertRaises(ValueError):
            aggregate_donor_region(meta, genes)

    def test_fixed_effect_meta_weights(self):
        values = pd.DataFrame({"beta": [1., 3.], "se": [1., 1.]})
        effect = fixed_effects(values)
        self.assertEqual(effect["n_cohorts"], 2)
        self.assertAlmostEqual(effect["beta_fixed"], 2.)
        self.assertAlmostEqual(effect["se_fixed"], 2 ** -.5)

    def test_hc3_robust_inference_is_finite(self):
        age = np.arange(45, dtype=float)
        exposure = np.tile([0., 1., 1.], 15)
        X = np.column_stack([np.ones(45), exposure, age - age.mean(), (age % 2 == 0).astype(float)])
        y = .35 * exposure + .025 * age + np.sin(age / 2.)
        estimate = hc3_inference(y, X)
        self.assertGreater(estimate["se_hc3"], 0.)
        self.assertGreaterEqual(estimate["p_hc3"], 0.)
        self.assertLessEqual(estimate["p_hc3"], 1.)

    def test_84422_source_pathology_labels_fixture(self):
        meta = pd.DataFrame({"gsm": ["A", "B", "C"], "subject_id": ["p1", "p2", "p3"],
                             "brain_region": ["Frontal Pole"] * 3, "age": [75, 80, 85],
                             "sex": ["male", "female", "female"],
                             "neuropathological_category": ["Normal", "definite AD", "Possible AD"],
                             "braak_neurofibrillary_tangle_score": [1, 6, 4],
                             "clinical_dementia_rating": [0, 5, 3],
                             "postmortem_interval_minutes": [90, 150, 120],
                             "ph": [6.8, 6.7, 6.5]}).set_index("gsm", drop=False)
        converted = clinical_new_cohort("GSE84422-GPL96", meta)
        self.assertEqual(converted.group.tolist(), ["Control", "AD", "ExcludedPossible"])
        self.assertEqual(converted.donor.nunique(), 3)

    def test_36980_non_ad_never_labeled_healthy(self):
        meta = pd.DataFrame({"gsm": ["A", "B"],
                             "title": ["AD_FC, biological rep1", "non-AD_FC, biological rep1"],
                             "age": [80, 81], "sex": ["M", "F"]}).set_index("gsm", drop=False)
        converted = clinical_new_cohort("GSE36980", meta)
        self.assertEqual(converted.group.tolist(), ["AD", "NonAD"])
        self.assertNotIn("Control", converted.group.to_list())

    def test_sparse_nuclei_aggregate_to_donors_exactly(self):
        counts = sparse.csc_matrix([[1., 5., 7.], [3., 4., 9.]])
        donor, labels = sum_by_group(counts, ["A", "A", "B"])
        self.assertEqual(labels, ["A", "B"])
        np.testing.assert_allclose(donor, [[6., 7.], [7., 9.]])
        self.assertAlmostEqual(float(counts.sum()), float(donor.sum()))

    def test_donor_design_refuses_sex_unknown(self):
        donors = pd.DataFrame({"diagnosis": ["AD", "Control"] * 5,
                               "age": np.arange(65, 75),
                               "sex": ["M", "F", "F", "M", "M", "F", "F", "M", "M", "F"]})
        design = model_design(donors)
        self.assertEqual(design.shape, (10, 4))
        donors.loc[0, "sex"] = "unknown"
        with self.assertRaises(ValueError):
            model_design(donors)

    def test_nuclear_fraction_regression_uses_donors_not_nuclei(self):
        # Synthetic numerical fixture only; no invented biological patient data.
        n = 14
        labels = [f"FIXTURE_{j:02}" for j in range(n)]
        clinical = pd.DataFrame({"diagnosis": ["AD", "Control"] * 7,
                                 "age": 65 + np.arange(n) + np.array([0, 4, -2, 3] * 3 + [0, 2]),
                                 "sex": ["M", "F", "F", "M"] * 3 + ["M", "F"]},
                                index=labels)
        numbers = np.array([31, 40, 25, 45, 38, 27, 34, 22, 42, 39, 28, 33, 29, 35])
        pooled = pd.DataFrame({"Fixture_X": numbers, "Fixture_Y": 110 - numbers}, index=labels)
        fit = cell_composition_associations(pooled, clinical)
        self.assertEqual(fit.shape[0], 2)
        self.assertTrue(fit.n_donors.eq(n).all())
        self.assertEqual(int(fit.n_source_nuclei.sum()), n * 110)
        self.assertTrue(fit.fdr_7_cell_fractions.between(0, 1).all())

    def test_posthoc_family_preserves_one_model_per_site(self):
        old = pd.DataFrame({"dataset": ["A", "A", "A"], "region": ["DLPFC"] * 3,
                            "signature": ["SenMayo"] * 3,
                            "contrast": ["AD-vs-Control", "AD-vs-Control", "AD-vs-NonAD"],
                            "model": ["AD + age + sex", "AD + age + sex + innate_immune_score",
                                      "AD + age + sex"], "p": [.02, .001, .000001]})
        # Function requires adequate genuine sites: no false successes on tiny cohort.
        with self.assertRaises(ValueError):
            primary_family(old)

    def test_random_genes_benchmark_is_reproducible(self):
        rng = np.random.default_rng(2)
        n = 20
        x = np.column_stack([np.ones(n), np.tile([0., 1.], 10), np.arange(n)])
        z = rng.normal(size=(60, n))
        y = z[:12].mean(axis=0)
        f = lambda: random_signature_empirical(y, z, np.arange(12, 60), 12, x, 17, 19)
        self.assertEqual(f(), f())

    def test_leave_one_donor_out_is_exactly_one_person_per_fit(self):
        # Purely numerical fixture; not a scientific cohort or published result.
        n = 17
        exposed = np.r_[np.ones(9), np.zeros(8)]
        age = np.array([65, 71, 82, 76, 69, 84, 78, 75, 73,
                        70, 67, 80, 85, 79, 74, 68, 77], dtype=float)
        sexes = np.array(["M", "F", "F", "M", "F", "M", "M", "F", "M",
                          "F", "M", "F", "M", "M", "F", "M", "F"])
        scores = pd.DataFrame({"donor": [f"FIXTURE_{k}" for k in range(n)],
                               "diagnosis": np.where(exposed == 1, "AD", "Control"),
                               "age": age, "sex": sexes,
                               "cell_type": "Fixture_glia", "signature": "Fixture_set",
                               "score": .2*exposed + np.cos(np.arange(n))*.31 + age*.007})
        fit = regress(scores.score.to_numpy(), model_design(scores))
        main = pd.DataFrame({"cell_type": ["Fixture_glia"],
                             "signature": ["Fixture_set"], "beta": [float(fit["beta"][0])]})
        summary, omitted = donor_influence(scores, main, iterations=40, seed=5)
        self.assertEqual(len(summary), 1)
        self.assertEqual(len(omitted), 17)
        self.assertTrue(omitted.n_remaining_independent_donors.eq(16).all())
        self.assertTrue(omitted.excluded_donor.is_unique)
        self.assertGreaterEqual(int(summary.bootstrap_draws_valid.iloc[0]), 36)


if __name__ == "__main__":
    unittest.main()
