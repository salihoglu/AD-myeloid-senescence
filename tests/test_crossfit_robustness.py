"""Regression tests on archived genuine external donors and source QLF genes.

No synthetic people, gene expression, controls, or sample metadata are made.
New clean GitHub clones correctly skip data-dependent tests before download.
"""
from __future__ import annotations

import json
import unittest

import numpy as np
import pandas as pd

from geroscience.analysis import ROOT

RES = ROOT / "results"


class OriginalScientificRobustness(unittest.TestCase):
    def test_external_APOE3_original_donor_disease_result_is_retained(self):
        target = RES / "GSE254205_external_putative_M3_by_donor.csv"
        provenance = RES / "GSE254205_external_M3_transfer_audit.json"
        if not target.is_file() or not provenance.is_file():
            self.skipTest("No genuine original GSE254205 external M3 transfer yet")
        from geroscience.external_robustness import sensitivity
        table, influence, audit = sensitivity(pd.read_csv(target, dtype={"donor": str}))
        recorded = json.loads(provenance.read_text())
        self.assertEqual(list(table.minimum_gated_nuclei), [10, 20, 30, 50])
        self.assertEqual(int(table.loc[table.minimum_gated_nuclei.eq(20), "n_AD_APOE3_donors"].iloc[0]),
                         recorded["independent_APOE3_AD_vs_control_n_AD"])
        self.assertAlmostEqual(audit["primary_APOE3_p"],
                               recorded["independent_APOE3_AD_vs_control_p_exploratory"], places=10)
        self.assertEqual(len(influence), 14)
        self.assertFalse(influence.removed_original_donor.duplicated().any())
        self.assertTrue(table.q_BH_across_four_nested_nucleus_thresholds.between(0,1).all())

    def test_original_SenMayo_source_and_QLF_genes_remain_fixed(self):
        path = RES / "MTG_M3_vs_other_donor_paired_edger_QLF.csv.gz"
        source = ROOT / "data/external/Saul2022_MOESM4.xlsx"
        if not path.exists() or not source.exists():
            self.skipTest("Original published SenMayo Excel and executed edgeR source not available")
        from geroscience.genewise_concordance import audit_qlf_genes, summarize
        original = pd.read_excel(source, sheet_name="human")
        sen = set(original["Gene(human)"].dropna().astype(str))
        self.assertEqual(len(sen), 125)
        audit = audit_qlf_genes(pd.read_csv(path), sen)
        info = summarize(audit, len(sen))
        self.assertEqual(info["n_SenMayo_genes_after_original_edgeR_filter"], len(audit))
        self.assertEqual(info["n_QLF_positive_log2FC"] + info["n_QLF_negative_log2FC"], len(audit))
        self.assertTrue((audit.edger_QLF_transcriptome_FDR >= 0).all())
        self.assertTrue((audit.edger_QLF_transcriptome_FDR <= 1).all())

    def test_original_conditional_model_not_changed_by_diagnostics(self):
        paths = [RES / name for name in (
            "M3_vs_other_paired_senescence_signatures.csv",
            "seaad_micro_donor_region_metadata.csv",
            "regional_pathology_exact_join.csv",
            "seaad_M3_nucleus_QC_by_donor_region.csv",
            "M3_DAM_senescence_pathology_conditional.csv")]
        if any(not path.exists() for path in paths):
            self.skipTest("Original SEA-AD donor-region model outputs missing")
        from geroscience.conditional_inference import combine_original_sources, model_frame
        from geroscience.model_diagnostics import standardized_design_audit
        import statsmodels.formula.api as smf
        data = combine_original_sources(*[pd.read_csv(x) for x in paths[:4]])
        formula, frame = model_frame(data, "SenMayo", "local_within_between")
        fit = smf.ols(formula, data=frame).fit(
            cov_type="cluster", cov_kwds={"groups": frame.donor})
        reference = pd.read_csv(paths[-1])
        row = reference.loc[(reference.outcome == "SenMayo") &
                            (reference.model == "local_within_between") &
                            (reference.predictor == "tau_between")].iloc[0]
        self.assertAlmostEqual(float(fit.params["tau_between"]), float(row.beta), places=9)
        diagnostic = standardized_design_audit(fit.model.exog, fit.model.exog_names)
        self.assertEqual(int(diagnostic.n_nonconstant_covariate_columns.iloc[0]),
                         int(diagnostic.design_rank_nonconstant_columns.iloc[0]))
        self.assertTrue(np.isfinite(diagnostic.standardized_VIF).all())


if __name__ == "__main__":
    unittest.main()
