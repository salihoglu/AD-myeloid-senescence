"""Disjoint SenMayo/DAM programs in original SEA-AD donor-paired MTG UMIs.

Post hoc *exploratory* sensitivity analysis; not a senescence cell-identity
test. The same real, integer-UMI samples and donor pairing are preserved.
No gene is allowed to contribute to both disjoint components.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

from geroscience.analysis import ROOT, bh_adjust
from geroscience.donor_pseudobulk import get_gene_sets
from geroscience.microglia_state import DAM_PROXY
from geroscience.sparse_h5ad import log_cpm


RESULTS = ROOT / "results"
SOURCE_COUNTS = ROOT / "data/processed/seaad_MTG_M3_other_raw_UMIs.tsv.gz"
SOURCE_DESIGN = RESULTS / "seaad_MTG_M3_other_design.csv"
SOURCE_CLINICAL = RESULTS / "seaad_micro_donor_region_metadata.csv"
GENESET_MIN_COVERAGE = 3


def disjoint_sets(senmayo: set[str], dam: set[str]) -> dict[str, set[str]]:
    """Decompose independently published/declared sets without refitting them."""
    a, b = set(senmayo), set(dam)
    if not a or not b:
        raise ValueError("Source gene-set definitions are empty")
    both = a & b
    parts = {
        "SenMayo_full": a,
        "DAM19_full": b,
        "SenMayo_unique": a - b,
        "DAM19_unique": b - a,
        "SenMayo_DAM19_shared": both,
    }
    if parts["SenMayo_unique"] & parts["DAM19_unique"]:
        raise AssertionError("Disjoint sets unexpectedly overlap")
    return parts


def source_matrix(counts: pd.DataFrame, design: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    required = {"sample_id", "donor", "state_class", "region"}
    if not required <= set(design):
        raise ValueError("Authentic SEA-AD sample design missing required identifiers")
    if design.sample_id.duplicated().any() or counts.index.duplicated().any() or counts.columns.duplicated().any():
        raise ValueError("Duplicate source genes or sample identities")
    if set(design.sample_id) != set(counts.columns) or not design.region.eq("MTG").all():
        raise ValueError("Counts/design mismatch or mixed brain regions")
    if set(design.state_class) != {"M3", "Other"}:
        raise ValueError("Genuine M3-versus-Other sample classes changed")
    pairs = design.pivot_table(index="donor", columns="state_class", values="sample_id", aggfunc="first")
    if (design.groupby(["donor", "state_class"]).size() != 1).any() or pairs.isna().any().any():
        raise ValueError("A source donor has missing or replicated matched M3/Other samples")
    if len(pairs) < 35:
        raise ValueError("Insufficient biological donors for prespecified MTG sensitivity")
    ordered = pairs[["M3", "Other"]]
    sample_ids = ordered.M3.tolist() + ordered.Other.tolist()
    matrix = counts.loc[:, sample_ids].to_numpy(dtype=np.float64).T
    if not np.isfinite(matrix).all() or (matrix < 0).any() or not np.array_equal(matrix, np.rint(matrix)):
        raise ValueError("Original source UMI counts must be nonnegative and integral")
    if (matrix.sum(axis=1) <= 0).any():
        raise ValueError("Original source library depth is zero")
    return matrix, counts.index.astype(str).to_numpy(), ordered.index.astype(str).tolist()


def pooled_gene_z(matrix: np.ndarray) -> np.ndarray:
    """One pooled gene mean/SD, not separately normalized M3 and Other."""
    values = log_cpm(matrix)
    gene_mean = values.mean(axis=0)
    gene_std = values.std(axis=0, ddof=1)
    valid = gene_std > 1e-9
    return np.divide(values - gene_mean, gene_std, out=np.zeros_like(values),
                     where=valid)


def score_matrix(matrix: np.ndarray, genes: np.ndarray, gene_sets: dict[str, set[str]]) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    if len(genes) != matrix.shape[1] or len(set(genes)) != len(genes):
        raise ValueError("Original gene annotation dimension/uniqueness mismatch")
    z = pooled_gene_z(matrix)
    idx = {gene: i for i, gene in enumerate(genes)}
    records, scores = [], {}
    for name, original in gene_sets.items():
        observed = sorted(original & set(idx))
        usable = [g for g in observed if np.var(z[:, idx[g]]) > 1e-9]
        usable_count = len(usable)
        records.append({"signature": name, "n_defined": len(original),
                        "n_assayed": len(observed), "n_variable_assayed": usable_count,
                        "fraction_coverage": len(observed) / len(original),
                        "testable": usable_count >= GENESET_MIN_COVERAGE})
        if usable_count >= GENESET_MIN_COVERAGE:
            scores[name] = z[:, [idx[g] for g in usable]].mean(axis=1)
    return scores, pd.DataFrame(records)


def paired_statistics(scores: dict[str, np.ndarray], donors: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = len(donors)
    long, tests = [], []
    for name, value in scores.items():
        if len(value) != 2*n:
            raise ValueError("Paired signature vector length differs from donor design")
        delta = value[:n] - value[n:]
        if not np.isfinite(delta).all():
            raise ValueError("Nonfinite original donor effects")
        long.extend({"donor": donor, "signature": name, "m3_minus_other_pooled_gene_z": float(effect)}
                    for donor, effect in zip(donors, delta))
        p = float(stats.ttest_1samp(delta, 0).pvalue) if delta.std(ddof=1) > 0 else 1.0
        wp = float(stats.wilcoxon(delta).pvalue) if np.any(delta != 0) else 1.0
        m = float(delta.mean())
        half = stats.t.ppf(.975, n-1) * stats.sem(delta) if n > 1 else np.nan
        tests.append({"signature": name, "n_independent_donors": n,
                      "mean_M3_minus_other": m,
                      "ci95_low": m - half, "ci95_high": m + half,
                      "p_paired_t": p, "p_paired_wilcoxon": wp,
                      "conclusion_kind": "EXPLORATORY_TRANSCRIPTOMIC_NOT_CELLULAR_SENESCENCE"})
    frame = pd.DataFrame(tests)
    if not frame.empty:
        frame["q_BH_paired_wilcoxon_all_scored_components"] = bh_adjust(
            frame.p_paired_wilcoxon.to_numpy())
    return pd.DataFrame(long), frame


def clinical_conditioning(long: pd.DataFrame, clinical: pd.DataFrame) -> pd.DataFrame:
    if not {"SenMayo_unique", "DAM19_unique"} <= set(long.signature):
        raise ValueError("Not enough assayed disjoint genes to fit DAM-conditioned model")
    if clinical.duplicated(["donor", "region"]).any():
        raise ValueError("Clinical source has ambiguous donor-region identifiers")
    clinical = clinical.loc[clinical.region.eq("MTG"), ["donor", "age", "sex", "adnc_numeric"]]
    wide = long.pivot(index="donor", columns="signature", values="m3_minus_other_pooled_gene_z").reset_index()
    frame = wide.merge(clinical, on="donor", validate="one_to_one")
    frame = frame.dropna(subset=["SenMayo_unique", "DAM19_unique", "adnc_numeric", "age", "sex"])
    if len(frame) < 35 or frame.donor.duplicated().any():
        raise ValueError("Too few uniquely matched donor clinical profiles for conditioning")
    if frame.adnc_numeric.nunique() < 2 or frame.sex.nunique() < 2:
        raise ValueError("Source clinical covariates lack independent variation")
    model = smf.ols("SenMayo_unique ~ DAM19_unique + adnc_numeric + age + C(sex)",
                    data=frame).fit(cov_type="HC3")
    if np.linalg.matrix_rank(model.model.exog) != model.model.exog.shape[1]:
        raise ValueError("DAM-adjusted source design is rank deficient")
    rows = []
    for term in ("DAM19_unique", "adnc_numeric"):
        lo, hi = model.conf_int().loc[term]
        rows.append({"predictor": term, "n_source_donors": len(frame),
                     "beta_HC3": float(model.params[term]), "ci95_low": float(lo),
                     "ci95_high": float(hi), "p_HC3": float(model.pvalues[term]),
                     "model": "SenMayo_unique_M3_minus_Other ~ DAM19_unique_M3_minus_Other + ADNC + age + sex",
                     "claim": "exploratory_noncausal_no_senescence_identity"})
    return pd.DataFrame(rows)


def main() -> None:
    if not SOURCE_COUNTS.is_file() or not SOURCE_DESIGN.is_file():
        raise FileNotFoundError("Run make state and make edger-paired first; source original UMIs required")
    original_sets = get_gene_sets()
    parts = disjoint_sets(original_sets["SenMayo"], DAM_PROXY)
    counts = pd.read_csv(SOURCE_COUNTS, sep="\t", index_col="gene")
    design = pd.read_csv(SOURCE_DESIGN)
    raw, genes, donors = source_matrix(counts, design)
    scores, coverage = score_matrix(raw, genes, parts)
    if not {"SenMayo_full", "DAM19_full", "SenMayo_unique", "DAM19_unique"} <= set(scores):
        raise ValueError("Disjoint biological source programs have too little measured gene coverage")
    effects, tests = paired_statistics(scores, donors)
    conditioned = clinical_conditioning(effects, pd.read_csv(SOURCE_CLINICAL))
    RESULTS.mkdir(exist_ok=True)
    coverage.to_csv(RESULTS / "disjoint_geneset_coverage.csv", index=False)
    effects.to_csv(RESULTS / "disjoint_donor_scores.csv", index=False)
    tests.to_csv(RESULTS / "disjoint_donor_tests.csv", index=False)
    conditioned.to_csv(RESULTS / "disjoint_DAM_adjusted_hc3.csv", index=False)
    overlap = sorted(parts["SenMayo_DAM19_shared"])
    receipt = {"stage": "ORIGINAL_UMI_DISJOINT_SENSITIVITY", "n_donors": len(donors),
               "comparison": "source SEA-AD MTG paired M3-versus-Other",
               "n_senmayo": len(parts["SenMayo_full"]), "n_DAM19": len(parts["DAM19_full"]),
               "n_overlap": len(overlap), "overlap_genes": overlap,
               "n_senmayo_unique": len(parts["SenMayo_unique"]),
               "n_DAM19_unique": len(parts["DAM19_unique"]),
               "normalization": "original integer UMI counts; pooled sample logCPM and gene z-score",
               "multiple_testing": "BH across all actually evaluated components",
               "interpretation": "Post hoc exploratory disjoint-transcriptome sensitivity; DAM-conditioned effect is not causal and is not proof of senescence"}
    (RESULTS / "disjoint_provenance.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
