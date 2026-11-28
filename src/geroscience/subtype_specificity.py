"""Compare SEA-AD source M3 against *each* annotated Micro-PVM subtype.

All group labels are original SEA-AD author labels, nuclei only provide
expression input, and statistics use paired original human donors in MTG.
The resulting comparisons are exploratory and do not assert disease causality.
"""
from __future__ import annotations

import json

import h5py
import numpy as np
import pandas as pd
from scipy import stats

from geroscience.analysis import ROOT, bh_adjust
from geroscience.donor_pseudobulk import get_gene_sets
from geroscience.seaad_multiregion import FILE, prepare
from geroscience.sparse_h5ad import pseudobulk_csr
from geroscience.microglia_state import DAM_PROXY, STATE
from geroscience.disjoint_programs import disjoint_sets, score_matrix


RESULTS = ROOT / "results"
MIN_NUCLEI_PER_DONOR_STATE = 20
MIN_PAIRED_DONORS_PER_COMPARATOR = 12


def subtype_design(obs: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Use original source annotations, never infer subtypes from response genes."""
    needed = {"donor", "region", "supertype"}
    if not needed <= set(obs):
        raise ValueError("Original single-cell source annotations missing")
    mask = obs.region.eq("MTG") & obs.supertype.str.startswith("Micro-PVM")
    selected = obs.loc[mask, ["donor", "supertype"]].copy()
    if STATE not in set(selected.supertype):
        raise ValueError("SEA-AD published M3 source label not found")
    selected["unit"] = selected.donor.astype(str) + "|" + selected.supertype.astype(str)
    n = selected.groupby(["donor", "supertype", "unit"], observed=True).size().rename("n_nuclei").reset_index()
    keep = n.loc[n.n_nuclei >= MIN_NUCLEI_PER_DONOR_STATE].copy()
    if keep.loc[keep.supertype.eq(STATE), "donor"].nunique() < 35:
        raise ValueError("Insufficient source M3 donors with original nucleus threshold")
    labels = sorted(keep.unit.unique().tolist())
    mapping = {key: i for i, key in enumerate(labels)}
    codes = np.full(len(obs), -1, dtype=np.int32)
    codes[mask.to_numpy()] = [mapping.get(x, -1) for x in selected.unit]
    return codes, np.asarray(labels, dtype=str), keep


def paired_subtype_tests(raw: np.ndarray, labels: np.ndarray, genes: np.ndarray,
                         keep: pd.DataFrame, gene_sets: dict[str, set[str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    if len(raw) != len(labels) or raw.shape[1] != len(genes) or (raw < 0).any():
        raise ValueError("Original subtype pseudobulk shape/values changed")
    if not np.array_equal(raw, np.rint(raw)):
        raise ValueError("Source subtype UMIs must be integral")
    scores, coverage = score_matrix(raw, genes, gene_sets)
    if not {"SenMayo_full", "DAM19_full", "SenMayo_unique", "DAM19_unique"} <= set(scores):
        raise ValueError("Source gene set coverage is insufficient for subtype comparison")
    ids = pd.DataFrame({"unit": labels, "group_index": np.arange(len(labels))})
    detail = keep.merge(ids, on="unit", validate="one_to_one")
    m3 = detail.loc[detail.supertype.eq(STATE), ["donor", "group_index"]].set_index("donor")
    results = []
    for comparator in sorted(x for x in detail.supertype.unique() if x != STATE):
        other = detail.loc[detail.supertype.eq(comparator), ["donor", "group_index"]].set_index("donor")
        paired = m3.join(other, how="inner", lsuffix="_m3", rsuffix="_other")
        n = len(paired)
        if n < MIN_PAIRED_DONORS_PER_COMPARATOR:
            for signature in scores:
                results.append({"source_comparator": comparator, "signature": signature,
                                "n_paired_original_donors": n, "status": "NOT_ESTIMABLE_FEW_MATCHED_DONORS"})
            continue
        for signature, values in scores.items():
            delta = values[paired.group_index_m3.to_numpy(dtype=int)] - values[
                paired.group_index_other.to_numpy(dtype=int)]
            if not np.isfinite(delta).all():
                raise ValueError("Nonfinite source subtype-paired score")
            center = float(delta.mean())
            half = float(stats.t.ppf(.975, n-1) * stats.sem(delta)) if delta.std(ddof=1) else 0.0
            p = float(stats.wilcoxon(delta).pvalue) if np.any(delta) else 1.0
            results.append({"source_comparator": comparator, "signature": signature,
                            "n_paired_original_donors": n,
                            "mean_M3_minus_source_subtype": center,
                            "ci95_low": center-half, "ci95_high": center+half,
                            "p_paired_wilcoxon": p,
                            "status": "EXPLORATORY_ORIGINAL_DONOR_PAIRED"})
    frame = pd.DataFrame(results)
    if frame.empty:
        raise ValueError("No source-labelled non-M3 Micro-PVM subtype available")
    valid = frame.status.eq("EXPLORATORY_ORIGINAL_DONOR_PAIRED")
    if valid.any():
        frame.loc[valid, "q_BH_all_evaluable_comparator_signature_tests"] = bh_adjust(
            frame.loc[valid, "p_paired_wilcoxon"].to_numpy())
    return frame, coverage


def main() -> None:
    obs, _, _, genes = prepare()
    codes, labels, detail = subtype_design(obs)
    with h5py.File(FILE, "r") as handle:
        raw = pseudobulk_csr(handle["layers/UMIs"], codes, len(labels), chunk=1024)
    tests, coverage = paired_subtype_tests(
        raw, labels, genes, detail,
        disjoint_sets(get_gene_sets()["SenMayo"], DAM_PROXY))
    RESULTS.mkdir(exist_ok=True)
    tests.to_csv(RESULTS / "original_subtype_specificity_donor_paired.csv", index=False)
    coverage.to_csv(RESULTS / "original_subtype_geneset_coverage.csv", index=False)
    receipt = {"stage": "ORIGINAL_SOURCE_SUBTYPE_COMPARATORS",
               "source": "genuine SEA-AD AnnData original source subtype annotation and UMI layer",
               "region": "MTG", "n_original_nuclei_used": int((codes >= 0).sum()),
               "n_source_MTG_donors": obs.loc[obs.region.eq("MTG"), "donor"].nunique(),
               "min_source_nuclei_per_donor_state": MIN_NUCLEI_PER_DONOR_STATE,
               "min_matched_donors_per_comparator": MIN_PAIRED_DONORS_PER_COMPARATOR,
               "n_testable_comparators": int(tests.loc[
                   tests.status.eq("EXPLORATORY_ORIGINAL_DONOR_PAIRED"), "source_comparator"].nunique()),
               "n_nonestimable_comparators": int(tests.loc[
                   tests.status.eq("NOT_ESTIMABLE_FEW_MATCHED_DONORS"), "source_comparator"].nunique()),
               "interpretation": "Within-source subtype specificity, no external state validation; original human donors are the biological replicates"}
    (RESULTS / "original_subtype_provenance.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
