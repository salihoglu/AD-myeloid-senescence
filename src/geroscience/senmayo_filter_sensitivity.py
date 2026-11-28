"""Original-source SenMayo gene-filter sensitivity on identical MTG donor pairs.

Reconstruct the exact historical multi-region source-discovery analysis expression mask from its
original integer-UMI cache and the edgeR QLF tested-gene mask from genuine
edgeR results. Project both masks onto one frozen 66-donor MTG contrast.
No genes, patients, effects, or reference outcomes are imputed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from geroscience.analysis import ROOT, bh_adjust
from geroscience.donor_pseudobulk import get_gene_sets
from geroscience.sparse_h5ad import log_cpm
from geroscience.microglia_state import select_pairs, STATE
from geroscience.disjoint_programs import source_matrix, pooled_gene_z


RESULTS = ROOT / "results"
MTG_COUNTS = ROOT / "data/processed/seaad_MTG_M3_other_raw_UMIs.tsv.gz"
MTG_DESIGN = RESULTS / "seaad_MTG_M3_other_design.csv"
MULTIREGION_COUNTS = ROOT / "data/processed/M3_vs_other_integer_pseudobulk.npz"
NUCLEI_PER_STATE = RESULTS / "seaad_immune_captured_subtype_counts.csv"
EDGE_R_GENES = RESULTS / "MTG_M3_vs_other_donor_paired_edger_QLF.csv.gz"
OLD_SCORE_RECONCILIATION = RESULTS / "MTG_score_CAMERA_fry_direction_reconciliation.csv"
ORIGINAL_SCORE = RESULTS / "M3_vs_other_paired_senescence_signatures.csv"
FULL_SCORE = RESULTS / "disjoint_donor_tests.csv"


def paired_delta(z: np.ndarray, gene_indices: np.ndarray, n: int) -> np.ndarray:
    """All filters share *exactly* this pooled-MTG normalization and donors."""
    if len(z) != 2*n:
        raise ValueError("Paired score contains a different number of original libraries")
    if gene_indices.size < 10 or len(np.unique(gene_indices)) != len(gene_indices):
        raise ValueError("Filtered source SenMayo program has insufficient/duplicate genes")
    effect = z[:, gene_indices].mean(axis=1)
    return effect[:n] - effect[n:]


def historical_multiregion_filter(
    *, cache: Path, captured_path: Path, mtg_genes: np.ndarray,
    mtg_counts: np.ndarray, mtg_donors: list[str], signature: set[str]
) -> set[str]:
    """Reproduce source-discovery analysis's global >=5 UMI in >= floor(n_pairs*2/7) filter.

    Original source-discovery analysis also imposes >=20 M3 and >=30 other nuclei before selecting
    donor-region pairs. A checksum-like exact MTG UMI crosswalk prevents use
    of an old cache from a different SEA-AD preparation.
    """
    with np.load(cache, allow_pickle=False) as archive:
        labels = archive["labels"].astype(str)
        genes = archive["genes"].astype(str)
        raw = archive["counts"]
    if len(genes) != raw.shape[1] or len(labels) != raw.shape[0]:
        raise ValueError("Original source multi-region count/cache dimensions disagree")
    if len(set(genes)) != len(genes) or len(set(labels)) != len(labels):
        raise ValueError("Original SEA-AD gene or donor/region keys are duplicated")
    if set(genes) != set(mtg_genes):
        raise ValueError("source-discovery analysis multi-region and MTG sources use different gene universes")
    if not np.isfinite(raw).all() or (raw < 0).any() or not np.array_equal(raw, np.rint(raw)):
        raise ValueError("Original multi-region counts are not integer UMIs")

    captured = pd.read_csv(captured_path)
    required = {"donor", "region", STATE}
    if not required.issubset(captured.columns):
        raise ValueError("Cannot reconstruct original source nucleus thresholds")
    if captured.duplicated(["donor", "region"]).any():
        raise ValueError("Ambiguous donor/region counts in source nuclei table")
    micro_columns = captured.filter(regex="^Micro-PVM").columns
    if STATE not in micro_columns:
        raise ValueError("Missing original Micro-PVM subtype-count columns")
    captured["n_nuclei"] = captured[micro_columns].sum(axis=1)
    eligible = captured.loc[(captured[STATE] >= 20) &
                            (captured.n_nuclei - captured[STATE] >= 30)]
    accepted = set(eligible.donor.astype(str) + "|" + eligible.region.astype(str))
    names, mi, oi = select_pairs(raw, labels)
    pick = np.array([name in accepted for name in names])
    names, mi, oi = names[pick], mi[pick], oi[pick]
    if len(names) < 150:
        raise ValueError("Original historical regional pairing not recovered")

    mtg_mask = np.array([name.endswith("|MTG") for name in names])
    original_mtg = [name.split("|")[0] for name in names[mtg_mask]]
    if original_mtg != mtg_donors:
        raise ValueError("Old regional cache and MTG experiment have different donors/order")
    loc = pd.Index(genes).get_indexer(mtg_genes)
    if (loc < 0).any():
        raise ValueError("Original source gene order cannot be reconciled")
    # True count equality for *every* gene and both original states.
    if not np.array_equal(raw[mi[mtg_mask]][:, loc], mtg_counts[:len(mtg_donors)]) or not np.array_equal(
        raw[oi[mtg_mask]][:, loc], mtg_counts[len(mtg_donors):]
    ):
        raise ValueError("Original multiregion/MTG UMI identities do not match")

    jointly = np.concatenate([raw[mi], raw[oi]], axis=0)
    keep = (jointly >= 5).sum(axis=0) >= len(jointly) // 7
    eligible_idx = np.flatnonzero(keep & np.isin(genes, list(signature)))
    if len(eligible_idx) < 10:
        raise ValueError("Historical SenMayo gene set not recovered")
    # analysis signature_score drops gene-wise zero-variance features *after* filtering.
    keep_sd = log_cpm(jointly)[:, eligible_idx].std(axis=0, ddof=1) > 1e-8
    return set(genes[eligible_idx[keep_sd]])


def analysis(
    mtg_counts: np.ndarray, genes: np.ndarray, donors: list[str],
    signature: set[str], old: set[str], edge: set[str]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if len(set(donors)) != len(donors) or len(donors) < 35:
        raise ValueError("Independent MTG donors are missing or repeated")
    if len(genes) != mtg_counts.shape[1]:
        raise ValueError("Input gene matrix shape mismatch")
    if len(set(genes)) != len(genes) or not np.isfinite(mtg_counts).all() or (mtg_counts < 0).any():
        raise ValueError("Invalid source gene identifiers or nonnegative source UMI matrix")
    z = pooled_gene_z(mtg_counts)
    index = {gene: i for i, gene in enumerate(genes)}
    sets = {
        "MTG_all_variable_assayed": signature,
        "MTG_historical_multiregion_filter": signature & old,
        "MTG_edgeR_filterByExpr": signature & edge,
    }
    valid = {gene for gene, idx in index.items() if np.var(z[:, idx]) > 1e-9}
    members, donor_rows, tests = [], [], []
    for gene in sorted(signature):
        members.append({"gene": gene, "measured_MTG": gene in index,
                        "variable_MTG": gene in valid, "historical_regional_filter": gene in old,
                        "edgeR_filterByExpr": gene in edge})
    for name, expected in sets.items():
        selected = sorted(expected & valid)
        indices = np.asarray([index[g] for g in selected], dtype=int)
        delta = paired_delta(z, indices, len(donors))
        sd = float(np.std(delta, ddof=1))
        sem = float(stats.sem(delta))
        mean = float(np.mean(delta))
        ci = float(stats.t.ppf(.975, len(donors)-1)) * sem
        t_p = float(stats.ttest_1samp(delta, 0).pvalue) if sd > 0 else 1.0
        w_p = float(stats.wilcoxon(delta).pvalue) if np.any(delta != 0) else 1.0
        tests.append({"filter": name, "n_senmayo_defined": len(signature),
                      "n_measured_and_variable_filter_genes": len(selected),
                      "n_paired_original_donors": len(donors),
                      "mean_M3_minus_Other_pooled_gene_z": mean,
                      "ci95_low": mean-ci, "ci95_high": mean+ci,
                      "p_paired_t": t_p, "p_paired_wilcoxon": w_p})
        donor_rows.extend({"donor": d, "filter": name,
                           "M3_minus_Other_pooled_gene_z": float(x)}
                          for d, x in zip(donors, delta))
    summary = pd.DataFrame(tests)
    summary["q_BH_paired_wilcoxon_three_correlated_sensitivity_tests"] = bh_adjust(
        summary.p_paired_wilcoxon.to_numpy())
    return pd.DataFrame(members), pd.DataFrame(donor_rows), summary


def audit_previous_outputs(summary: pd.DataFrame, old_scores: pd.DataFrame,
                           reconciliation: pd.DataFrame, full: pd.DataFrame) -> dict:
    """Fail if prior run's gene counts/MTG mean change under identical inputs."""
    original = old_scores.loc[(old_scores.region == "MTG") &
                              (old_scores.signature == "SenMayo")]
    filtered_reference = reconciliation.loc[reconciliation.signature == "SenMayo"]
    full_reference = full.loc[full.signature == "SenMayo_full"]
    if len(filtered_reference) != 1 or len(full_reference) != 1 or len(original) < 35:
        raise ValueError("Missing unique historical original-data SenMayo reference")
    if original.donor.duplicated().any() or original.n_covered.nunique() != 1:
        raise ValueError("Original SenMayo donor identity/coverage inconsistent")
    get = summary.set_index("filter")
    a = get.loc["MTG_all_variable_assayed"]
    b = get.loc["MTG_historical_multiregion_filter"]
    c = get.loc["MTG_edgeR_filterByExpr"]
    if int(b.n_measured_and_variable_filter_genes) != int(original.n_covered.iloc[0]):
        raise ValueError("Historical source-discovery analysis 10-region gene filter was not reconstructed")
    if int(c.n_measured_and_variable_filter_genes) != int(filtered_reference.iloc[0].mtg_only_n_QLF_filtered_set_genes):
        raise ValueError("Old robustness analysis MTG edgeR-filtered gene universe does not match")
    if int(a.n_paired_original_donors) != int(full_reference.iloc[0].n_independent_donors) or int(
        c.n_paired_original_donors) != int(filtered_reference.iloc[0].mtg_only_n_original_paired_donors
    ):
        raise ValueError("Historical and current MTG donors differ")
    if not np.isclose(a.mean_M3_minus_Other_pooled_gene_z,
                      full_reference.iloc[0].mean_M3_minus_other, rtol=0, atol=1e-9):
        raise ValueError("Original disjoint-program analysis all-variable source gene score could not be reproduced")
    if not np.isclose(c.mean_M3_minus_Other_pooled_gene_z,
                      filtered_reference.iloc[0].mtg_only_paired_mean_zscore, rtol=0, atol=1e-9):
        raise ValueError("Original robustness analysis edgeR-filtered MTG source gene score could not be reproduced")
    return {"historical_10_region_SenMayo_genes": int(original.n_covered.iloc[0]),
            "edgeR_MTG_filterByExpr_SenMayo_genes": int(filtered_reference.iloc[0].mtg_only_n_QLF_filtered_set_genes),
            "current_MTG_all_variable_SenMayo_genes": int(a.n_measured_and_variable_filter_genes),
            "mtg_filtered_score_reproduced_exact_tolerance": True,
            "mtg_full_score_reproduced_exact_tolerance": True}


def main() -> None:
    required = [MTG_COUNTS, MTG_DESIGN, MULTIREGION_COUNTS, NUCLEI_PER_STATE,
                EDGE_R_GENES, OLD_SCORE_RECONCILIATION, ORIGINAL_SCORE, FULL_SCORE]
    absent = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    if absent:
        raise FileNotFoundError("Real original source inputs required: " + ", ".join(absent))
    signature = get_gene_sets()["SenMayo"]
    counts = pd.read_csv(MTG_COUNTS, sep="\t", index_col="gene")
    raw, genes, donors = source_matrix(counts, pd.read_csv(MTG_DESIGN))
    prior = historical_multiregion_filter(
        cache=MULTIREGION_COUNTS, captured_path=NUCLEI_PER_STATE,
        mtg_genes=genes, mtg_counts=raw, mtg_donors=donors, signature=signature)
    qlf = pd.read_csv(EDGE_R_GENES)
    if "gene" not in qlf or qlf.gene.isna().any() or qlf.gene.duplicated().any():
        raise ValueError("Genuine edgeR original gene test list missing/duplicated")
    edger = set(qlf.gene.astype(str))
    if not edger <= set(genes):
        raise ValueError("edgeR output includes genes absent from genuine MTG UMIs")
    membership, per_donor, summary = analysis(raw, genes, donors, signature, prior, edger)
    earlier = audit_previous_outputs(
        summary, pd.read_csv(ORIGINAL_SCORE), pd.read_csv(OLD_SCORE_RECONCILIATION),
        pd.read_csv(FULL_SCORE))
    RESULTS.mkdir(parents=True, exist_ok=True)
    membership.to_csv(RESULTS / "senmayo_gene_filter_membership.csv", index=False)
    per_donor.to_csv(RESULTS / "senmayo_filter_matched_donor_scores.csv", index=False)
    summary.to_csv(RESULTS / "senmayo_filter_sensitivity_summary.csv", index=False)
    receipt = {"source": "same original SEA-AD MTG M3-vs-Other integer UMI pairs",
               "n_independent_matched_donors": len(donors),
               "n_original_senmayo_genes": len(signature),
               "source_filter": "source-discovery analysis: >=5 UMI in >= floor(n_selected_multiregion_pairs*2/7) libraries, then SD>1e-8",
               "mtg_filter": "edgeR filterByExpr with paired donor design; exact QLF tested genes",
               "matched_score": "all variants: log2(1+CPM) on original MTG UMIs; z per gene over the same 132 samples; donor M3-Other",
               "legacy_score_warning": "original source-discovery analysis uses 10-region scaling; original source-discovery analysis effect must not be compared numerically to these MTG-only effects",
               "raw_source_crosswalk_checked": True,
               "historical_control": earlier,
               "gene_membership_sha256": hashlib.sha256(membership.to_csv(index=False).encode()).hexdigest(),
               "exploratory_analyses": True,
               "senescence_cell_identity_proven": False}
    (RESULTS / "senmayo_filter_sensitivity_provenance.json").write_text(
        json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
