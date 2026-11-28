"""Audit the SenMayo sign conflict at the level of the *original* genes.

Significant self-contained fry, competitive CAMERA, and mean donor-paired
gene z-scores are different estimands. This module describes individual
source genes; it never manufactures a replacement gene-set p-value or
chooses a favorable method after examining the result.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from geroscience.analysis import ROOT, bh_adjust
from geroscience.source_signatures import programs
from geroscience.state_crossfit import COUNTS, DESIGN, donor_pair_indices

RES = ROOT / "results"


def audit_qlf_genes(qlf: pd.DataFrame, source_set: set[str]) -> pd.DataFrame:
    if not {"gene", "logFC", "F", "PValue", "FDR"} <= set(qlf):
        raise ValueError("Executed original edgeR QLF result does not have genuine gene statistics")
    if qlf.gene.duplicated().any():
        raise ValueError("Duplicated original differential-expression gene identifiers")
    chosen = qlf[qlf.gene.isin(source_set)].copy()
    if len(chosen) < 50:
        raise ValueError("Too few frozen, real SenMayo genes passed original edgeR QLF filtering")
    if not chosen.FDR.between(0, 1).all() or not np.isfinite(chosen.logFC).all():
        raise ValueError("Original gene-level QLF inference malformed")
    chosen = chosen.rename(columns={"logFC": "edger_QLF_log2FC_M3_vs_other",
                                    "F": "edger_QLF_F", "PValue": "edger_QLF_p",
                                    "FDR": "edger_QLF_transcriptome_FDR"})
    chosen["edger_QLF_direction"] = np.where(
        chosen.edger_QLF_log2FC_M3_vs_other > 0, "up", "down")
    return chosen.sort_values("gene").reset_index(drop=True)


def add_mtg_donor_paired_gene_scores(qlf_only: pd.DataFrame, counts: pd.DataFrame,
                                     meta: pd.DataFrame) -> pd.DataFrame:
    if counts.index.has_duplicates or not counts.columns.is_unique:
        raise ValueError("Original source MTG pseudobulk count features not unique")
    original_donors, mi, oi = donor_pair_indices(meta, counts.columns)
    if len(original_donors) < 50:
        raise ValueError("Original donor-paired MTG gene audit needs independent source donors")
    universe = pd.Index(counts.index.astype(str))
    expected = set(qlf_only.gene)
    if not expected <= set(universe):
        raise ValueError("Executed edgeR gene set not found in original source count matrix")
    raw = counts.loc[qlf_only.gene].to_numpy(dtype=float)
    full_depth = counts.sum(axis=0).to_numpy(dtype=float)
    if (full_depth <= 0).any() or (raw < 0).any():
        raise ValueError("Original gene expression counts invalid")
    x = np.log2(raw / full_depth[None, :] * 1e6 + 1)
    sd = x.std(axis=1, ddof=1)
    if (sd <= 1e-8).any():
        raise ValueError("Previously edgeR-filtered SenMayo gene has no original MTG variance")
    gene_z = (x - x.mean(axis=1, keepdims=True)) / sd[:, None]
    donor_diff = gene_z[:, mi] - gene_z[:, oi]
    mean = donor_diff.mean(axis=1)
    stderr = donor_diff.std(axis=1, ddof=1) / np.sqrt(len(original_donors))
    tstat = mean / stderr
    p = 2 * stats.t.sf(np.abs(tstat), df=len(original_donors) - 1)
    result = qlf_only.copy()
    result["n_original_paired_MTG_donors"] = len(original_donors)
    result["mtg_only_mean_paired_gene_zscore"] = mean
    result["mtg_only_gene_paired_95CI_low"] = mean - stats.t.ppf(.975, len(original_donors)-1) * stderr
    result["mtg_only_gene_paired_95CI_high"] = mean + stats.t.ppf(.975, len(original_donors)-1) * stderr
    result["mtg_only_gene_paired_p"] = p
    result["mtg_only_gene_paired_BH_within_SenMayo"] = bh_adjust(np.asarray(p))
    result["gene_score_vs_QLF_logFC_sign_mismatch"] = (
        np.sign(result.mtg_only_mean_paired_gene_zscore) !=
        np.sign(result.edger_QLF_log2FC_M3_vs_other))
    return result


def summarize(audit: pd.DataFrame, source_size: int) -> dict:
    e = audit.edger_QLF_log2FC_M3_vs_other
    summary = {
        "frozen_source": "Saul et al. 2022 human SenMayo original Excel; no posthoc gene-set respecification",
        "n_original_SenMayo_genes": source_size,
        "n_SenMayo_genes_after_original_edgeR_filter": len(audit),
        "n_source_SenMayo_genes_not_tested_in_edgeR": source_size - len(audit),
        "n_QLF_positive_log2FC": int((e > 0).sum()),
        "n_QLF_negative_log2FC": int((e < 0).sum()),
        "n_QLF_positive_transcriptome_FDR_lt_0_05": int(((e > 0) & (audit.edger_QLF_transcriptome_FDR < .05)).sum()),
        "n_QLF_negative_transcriptome_FDR_lt_0_05": int(((e < 0) & (audit.edger_QLF_transcriptome_FDR < .05)).sum()),
        "median_QLF_log2FC": float(e.median()),
        "mean_QLF_log2FC": float(e.mean()),
        "source_MTG_gene_paired_scores_executed": "mtg_only_mean_paired_gene_zscore" in audit,
        "source_gene_level_inference": "Genuine donor paired edgeR QLF; per-gene z-score sensitivity if source MTG UMI table available",
        "interpretation_limit": "Gene sign counts do not reconstruct limma CAMERA/fry test statistics or establish p16/p21 senescence identity",
    }
    if "mtg_only_mean_paired_gene_zscore" in audit:
        g = audit.mtg_only_mean_paired_gene_zscore
        summary.update({"n_paired_score_positive_genes": int((g > 0).sum()),
                        "n_paired_score_negative_genes": int((g < 0).sum()),
                        "mean_paired_SenMayo_zscore": float(g.mean()),
                        "n_genes_QLF_vs_paired_sign_mismatch": int(audit.gene_score_vs_QLF_logFC_sign_mismatch.sum())})
        known = RES / "MTG_score_CAMERA_fry_direction_reconciliation.csv"
        if known.exists():
            r = pd.read_csv(known).set_index("signature").loc["SenMayo"]
            reference = float(r.mtg_only_paired_mean_zscore)
            if abs(summary["mean_paired_SenMayo_zscore"] - reference) > 1e-8:
                raise ValueError("Genewise original donor score does not reconstruct published robustness analysis MTG-only SenMayo mean")
            summary["mtg_only_program_mean_reconstruction_verified"] = True
    return summary


def main() -> None:
    source = programs()["SenMayo"]
    audit = audit_qlf_genes(pd.read_csv(RES / "MTG_M3_vs_other_donor_paired_edger_QLF.csv.gz"), source)
    if COUNTS.exists() and DESIGN.exists():
        audit = add_mtg_donor_paired_gene_scores(
            audit, pd.read_csv(COUNTS, sep="\t", index_col=0), pd.read_csv(DESIGN))
    summary = summarize(audit, len(source))
    audit.to_csv(RES / "SenMayo_original_gene_direction_audit.csv", index=False)
    (RES / "SenMayo_gene_direction_provenance.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
