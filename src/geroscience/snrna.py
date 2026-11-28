"""Descriptive pool-level evaluation of Grubman 2019 GSE138852 snRNA-seq.

Released covariates identify six TWO-DONOR library pools (e.g. AD1_AD2),
not individual participants. Nuclei are NOT independent biological replicates.
"""
from __future__ import annotations

import csv
import gzip
import re
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from geroscience.analysis import ROOT, RAW, signatures


def pool_label(cell_id: str) -> str:
    match = re.search(r"_((?:AD|Ct)\d+_(?:AD|Ct)\d+)$", cell_id)
    if not match:
        raise ValueError(f"No library-pair suffix in {cell_id}")
    return match.group(1)


def run() -> None:
    cov = pd.read_csv(RAW / "GSE138852_covariates.csv.gz", index_col=0)
    if cov.shape[0] != 13214 or cov.index.has_duplicates:
        raise ValueError("Unexpected number of unique GSE138852 nuclei")
    cov["pool"] = [pool_label(cell) for cell in cov.index]
    cov["cell_type"] = cov["oupSample.cellType"].astype(str)
    cov["condition"] = cov["oupSample.batchCond"].astype(str)
    if set(cov.condition) != {"AD", "ct"} or cov.pool.nunique() != 6:
        raise ValueError("Unexpected source pool structure")
    for pool, subset in cov.groupby("pool"):
        if subset.condition.nunique() != 1 or (pool.startswith("AD") != (subset.condition.iloc[0] == "AD")):
            raise ValueError("Disease labels conflict with source library pools")
    groups = sorted({(row.pool, row.cell_type) for row in cov.itertuples()})
    lookup = {key: i for i, key in enumerate(groups)}
    group_id = np.array([lookup[(row.pool, row.cell_type)] for row in cov.itertuples()], dtype=int)
    cell_counts = np.bincount(group_id, minlength=len(groups))
    gene_sets, _ = signatures(RAW)
    genes_required = set().union(*gene_sets.values())
    with gzip.open(RAW / "GSE138852_counts.csv.gz", "rt") as stream:
        header = next(csv.reader([next(stream)]))
        if header[1:] != list(cov.index):
            raise ValueError("Count matrix barcodes/order do not match cell metadata")
        library_totals = np.zeros(len(groups), dtype=np.float64)
        measured = {}
        observed = Counter()
        for line in stream:
            gene_token, separator, content = line.partition(",")
            if not separator:
                raise ValueError("Malformed count matrix row")
            gene = gene_token.strip().strip('"')
            vector = np.fromstring(content.strip(), sep=",", dtype=np.float64)
            if len(vector) != len(cov) or not np.isfinite(vector).all() or np.any(vector < 0):
                raise ValueError(f"Invalid count row for {gene}")
            sums = np.bincount(group_id, weights=vector, minlength=len(groups))
            library_totals += sums
            if gene in genes_required:
                measured[gene] = measured.get(gene, np.zeros(len(groups))) + sums
                observed[gene] += 1
    if np.any(library_totals <= 0) or len(measured) < 100:
        raise ValueError("Inadequate genuine gene-set coverage")
    if any(v > 1 for v in observed.values()):
        print("Duplicate source genes summed:", sum(v > 1 for v in observed.values()))
    info = pd.DataFrame(groups, columns=["pool", "cell_type"])
    info["n_nuclei"] = cell_counts
    info["condition"] = info.pool.map(lambda x: "AD" if x.startswith("AD") else "Control")
    info["library_total_counts"] = library_totals
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    info.to_csv(output / "GSE138852_pool_celltype_counts.csv", index=False)
    rows = []
    for cell_type in sorted(info.cell_type.unique()):
        if cell_type in {"doublet", "unID"}:
            continue
        selected = np.flatnonzero((info.cell_type == cell_type).to_numpy() & (cell_counts >= 10))
        if len(selected) != 6 or info.iloc[selected].condition.nunique() != 2:
            continue
        for name, genes in gene_sets.items():
            present = sorted(genes & measured.keys())
            if len(present) < 10:
                continue
            expr = np.stack([np.log2(1 + measured[g][selected] * 1e6 / library_totals[selected]) for g in present])
            sd = expr.std(axis=1, ddof=1)
            valid = sd > 1e-8
            if valid.sum() < 10:
                continue
            zscore = ((expr[valid] - expr[valid].mean(axis=1, keepdims=True)) / sd[valid, None]).mean(axis=0)
            for j, index in enumerate(selected):
                rows.append({"dataset": "GSE138852", "cell_type": cell_type, "signature": name,
                             "pool": groups[index][0], "condition": info.iloc[index].condition,
                             "score": float(zscore[j]), "n_nuclei": int(cell_counts[index]),
                             "n_variable_genes": int(valid.sum()),
                             "inference_level": "two-donor library pool, descriptive only"})
    scores = pd.DataFrame(rows)
    if scores.empty:
        raise RuntimeError("No eligible GSE138852 cell-type/pool descriptions")
    scores.to_csv(output / "GSE138852_pool_signature_scores.csv", index=False)
    summary = []
    for (celltype, signature), subset in scores.groupby(["cell_type", "signature"]):
        means = subset.groupby("condition").score.mean()
        if {"AD", "Control"} <= set(means.index):
            summary.append({"cell_type": celltype, "signature": signature,
                            "delta_AD_minus_control": float(means["AD"] - means["Control"]),
                            "n_AD_pools": int(sum(subset.condition == "AD")),
                            "n_control_pools": int(sum(subset.condition == "Control")),
                            "statistical_p": np.nan,
                            "reason": "Six pair-labelled libraries do not supply donor-level data"})
    summary = pd.DataFrame(summary)
    summary.to_csv(output / "GSE138852_celltype_descriptive_deltas.csv", index=False)
    selected = summary.loc[summary.signature.eq("SenMayo")].sort_values("delta_AD_minus_control")
    fig, ax = plt.subplots(figsize=(7, max(3, .5 * len(selected) + 1)))
    pretty = {"oligo": "Oligodendrocytes", "astro": "Astrocytes", "mg": "Microglia",
              "neuron": "Neurons", "OPC": "OPCs", "endo": "Endothelial cells"}
    ax.barh([pretty.get(v, v) for v in selected.cell_type], selected.delta_AD_minus_control,
            color=np.where(selected.delta_AD_minus_control >= 0, "#ae5a24", "#166088"))
    ax.axvline(0, color="black", lw=.7)
    ax.set_xlabel("AD - control: pooled-library SenMayo z-score (descriptive)")
    ax.set_title("GSE138852: three 2-donor libraries per condition\nNo independent-donor P values")
    fig.tight_layout()
    for extension in ("png", "pdf", "tiff"):
        fig.savefig(ROOT / "figures" / f"Fig3_GSE138852_celltype_descriptive.{extension}", dpi=300)
    plt.close(fig)
    report = ROOT / "reports" / "snrna_observations.md"
    report.write_text(
        "# Authentic public single-nucleus analysis: GSE138852\n\n"
        "13,214 nuclei and eight source annotation categories (including doublets/unidentified) were examined. "
        "The deposited cell barcodes identify six pooled library pairs, each naming two donors, "
        "three AD and three control. The deposited per-nucleus covariates do not distinguish "
        "individual donors within the pools. Thus donor-aware tests and age adjustment cannot "
        "be performed: all cell-type signature comparisons are strictly descriptive. "
        "This is not independent donor-level validation of the microarray findings.\n\n"
        "Output: results/GSE138852_* and figures/Fig3_GSE138852_*.\n"
    )
    print("GSE138852:", len(cov), "nuclei,", cov.pool.nunique(), "pooled library pairs")


if __name__ == "__main__":
    run()
