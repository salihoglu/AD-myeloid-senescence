"""Actual paired RNA and ATAC counts from GSE214979, donor-aware.

This study has a critical source confound: all seven AD donors are labelled
BA46 while seven of eight controls are labelled BA9/DLPFC. Accordingly its
case-control molecular coefficients must NOT be claimed as replication. We
quantify matched cell-type RNA/locus-accessibility co-variation and make this
restriction machine-readable. Chromatin peaks within a gene body ±2kb are
*proximity features*, NOT experimentally verified cis-regulatory contacts.
"""
from __future__ import annotations

import re

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from geroscience.analysis import ROOT, bh_adjust, signature_score
from geroscience.seaad_multiregion import gene_sets
from geroscience.sparse_h5ad import pseudobulk_csc, log_cpm

MATRIX = ROOT / "data/external/GSE214979_filtered_feature_bc_matrix.h5"
META = ROOT / "data/external/GSE214979_cell_metadata.csv.gz"
CACHE = ROOT / "data/processed/gse214979_multiome_pseudobulk.npz"
GLIA = {"Microglia", "Astrocytes", "Oligodendrocytes"}
INTERVAL_RE = re.compile(r"^(chr[^:]+):(\d+)-(\d+)$")


def read_source() -> tuple[pd.DataFrame, np.ndarray, np.ndarray,
                            np.ndarray, np.ndarray, np.ndarray]:
    meta = pd.read_csv(META, low_memory=False)
    if len(meta) != 105332 or meta["id"].nunique() != 15:
        raise ValueError("GSE214979 source identity changed: 105332 nuclei / 15 original donors")
    if meta["Unnamed: 0"].duplicated().any() or meta["Unnamed: 0"].isna().any():
        raise ValueError("Missing or repeated authentic source nucleus barcode")
    for column in ("Status", "Age", "Sex", "structure"):
        if meta.groupby("id")[column].nunique(dropna=False).max() != 1:
            raise ValueError(f"GSE214979 original donor {column} inconsistent")
    if meta.groupby("id").first().Status.value_counts().to_dict() != {"Ctrl": 8, "AD": 7}:
        raise ValueError("GSE214979 original cohort disease categories changed")
    if set(meta["predicted.id"]) != {"Excitatory", "Inhibitory", "Oligodendrocytes",
                                     "Astrocytes", "OPCs", "Microglia", "Pericytes", "Endothelial"}:
        raise ValueError("Source-derived original cell type labels changed")
    with h5py.File(MATRIX, "r") as file:
        mat = file["matrix"]
        barcode = np.asarray([v.decode("utf-8") for v in mat["barcodes"][:]],
                             dtype="U64")
        if not np.array_equal(barcode, meta["Unnamed: 0"].to_numpy()):
            raise ValueError("GSE214979 source H5 nucleo-barcode order does not match CSV")
        features = mat["features"]
        symbols = np.asarray([v.decode("utf-8") for v in features["name"][:]],
                             dtype="U128")
        types = np.asarray([v.decode("utf-8") for v in features["feature_type"][:]],
                           dtype="U32")
        intervals = np.asarray([v.decode("utf-8") for v in features["interval"][:]],
                               dtype="U128")
        if ((types == "Gene Expression").sum() != 36601
                or (types == "Peaks").sum() != 150614):
            raise ValueError("Original paired RNA/ATAC feature dimensions changed")
        keys = meta["id"].astype(str) + "|" + meta["predicted.id"].astype(str)
        labels, group_codes = np.unique(np.asarray(keys.tolist(), dtype="U128"),
                                        return_inverse=True)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        if CACHE.is_file():
            cached = np.load(CACHE, allow_pickle=False)
            if not (np.array_equal(cached["labels"], labels)
                    and np.array_equal(cached["symbols"], symbols)):
                raise ValueError("Cached donor/cell/feature identities differ from original sources")
            counts = cached["counts"]
        else:
            counts = pseudobulk_csc(mat, group_codes, len(labels), chunk=512)
            np.savez_compressed(CACHE, labels=labels, symbols=symbols, counts=counts)
        if counts.shape != (len(symbols), len(labels)) or (counts < 0).any():
            raise ValueError("Invalid matched RNA/ATAC donor-level count aggregation")
    return meta, counts, labels, symbols, types, intervals


def peak_loci(symbols: np.ndarray, intervals: np.ndarray,
              types: np.ndarray, gene_set: set[str],
              flank: int = 2000) -> dict[str, np.ndarray]:
    """Nearby peaks based on original genome intervals; no strand/promoter claim."""
    gene_indices = np.flatnonzero(types == "Gene Expression")
    peak_indices = np.flatnonzero(types == "Peaks")
    per_chrom: dict[str, list[tuple[int, int]]] = {}
    for original in peak_indices:
        parsed = INTERVAL_RE.fullmatch(intervals[original])
        if parsed:
            chrom, start, stop = parsed.group(1), int(parsed.group(2)), int(parsed.group(3))
            per_chrom.setdefault(chrom, []).append(((start + stop) // 2, int(original)))
    lookup = {}
    for chrom, mapping in per_chrom.items():
        mapping.sort()
        per_chrom[chrom] = (np.array([p for p, _ in mapping], dtype=np.int64),
                            np.array([i for _, i in mapping], dtype=np.int32))
    gene_symbols = pd.Index(symbols[gene_indices])
    ambiguous = set(gene_symbols[gene_symbols.duplicated(keep=False)].astype(str))
    for row in gene_indices:
        name = str(symbols[row])
        # Multi-mapping symbols have no unique genomic position. Their RNA
        # counts may be summed, but they cannot certify a cis genomic locus.
        if name not in gene_set or name in lookup or name in ambiguous:
            continue
        parsed = INTERVAL_RE.fullmatch(intervals[row])
        if not parsed or parsed.group(1) not in per_chrom:
            continue
        chrom, start, stop = parsed.group(1), int(parsed.group(2)), int(parsed.group(3))
        if start > stop:
            start, stop = stop, start
        positions, ordered = per_chrom[chrom]
        a = np.searchsorted(positions, max(0, start-flank), side="left")
        b = np.searchsorted(positions, stop+flank, side="right")
        if a < b:
            lookup[name] = ordered[a:b]
    return lookup


def zscore_genes(data: np.ndarray) -> np.ndarray:
    values = np.asarray(data, dtype=float)
    mean = values.mean(axis=1, keepdims=True)
    sd = values.std(axis=1, ddof=1, keepdims=True)
    return np.divide(values-mean, sd, out=np.zeros_like(values), where=sd > 1e-8)


def matched_locus_score(rna: np.ndarray, atac: np.ndarray,
                        gene_names: np.ndarray, locus: dict[str, np.ndarray],
                        n_gene_min: int = 10) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Donor vectors with equal gene weighting; each gene's peaks averaged."""
    lookup = {str(g): i for i, g in enumerate(gene_names)}
    rna_z = zscore_genes(rna)
    atac_z = zscore_genes(atac)
    rna_rows, atac_rows = [], []
    peak_union = set()
    for gene, peak_idx in locus.items():
        if gene not in lookup:
            continue
        g = lookup[gene]
        if rna_z[g].std() <= 1e-8:
            continue
        rna_rows.append(rna_z[g])
        atac_rows.append(atac_z[peak_idx].mean(axis=0))
        peak_union.update(peak_idx.tolist())
    if len(rna_rows) < n_gene_min:
        raise ValueError(f"Only {len(rna_rows)} authentic paired variable RNA gene loci")
    return np.mean(rna_rows, axis=0), np.mean(atac_rows, axis=0), len(rna_rows), len(peak_union)


def run() -> None:
    resultdir, reportdir, figdir = (ROOT / x for x in ("results", "reports", "figures"))
    for folder in (resultdir, reportdir, figdir):
        folder.mkdir(exist_ok=True)
    metadata, counts, labels, features, feature_types, intervals = read_source()
    donors = metadata.groupby("id", sort=True).first()
    clinical = donors[["Age", "Sex", "Status", "structure", "Repository", "PMI..h.", "RIN"]].copy()
    clinical.index.name = "original_donor_id"
    clinical.to_csv(resultdir / "gse214979_source_donor_clinical.csv")
    geo_conf = pd.crosstab(donors.structure, donors.Status)
    geo_conf.to_csv(resultdir / "gse214979_region_diagnosis_confound.csv")
    if geo_conf.loc["BA46", "AD"] != 7 or geo_conf.loc["BA46", "Ctrl"] != 1:
        raise ValueError("Original anatomical label–diagnosis confound unexpectedly changed")
    # Explicit stop condition: no automated 'validated AD signature' claims.
    audit = pd.DataFrame([{"dataset": "GSE214979", "original_donors": 15,
                           "AD_donors": 7, "control_donors": 8,
                           "AD_BA46_donors": 7, "control_BA46_donors": 1,
                           "identifiable_region_stratified_AD_effect": False,
                           "AD_case_control_model_in_primary_replication": False,
                           "reason": "Disease groups nearly aliased with original BA46 versus BA9/DLPFC source site labels"}])
    audit.to_csv(resultdir / "gse214979_nonidentifiability_audit.csv", index=False)
    n_by_donor = pd.crosstab(metadata["id"], metadata["predicted.id"])
    n_by_donor.rename_axis(index="donor").to_csv(resultdir / "gse214979_nuclei_by_donor_celltype.csv")
    gene_mask = feature_types == "Gene Expression"
    peak_mask = feature_types == "Peaks"
    source_gene_symbols = features[gene_mask]
    ambiguous_count = int(pd.Index(source_gene_symbols).duplicated().sum())
    sets = gene_sets()
    locus_sets = {key: peak_loci(features, intervals, feature_types, geneset)
                  for key, geneset in sets.items()}
    rows, scored = [], []
    for cell_type in sorted(GLIA):
        # One source donor supplies only 17 microglial nuclei. Exclude that
        # donor from the microglia stratum under a fixed >=25-nucleus rule;
        # do not silently claim 15 analyzable microglia donor aggregates.
        kept_donors = donors.index[n_by_donor.loc[donors.index, cell_type].ge(25)]
        if len(kept_donors) < 12:
            raise ValueError(f"Too few well-covered original {cell_type} donors")
        wanted = [f"{donor}|{cell_type}" for donor in kept_donors]
        if not set(wanted) <= set(labels):
            raise ValueError(f"Original {cell_type} not observed for all independent donors")
        col_idx = pd.Index(labels).get_indexer(wanted)
        rna_counts = counts[gene_mask][:, col_idx].T
        peak_counts = counts[peak_mask][:, col_idx].T
        # Original Ensembl IDs are unique, but 10 gene SYMBOLS each appear
        # twice. Sum their distinct raw-feature counts BEFORE normalization;
        # ambiguous loci are excluded from coordinate-based ATAC pairing.
        rna_by_gene = pd.DataFrame(rna_counts.T, index=source_gene_symbols).groupby(
            level=0, sort=True).sum()
        genes = rna_by_gene.index.to_numpy(dtype=str)
        gene_log = log_cpm(rna_by_gene.to_numpy().T).T
        peak_log = log_cpm(peak_counts).T
        # Use source peak indices (across the original concatenated matrix).
        all_peak_ids = np.flatnonzero(peak_mask)
        translate = np.full(len(features), -1, dtype=np.int32)
        translate[all_peak_ids] = np.arange(len(all_peak_ids))
        rna_expression = pd.DataFrame(gene_log, index=genes,
                                      columns=kept_donors.astype(str))
        for signature, gene_set in sets.items():
            try:
                rna_score, coverage = signature_score(rna_expression, gene_set)
            except ValueError:
                continue
            prox = locus_sets[signature]
            translated = {g: translate[peak_idx] for g, peak_idx in prox.items()
                          if np.all(translate[peak_idx] >= 0)}
            try:
                paired_rna, atac_score, n_loci, n_peaks = matched_locus_score(
                    gene_log, peak_log, genes, translated)
            except ValueError:
                continue
            rho, p = stats.spearmanr(paired_rna, atac_score)
            if not np.isfinite(rho):
                raise ValueError("Nonfinite matched original-donor RNA–ATAC correlation")
            rho_loo = []
            for omit in range(len(kept_donors)):
                keep = np.arange(len(kept_donors)) != omit
                rho_loo.append(float(stats.spearmanr(paired_rna[keep], atac_score[keep]).statistic))
            rows.append({"source": "GSE214979", "cell_type": cell_type, "signature": signature,
                         "n_original_donors": len(kept_donors),
                         "n_source_donors_total": len(donors),
                         "n_min_nuclei_per_donor": 25,
                         "n_rna_signature_genes": coverage,
                         "n_paired_gene_loci": n_loci, "n_nearby_accessible_peaks": n_peaks,
                         "rho_spearman_matched_rna_atac": float(rho), "p_nominal": float(p),
                         "min_rho_leave_one_donor_out": min(rho_loo),
                         "max_rho_leave_one_donor_out": max(rho_loo),
                         "genomic_definition": "original gene body +/- 2kb; peak midpoints",
                         "disease_inference_allowed": False})
            scored.extend({"donor": str(donor), "cell_type": cell_type,
                           "signature": signature, "RNA_gene_locus_score": float(r),
                           "ATAC_proximal_peak_score": float(a),
                           "AD_source_label": str(donors.loc[donor, "Status"]),
                           "source_structure": str(donors.loc[donor, "structure"])}
                          for donor, r, a in zip(kept_donors, paired_rna, atac_score))
    out = pd.DataFrame(rows)
    if len(out) < 9:
        raise ValueError("Fewer than 9 original paired RNA/ATAC donor contrasts")
    out["fdr_cross_modality_family"] = bh_adjust(out.p_nominal.to_numpy())
    out.to_csv(resultdir / "gse214979_matched_rna_atac_correlations.csv", index=False)
    pd.DataFrame(scored).to_csv(resultdir / "gse214979_matched_donor_scores.csv", index=False)
    qc = pd.DataFrame([{"dataset": "GSE214979", "n_nuclei": len(metadata),
                        "independent_donors": len(donors),
                        "RNA_genes": int(gene_mask.sum()), "ATAC_peaks": int(peak_mask.sum()),
                        "donor_celltype_aggregates": len(labels),
                        "duplicate_source_gene_symbols_collapsed_by_raw_count_sum": ambiguous_count,
                        "n_matched_signature_tests": len(out),
                        "fully_confounded_disease_anatomy": True}])
    qc.to_csv(resultdir / "gse214979_source_qc.csv", index=False)
    order = out.pivot(index="cell_type", columns="signature",
                      values="rho_spearman_matched_rna_atac").sort_index()
    fig, ax = plt.subplots(figsize=(10.5, 4.3))
    canvas = ax.imshow(order, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
    short_labels = {"Reactome_Cellular_Senescence": "Cell senescence",
                    "Reactome_DNA_Damage_Senescence": "DNA damage",
                    "Reactome_Innate_Immune": "Innate immunity",
                    "Reactome_Interferon": "Interferon",
                    "Reactome_SASP": "SASP",
                    "SenMayo": "SenMayo", "SenePy_Universal_Human": "SenePy human"}
    ax.set(yticks=np.arange(len(order.index)), yticklabels=order.index,
           xticks=np.arange(len(order.columns)),
           xticklabels=[short_labels.get(name, name) for name in order.columns],
           title="GSE214979: matched donor-pseudobulk RNA–ATAC locus correlation")
    ax.tick_params(axis="x", labelrotation=25, labelsize=9)
    for row_idx in range(order.shape[0]):
        for column_idx in range(order.shape[1]):
            value = order.iloc[row_idx, column_idx]
            if np.isfinite(value):
                ax.text(column_idx, row_idx, f"{value:+.2f}", ha="center", va="center",
                        color="white" if abs(value) > .65 else "black", fontsize=9)
    fig.colorbar(canvas, ax=ax, label="Spearman rho (14–15 donors)", shrink=.85)
    fig.tight_layout()
    for suffix in ("pdf", "png", "tiff"):
        fig.savefig(figdir / f"Fig13_GSE214979_RNA_ATAC_pairing.{suffix}",
                    dpi=250 if suffix != "pdf" else None)
    plt.close(fig)
    (reportdir / "multiome_execution.md").write_text(
        "# Executed GEO GSE214979 paired gene expression and chromatin accessibility\n\n"
        f"The original 105,332 paired assay nuclei yield 36,601 RNA features and "
        f"150,614 peak features aggregated into {len(labels)} donor×cell-type units "
        f"from only **15** biological people (7 AD / 8 controls). "
        "Matched RNA and peak counts are sourced from the SAME 10X Multiome file. "
        "One microglial donor has only 17 source nuclei and is excluded under "
        "the predeclared >=25-nuclei-per-donor QC rule: this class therefore "
        "uses 14 donors, while astrocytes and oligodendrocytes use 15. "
        f"Ten duplicated original gene SYMBOLS are collapsed by raw count "
        "SUM; ambiguous genomic loci are not assigned to nearby peaks.\n\n"
        "## Critical identifiability limitation\n\n"
        "**All 7 AD donors carry the BA46 source structure label whereas "
        "only 1 of 8 controls does.** The other controls are BA9 or DLPFC. "
        "Donor disease status and anatomical/source labelling are effectively "
        "confounded; no age-adjusted AD-versus-control P value or independent "
        "disease replication is asserted. The original labels must not be changed.\n\n"
        "## Within-donor, cross-modality analysis\n\n"
        "The distinct matched donor×cell-type RNA/ATAC feature sets support "
        f"{len(out)} exploratory RNA–gene-locus ATAC correlations with family-wise BH "
        "across actual tested comparisons and donor deletion ranges. "
        "Peak selection uses original genomic gene spans ±2 kb; no strand-aware "
        "TSS or experimentally confirmed cis interactions are assumed. "
        "Correlations are neither cell-level independent samples nor proof of "
        "transcriptional regulation. Unmodelled batch effects remain possible.\n"
    )
    print(f"GEO GSE214979 multiregion analysis DONE: 105332 paired nuclei, 15 donors, 36601 RNA genes, "
          f"150614 ATAC peaks; {len(out)} cross-assay donor tests; disease comparison excluded")


if __name__ == "__main__":
    run()
