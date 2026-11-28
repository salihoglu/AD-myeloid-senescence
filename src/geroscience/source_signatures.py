"""Public GENCODE GRCh38 genome-wide identifiers and fixed gene programs.

GSE264648 supplement S3 is partial and is audit-only. Mapping of all original
ENSG features uses pinned public GENCODE v46 rather than a publication's
differential-expression tables. Missing identifiers are counted, not imputed.
"""
from __future__ import annotations

from collections import defaultdict
import gzip
import re
import zipfile
import numpy as np
import pandas as pd
from openpyxl import load_workbook

from geroscience.analysis import ROOT, signature_score
from geroscience.geo_validation import source_derived_m3_markers
from geroscience.microglia_state import DAM_PROXY


SUPPLEMENT = ROOT / "data/external/GSE264648_Fancy_2024_supplementary_data.xlsx"
GENCODE = ROOT / "data/external/gencode.v46.annotation.gtf.gz"


def gencode_gene_map(path=GENCODE) -> tuple[dict[str, str], dict]:
    """Read only true `gene` GTF entries, refusing ambiguous symbols/IDs.

    GENCODE v46 is the *whole-reference* GRCh38 annotation. Version suffixes
    are removed from Ensembl stable IDs; gene names are not inferred from data.
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"GENCODE v46 absent: {path}. Run 'make download-extended-fast' first; "
            "do not substitute an incomplete published DE-table mapping.")
    pairs: dict[str, set[str]] = defaultdict(set)
    with gzip.open(path, "rt") as stream:
        for line in stream:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9 or fields[2] != "gene":
                continue
            attributes = dict(re.findall(r'(\w+) "([^"]+)";', fields[8]))
            gene = attributes.get("gene_id", "").split(".")[0]
            symbol = attributes.get("gene_name", "").strip().upper()
            if gene.startswith("ENSG") and symbol:
                pairs[gene].add(symbol)
    unique = {id_: next(iter(names)) for id_, names in pairs.items()
              if len(names) == 1}
    if len(unique) < 40_000:
        raise ValueError("GENCODE gene annotation incomplete or unexpected release")
    return unique, {"source": path.name, "genome": "GRCh38.p14",
                    "gene_ids": len(unique),
                    "ambiguous_ids_excluded": sum(len(x) > 1 for x in pairs.values())}


def source_gene_map(path=SUPPLEMENT) -> tuple[dict[str, str], dict]:
    """Legacy source-only mapping retained for annotation concordance audit."""
    book = load_workbook(path, read_only=True, data_only=True)
    assert "S3" in book.sheetnames
    pairs: dict[str, set[str]] = defaultdict(set)
    try:
        sheet = book["S3"]
        for row in sheet.iter_rows(min_row=4, values_only=True):
            for column in (0, 10, 20, 30, 40, 50, 60):
                if column + 1 >= len(row):
                    continue
                gene, symbol = row[column:column + 2]
                if (isinstance(gene, str) and gene.startswith("ENSG") and
                    isinstance(symbol, str) and symbol.strip()):
                    pairs[gene.split(".")[0]].add(symbol.strip().upper())
    finally:
        book.close()
    unique = {gene: next(iter(symbols)) for gene, symbols in pairs.items() if len(symbols) == 1}
    return unique, {"original_supplement": str(path.name),
                    "unique_ensembl_symbols": len(unique),
                    "ambiguous_ids_excluded": sum(len(v) > 1 for v in pairs.values()),
                    "annotation_coverage": "partial source DE-table annotations; no reference-wide guarantee"}


def gene_symbol_counts(raw: pd.DataFrame, mapping: dict[str, str],
                       require_integer: bool = True, already_symbols: bool = False,
                       min_mapping_fraction: float = 0.0) -> tuple[pd.DataFrame, dict]:
    """Sum true deposited quantifications; reject fractional when integer required."""
    if not raw.columns.is_unique or (not raw.index.is_unique and not already_symbols):
        raise ValueError("Duplicate original gene or library identifiers")
    values = raw.apply(pd.to_numeric, errors="raise")
    if values.isna().any().any() or (values.to_numpy() < 0).any():
        raise ValueError("Missing or negative original expression counts")
    fractional = float(np.mean(np.abs(values.to_numpy() - np.rint(values.to_numpy())) > 1e-7))
    if require_integer and fractional > 0:
        raise ValueError("Only original integer UMI/read counts allowed in that assay")
    symbols = pd.Index([(str(g).upper() if already_symbols else
                         mapping.get(str(g).split(".")[0])) for g in raw.index])
    use = symbols.notna()
    if float(use.mean()) < min_mapping_fraction:
        raise ValueError(f"Insufficient original gene annotation: {use.mean():.1%} "
                         f"< required {min_mapping_fraction:.1%}; refuse partial mapping")
    subset = values.loc[use].copy()
    subset.index = symbols[use]
    merged = subset.groupby(level=0, sort=True).sum()
    audit = {"original_features": len(values), "mapped_features": int(use.sum()),
             "unique_symbols": len(merged),
             "duplicate_original_gene_symbol_rows_collapsed": int(use.sum() - len(merged)),
             "fraction_original_features_mapped": float(use.mean()),
             "fraction_input_quantifications_noninteger": fractional,
             "counts_note": ("Original real-valued estimated counts; exploratory normalized signatures only, not edgeR integer-UMI inference"
                             if fractional else "Original nonnegative integer count assay")}
    return merged, audit


def programs() -> dict[str, set[str]]:
    book = pd.read_excel(ROOT / "data/external/Saul2022_MOESM4.xlsx", sheet_name="human")
    sen = set(book["Gene(human)"].dropna().astype(str))
    if len(sen) != 125:
        raise ValueError("Source SenMayo sheet changed; require 125 original genes")
    reference = {"SenMayo": sen}
    lookup = {"R-HSA-2559583": "Reactome_Cellular_Senescence",
              "R-HSA-2559586": "Reactome_DNA_Damage_Senescence",
              "R-HSA-2559582": "Reactome_SASP",
              "R-HSA-168249": "Reactome_Innate_Immune"}
    with zipfile.ZipFile(ROOT / "data/external/ReactomePathways.gmt.zip") as archive:
        for row in archive.read("ReactomePathways.gmt").decode().splitlines():
            _, ident, *genes = row.split("\t")
            if ident in lookup:
                reference[lookup[ident]] = set(genes)
    markers, _ = source_derived_m3_markers()
    signature = {
        "DAM19": set(DAM_PROXY),
        "SenMayo": reference["SenMayo"],
        "M3_up": markers.get("SEAAD_M3_up_transferred", set()),
        "M3_down": markers.get("SEAAD_M3_down_transferred", set()),
    }
    for name in ("Reactome_Cellular_Senescence", "Reactome_DNA_Damage_Senescence", "Reactome_SASP"):
        if name in reference:
            signature[name] = reference[name]
    if len(signature["M3_up"]) < 10 or len(signature["M3_down"]) < 10:
        raise ValueError("M3 markers must come from frozen original SEA-AD source-discovery analysis discovery")
    return signature


def scores(counts: pd.DataFrame, signatures: dict[str, set[str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Within-dataset log2CPM, z-score genes across independent libraries."""
    if counts.empty or counts.shape[1] < 3:
        raise ValueError("Insufficient source RNA counts for signature scoring")
    depth = counts.sum(axis=0)
    if (depth <= 0).any():
        raise ValueError("Zero-depth RNA library")
    cpm = np.log2(counts.divide(depth, axis=1) * 1e6 + 1)
    out, audits = [], []
    for name, genes in signatures.items():
        measured = set(cpm.index) & genes
        audits.append({"signature": name, "source_genes": len(genes),
                       "matched_genes": len(measured),
                       "fraction_covered": len(measured) / max(len(genes), 1)})
        try:
            values, detected = signature_score(cpm, genes)
        except ValueError:
            continue
        out.extend({"library": str(s), "signature": name, "score": float(v),
                    "n_matched": detected} for s, v in values.items())
    return pd.DataFrame(out), pd.DataFrame(audits)
