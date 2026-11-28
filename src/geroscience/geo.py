"""Read GEO series matrices and official GPL570 probe annotations.

The parser fails on inconsistent identifiers, incomplete tables or missing
metadata; it never infers patient identifiers from between-study coincidences.
"""

from __future__ import annotations

import csv
import gzip
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


def parse_header(path: Path) -> tuple[dict[str, list[list[str]]], int]:
    fields: dict[str, list[list[str]]] = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as stream:
        for line_number, line in enumerate(stream):
            if line.startswith("!series_matrix_table_begin"):
                return dict(fields), line_number + 1
            if line.startswith("!Sample_"):
                row = next(csv.reader([line], delimiter="\t"))
                fields[row[0]].append(row[1:])
    raise ValueError(f"GEO expression matrix start not found: {path}")


def load_series(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    fields, table_start = parse_header(path)
    ids = fields["!Sample_geo_accession"][0]
    titles = fields["!Sample_title"][0]
    if not ids or len(ids) != len(set(ids)) or len(titles) != len(ids):
        raise ValueError("Duplicated or mismatched sample IDs")
    data = {"gsm": ids, "title": titles}
    for key, rows in fields.items():
        if key.startswith("!Sample_characteristics_ch1"):
            for row in rows:
                if len(row) != len(ids):
                    raise ValueError("GEO clinical metadata does not align with samples")
                for j, entry in enumerate(row):
                    match = re.match(r"^\s*([^:]+):\s*(.*)$", entry)
                    if match:
                        column = re.sub(r"[^a-z0-9]+", "_", match[1].lower()).strip("_")
                        data.setdefault(column, [None] * len(ids))[j] = match[2].strip()
    meta = pd.DataFrame(data).set_index("gsm", drop=False)
    # GEO uses a sentinel after precisely 54,675 GPL570 probes.
    matrix = pd.read_csv(path, compression="gzip", sep="\t", skiprows=table_start,
                         nrows=54675, index_col=0,
                         dtype={sample_id: np.float32 for sample_id in ids})
    if matrix.shape[0] != 54675 or list(matrix.columns) != ids:
        raise ValueError(f"Expression matrix dimensions/IDs inconsistent: {path}")
    if matrix.index.has_duplicates:
        raise ValueError("Duplicated probe identifiers")
    if not np.isfinite(matrix.to_numpy()).all():
        raise ValueError("Missing/nonfinite GEO intensities")
    return meta, matrix


def parse_platform(path: Path) -> pd.DataFrame:
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as stream:
        for number, line in enumerate(stream):
            if line.strip() == "!platform_table_begin":
                break
        else:
            raise ValueError("No annotation table")
    ann = pd.read_csv(path, compression="gzip", sep="\t", skiprows=number + 1,
                      usecols=["ID", "Gene symbol"], dtype=str)
    ann = ann.rename(columns={"ID": "probe", "Gene symbol": "gene"})
    ann = ann.dropna().loc[lambda frame: ~frame.gene.str.contains("///| // | --- |^---$", regex=True)]
    ann["gene"] = ann.gene.str.strip()
    ann = ann.loc[ann.gene.str.fullmatch(r"[A-Za-z0-9._-]+")]
    ann = ann.drop_duplicates(subset="probe", keep="first")
    if ann.empty or ann.probe.duplicated().any():
        raise ValueError("Unusable probe annotation")
    return ann


def gene_expression(matrix: pd.DataFrame, platform: pd.DataFrame, accession: str) -> pd.DataFrame:
    """Collapse only unambiguously annotated probes using per-sample median."""
    keep = platform.set_index("probe").reindex(matrix.index).gene
    ok = keep.notna()
    if ok.sum() < 10000:
        raise ValueError("Unexpectedly few gene-annotated probes")
    expression = matrix.loc[ok].copy()
    expression.index = keep[ok].to_numpy()
    expression = expression.groupby(level=0, sort=True).median()
    # GSE48350's own processing normalized intensities to chip and gene medians.
    # GSE5281 retains much larger positive probe intensities.
    if (expression <= 0).any().any():
        raise ValueError("Unexpected non-positive intensity")
    if accession == "GSE48350":
        return np.log2(expression.clip(lower=0.01))
    return np.log2(expression + 1.0)


def clinical_gse48350(meta: pd.DataFrame) -> pd.DataFrame:
    m = meta.copy()
    m["group"] = np.where(m.title.str.contains(r"_AD_\d+$", case=False), "AD",
                          np.where(m.title.str.contains(r"indiv\S*$", case=False), "Control", "Unknown"))
    if (m.group == "Unknown").any():
        raise ValueError("Unrecognized GSE48350 clinical title: refusing label inference")
    m["donor"] = [f"GSE48350_{x.group}_{re.search(r'(?:_AD_|indiv)([A-Za-z0-9-]+)$', x.title, re.I).group(1)}"
                  for x in m.itertuples()]
    m["region"] = m.get("brain_region", pd.Series(index=m.index)).str.lower().str.replace("post-central", "postcentral")
    m["age"] = pd.to_numeric(m.get("age_yrs"), errors="coerce")
    m["sex"] = m.get("gender", pd.Series(index=m.index)).str.lower()
    m["braak"] = m.get("braak_stage", pd.Series(index=m.index)).replace({"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6}).pipe(pd.to_numeric, errors="coerce")
    _validate_clinical(m)
    return m


def clinical_gse5281(meta: pd.DataFrame, sheet_path: Path) -> pd.DataFrame:
    x = pd.read_excel(sheet_path, sheet_name="characteristics")
    x.columns = [str(c).strip().lower() for c in x.columns]
    x["gsm"] = x["geo accession:"].astype(str).str.strip()
    if x.gsm.duplicated().any() or set(x.gsm) != set(meta.gsm):
        raise ValueError("Supplemental clinical sheet does not match GEO GSM accessions")
    x = x.set_index("gsm").loc[meta.index]
    m = meta.copy()
    disease = x["disease state:"].astype(str).str.strip().str.lower()
    m["group"] = disease.map(lambda v: "Control" if v == "normal" else "AD" if "alzheimer" in v else "Unknown")
    if (m.group == "Unknown").any():
        raise ValueError("Unsupported GSE5281 disease label")
    m["region"] = (x["organ region:"].astype(str).str.strip().str.lower()
                   .str.replace("posterior singulate", "posterior cingulate", regex=False))
    m["age"] = pd.to_numeric(x["age:"].astype(str).str.extract(r"(\d+(?:\.\d+)?)", expand=False), errors="coerce")
    m["sex"] = x["sex:"].astype(str).str.strip().str.lower().replace({"na": np.nan, "nan": np.nan, "unknown": np.nan})
    m["cell_type"] = x["cell type:"].astype(str).str.strip().str.lower()
    # The GEO supplement does not authenticate a shared patient link across regions.
    # Analyses therefore operate within a single region, one GSM per observation.
    # The supplied sheet has sample identifiers, not trustworthy links to a
    # shared original individual across distinct brain regions.
    m["donor"] = "GSE5281_sample_" + m.gsm
    m["braak"] = np.nan
    _validate_clinical(m)
    return m


def _validate_clinical(meta: pd.DataFrame) -> None:
    if not meta.index.is_unique or meta.age.isna().any() or meta.region.isna().any():
        raise ValueError("Incomplete verified clinical metadata")
    if not meta.sex.dropna().isin(["male", "female"]).all():
        raise ValueError("Invalid sex categories")
    if not meta.group.isin(["AD", "Control"]).all():
        raise ValueError("Invalid diagnosis labels")
    if meta.duplicated(subset=["donor", "region"]).any():
        raise ValueError("Repeated biological donor within a brain region")
