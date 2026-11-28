"""True GSE160936 paired brain-region GEO atlas: 12 donors / 24 GSM libraries.

GEO filtered 10x matrices do not contain source-author per-nucleus labels:
marker-gated *putative microglia* cannot prove SEA-AD Micro-PVM_3 identity.
We only transport frozen RNA gene programs. Local tau and amyloid derive from
the SAME original GSM metadata; no cross-study patient identifier joins.
"""
from __future__ import annotations

import gzip
import io
import json
import re
import tarfile

import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.io import mmread

from geroscience.analysis import ROOT, bh_adjust
from geroscience.geo39_validation import gate_cells
from geroscience.source_signatures import programs, scores

EXT = ROOT / "data/external"
RES = ROOT / "results"
REP = ROOT / "reports"


def soft_metadata() -> pd.DataFrame:
    path = EXT / "GSE160936_family.soft.gz"
    with gzip.open(path, "rt") as stream:
        text = stream.read()
    rows = []
    for block in text.split("^SAMPLE = ")[1:]:
        accession = block.splitlines()[0].strip()
        values = {}
        for line in block.splitlines():
            if line.startswith("!Sample_title = "):
                values["title"] = line.split(" = ", 1)[1]
            if line.startswith("!Sample_characteristics_ch1 = "):
                field = line.split(" = ", 1)[1]
                if ": " in field:
                    k, v = field.split(": ", 1)
                    values[k.lower()] = v
        required = ["title", "disease state", "braak tangle stage",
                    "brain region (somatosensory or entorhinal cortex)",
                    "age", "sex", "ptau immunostaining (%ptau positive cells)",
                    "amyloid immunostaining (%area stained)"]
        if not all(key in values for key in required):
            raise ValueError(f"Original GSE160936 clinical fields missing {accession}")
        title_parts = values["title"].rsplit(" ", 1)
        if len(title_parts) != 2:
            raise ValueError(f"Cannot parse original donor and region {values['title']}")
        donor, region = title_parts
        if region != values["brain region (somatosensory or entorhinal cortex)"]:
            raise ValueError("GSM region disagrees with title")
        rows.append({"gsm": accession, "donor": donor, "region": region,
                     "diagnosis": values["disease state"], "braak": values["braak tangle stage"],
                     "age": float(values["age"]), "sex": values["sex"],
                     "ptau": float(values["ptau immunostaining (%ptau positive cells)"]),
                     "amyloid": float(values["amyloid immunostaining (%area stained)"])})
    meta = pd.DataFrame(rows).sort_values("gsm").reset_index(drop=True)
    if (len(meta) != 24 or meta.gsm.nunique() != 24 or
        meta.donor.nunique() != 12 or
        meta.groupby("donor").region.nunique().ne(2).any() or
        meta.duplicated(["donor", "region"]).any() or
        (meta.ptau < 0).any() or (meta.amyloid < 0).any()):
        raise ValueError("GSE160936 original donor-region or pathology structure changed")
    return meta


def nested_matrix(outer: tarfile.TarFile, member: tarfile.TarInfo):
    with tarfile.open(fileobj=outer.extractfile(member), mode="r:gz") as inner:
        files = {item.name.split("/")[-1]: item for item in inner.getmembers() if item.isfile()}
        if set(files) != {"features.tsv.gz", "matrix.mtx.gz", "barcodes.tsv.gz"}:
            raise ValueError("Original GEO inner 10X matrix members changed")
        with gzip.GzipFile(fileobj=inner.extractfile(files["features.tsv.gz"])) as f:
            genes = [line.decode().strip().split("\t")[1] for line in f]
        with gzip.GzipFile(fileobj=inner.extractfile(files["barcodes.tsv.gz"])) as f:
            n_cells = sum(1 for _ in f)
        with gzip.GzipFile(fileobj=inner.extractfile(files["matrix.mtx.gz"])) as f:
            matrix = mmread(f).tocsc()
    if matrix.shape != (len(genes), n_cells):
        raise ValueError("Genuine GSE160936 feature/cell matrix dimensions mismatch")
    if (matrix.data < 0).any() or not np.allclose(matrix.data, np.rint(matrix.data)):
        raise ValueError("GSE160936 source counts must be original integer UMIs")
    return matrix, genes


def original_gsm_pseudobulk(meta: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    samples, qc = {}, []
    with tarfile.open(EXT / "GSE160936_RAW.tar", "r:") as outer:
        members = {item.name.split("_")[0]: item for item in outer.getmembers()
                   if item.isfile() and item.name.endswith(".tar.gz")}
        if set(members) != set(meta.gsm):
            raise ValueError("Original GEO archive does not contain exactly 24 matching GSMs")
        for row in meta.itertuples(index=False):
            matrix, genes = nested_matrix(outer, members[row.gsm])
            mask = gate_cells(matrix, genes, margin=0.0)
            n_selected = int(mask.sum())
            if n_selected < 10:
                # Missing sample is reported and never silently represented as n=0.
                qc.append({"gsm": row.gsm, "donor": row.donor, "region": row.region,
                           "n_cells": matrix.shape[1], "n_putative_micro": n_selected,
                           "pass_micro_min10": False})
                continue
            totals = np.asarray(matrix[:, mask].sum(axis=1)).ravel().astype(np.int64)
            # Collapse identical source gene SYMBOLS within a library; never
            # aggregate original cells as independent disease replicates.
            aggregated = pd.Series(totals, index=genes).groupby(level=0).sum()
            samples[row.gsm] = aggregated
            qc.append({"gsm": row.gsm, "donor": row.donor, "region": row.region,
                       "n_cells": matrix.shape[1], "n_putative_micro": n_selected,
                       "pass_micro_min10": True})
            print(f"GSE160936 {row.gsm} {row.donor} {row.region}: {n_selected} putative microglia", flush=True)
    if len(samples) < 8:
        raise ValueError("Too few original GEO samples with an interpretable putative microglial gate")
    return pd.DataFrame(samples).fillna(0).astype(np.int64), pd.DataFrame(qc)


def donor_region_tests(score_table: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    study = score_table.merge(meta, left_on="library", right_on="gsm",
                              validate="many_to_one")
    out = []
    for signature, values in study.groupby("signature"):
        # Between-donor: mean across observed regions, not 24 independent people.
        averaged = values.groupby("donor", as_index=False).agg(
            score=("score", "mean"), ptau=("ptau", "mean"), amyloid=("amyloid", "mean"))
        # Within-donor: paired EC - SSC changes only when both regions were captured.
        paired = values.pivot(index="donor", columns="region", values=["score", "ptau", "amyloid"])
        for pathology in ("ptau", "amyloid"):
            if len(averaged) >= 7:
                rho, p = stats.spearmanr(averaged.score, averaged[pathology])
                out.append({"signature": signature, "predictor": pathology,
                            "level": "between_donors", "n_independent_donors": len(averaged),
                            "spearman_rho": rho, "p_spearman": p})
            if all((name, reg) in paired.columns for name in ("score", pathology)
                   for reg in ("EC", "SSC")):
                delta = (pd.DataFrame({"score": paired[("score", "EC")] -
                                       paired[("score", "SSC")],
                                       "pathology": paired[(pathology, "EC")] -
                                                    paired[(pathology, "SSC")]}).dropna())
                if len(delta) >= 7:
                    rho, p = stats.spearmanr(delta.score, delta.pathology)
                    out.append({"signature": signature, "predictor": pathology,
                                "level": "within_donor_EC_minus_SSC",
                                "n_independent_donors": len(delta),
                                "spearman_rho": rho, "p_spearman": p})
    result = pd.DataFrame(out)
    if not result.empty:
        result["q_BH_across_prespecified_tests"] = bh_adjust(result.p_spearman.to_numpy())
    return result


def main():
    RES.mkdir(exist_ok=True)
    REP.mkdir(exist_ok=True)
    metadata = soft_metadata()
    counts, qc = original_gsm_pseudobulk(metadata)
    pts, coverage = scores(counts, programs())
    tests = donor_region_tests(pts, metadata)
    metadata.to_csv(RES / "GSE160936_original_GEO_12donor_24region_metadata.csv", index=False)
    qc.to_csv(RES / "GSE160936_marker_gate_QC.csv", index=False)
    coverage.to_csv(RES / "GSE160936_signature_coverage.csv", index=False)
    pts.to_csv(RES / "GSE160936_putative_microglia_signature_scores.csv", index=False)
    tests.to_csv(RES / "GSE160936_paired_regional_pathology.csv", index=False)
    audit = {"GEO": "GSE160936", "n_original_donors": metadata.donor.nunique(),
             "n_source_GSM_donor_regions": len(metadata), "n_gated_regions": len(counts.columns),
             "n_donors_with_gated_samples": int(metadata.loc[metadata.gsm.isin(counts.columns), "donor"].nunique()),
             "n_exploratory_tests": len(tests),
             "cell_label": "marker-gated putative microglia; no source-author confirmed labels",
             "independence": "external donor atlas relative to SEA-AD, but unknown overlap with GSE264648 institutional brain banks",
             "within_donor_method": "paired EC minus SSC for local tau and Aβ; each donor used once",
             "limitation": "Only 12 original donors; transferred gene program cannot validate SEA-AD Micro-PVM_3 cell subtype"}
    (RES / "GSE160936_provenance.json").write_text(json.dumps(audit, indent=2) + "\n")
    (REP / "GSE160936_external.md").write_text(
        "# External original GSE160936 donor-region pathology validation\n\n"
        f"Original **{audit['n_original_donors']} individuals**, "
        f"**{audit['n_source_GSM_donor_regions']} GSM donor–regions**. "
        f"Putative microglial source capture retained {audit['n_gated_regions']} libraries; "
        f"**{audit['n_exploratory_tests']}** gene-program pathology associations. "
        "Between-person signals and within-person EC–SSC regional changes "
        "are reported in separate families, with BH FDR; no claims of one-to-one "
        "M3 cell-type replication or independent imaging patient recruitment.\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
