"""GSE260461: 39 genuine GEO donor samples, original 10x integer UMIs.

Nuclei were FANS-enriched for microglia AND astrocytes, but GEO provides no
per-cell class annotations in its 10X matrices. We therefore use a strict,
predefined RNA marker gate to designate *putative microglia* and expose
gate-margin sensitivity. This is NOT author-verified cell label transfer.
"""
from __future__ import annotations

import gzip
import io
import json
import re
import tarfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import sparse, stats
from scipy.io import mmread

from geroscience.analysis import ROOT, bh_adjust, signature_score
from geroscience.donor_pseudobulk import get_gene_sets
from geroscience.sparse_h5ad import log_cpm
from geroscience.geo_validation import source_derived_m3_markers
from geroscience.microglia_state import DAM_PROXY

TAR = ROOT / "data/external/GSE260461_RAW.tar"
SOFT = ROOT / "data/external/GSE260461_family.soft.gz"
MICRO = ("P2RY12", "TMEM119", "CSF1R", "CX3CR1", "AIF1", "C1QA", "C1QC", "TYROBP", "FCER1G")
OTHER = {
    "astrocytes": ("AQP4", "SLC1A2", "SLC1A3", "GFAP", "ALDH1L1"),
    "oligodendrocytes": ("PLP1", "MBP", "MOG", "MOBP"),
    "neurons": ("SNAP25", "SYT1", "RBFOX3", "SLC17A7"),
    "vascular": ("CLDN5", "VWF", "PECAM1"),
}
MARGINS = (-0.25, 0.0, 0.1)


def original_gsm_metadata() -> pd.DataFrame:
    if not SOFT.is_file():
        raise FileNotFoundError("Download original GSE260461 family.soft.gz")
    text = gzip.open(SOFT, "rt").read()
    samples = []
    for block in text.split("^SAMPLE = ")[1:]:
        accession = block.splitlines()[0].strip()
        fields = {}
        for line in block.splitlines():
            if line.startswith("!Sample_characteristics_ch1 = "):
                original = line.split(" = ", 1)[1]
                if ": " in original:
                    k, v = original.split(": ", 1)
                    fields[k.lower()] = v.strip()
        required = ("sample", "disease state", "sex", "age", "apoe genotype",
                    "braak", "tau_score", "ab_score")
        if not all(key in fields for key in required):
            raise ValueError(f"Source {accession} clinical metadata incomplete")
        if fields["disease state"] not in {"AD", "CTRL"} or fields["sex"] not in {"male", "female"}:
            raise ValueError(f"Unknown original GEO categorical diagnosis for {accession}")
        genotype = fields["apoe genotype"]
        if genotype not in {"33", "34", "43", "44"}:
            raise ValueError(f"Unexpected APOE genotype {genotype}: {accession}")
        samples.append({"gsm": accession, "sample": fields["sample"],
                        "diagnosis": fields["disease state"], "sex": fields["sex"],
                        "age": float(fields["age"]), "apoe": genotype,
                        "apoe_e4": genotype.count("4"),
                        "braak": pd.to_numeric(fields["braak"], errors="coerce"),
                        "tau_score": pd.to_numeric(fields["tau_score"], errors="coerce"),
                        "ab_score": pd.to_numeric(fields["ab_score"], errors="coerce")})
    meta = pd.DataFrame(samples)
    if (len(meta) != 39 or meta.gsm.nunique() != 39 or meta["sample"].nunique() != 39 or
        (meta.diagnosis == "AD").sum() != 18 or (meta.diagnosis == "CTRL").sum() != 21):
        raise ValueError("Original GSE260461 18 AD / 21 CTRL donor metadata changed")
    return meta.sort_values("gsm").reset_index(drop=True)


def read_member(tar: tarfile.TarFile, name: str):
    member = tar.getmember(name)
    if not member.isfile() or member.size <= 0:
        raise ValueError("Original GEO tar member missing or empty: " + name)
    stream = tar.extractfile(member)
    if stream is None:
        raise ValueError("Cannot access genuine GEO archive member: " + name)
    return gzip.GzipFile(fileobj=stream, mode="rb")


def gate_cells(matrix: sparse.csc_matrix, genes: list[str], margin: float) -> np.ndarray:
    """Pre-specified, transparent expression gate; never claim author labels."""
    index = {name: i for i, name in enumerate(genes)}
    umi = np.asarray(matrix.sum(axis=0)).ravel()
    gene_detect = np.diff(matrix.indptr)
    mito_ix = [i for i, name in enumerate(genes) if name.startswith("MT-")]
    mito = np.asarray(matrix[mito_ix].sum(axis=0)).ravel() / np.maximum(umi, 1)

    def score(gene_set: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
        found = [index[name] for name in gene_set if name in index]
        if len(found) < max(2, len(gene_set) // 2):
            raise ValueError(f"Original 10x matrix is missing canonical marker genes: {gene_set}")
        values = matrix[found].toarray()
        return np.log1p(values).mean(axis=0), (values > 0).sum(axis=0)

    micro, detected = score(MICRO)
    competitors = [score(OTHER[group])[0] for group in OTHER]
    background = np.maximum.reduce(competitors)
    return ((micro > background + margin) & (detected >= 2) &
            (umi >= 500) & (gene_detect >= 200) & (mito <= .10))


def source_counts() -> tuple[pd.DataFrame, dict[float, np.ndarray], np.ndarray, pd.DataFrame]:
    """Iterate original tar; NEVER load all donors' nucleus matrices together."""
    metadata = original_gsm_metadata()
    if not TAR.is_file():
        raise FileNotFoundError(f"Missing original 2 GB source tar: {TAR}")
    aggregated = {m: [] for m in MARGINS}
    quality = []
    reference_union: set[str] = set()
    with tarfile.open(TAR, "r:") as tar:
        all_members = {m.name for m in tar.getmembers() if m.isfile()}
        for record in metadata.itertuples(index=False):
            prefix = f"{record.gsm}_{record.sample}"
            paths = {kind: prefix + "_" + kind + "." + ext + ".gz"
                     for kind, ext in [("features", "tsv"), ("barcodes", "tsv"),
                                       ("matrix", "mtx")]}
            if not set(paths.values()) <= all_members:
                raise ValueError(f"Missing genuine 10x files for original donor {record.gsm}")
            with read_member(tar, paths["features"]) as fd:
                features = [line.decode("utf8").rstrip("\n").split("\t") for line in fd]
            with read_member(tar, paths["barcodes"]) as bd:
                cell_count = sum(1 for _ in bd)
            genes = [r[1] for r in features]
            # The original GEO tar mixes CellRanger reference feature catalogs
            # (33,538 versus 36,601 features). This IS a potential batch effect.
            # Join by source gene SYMBOL, not column order, and keep the feature
            # catalog size for an explicit sensitivity adjustment.
            reference_union.update(genes)
            with read_member(tar, paths["matrix"]) as stream:
                matrix = mmread(stream)
            if not sparse.issparse(matrix):
                raise ValueError("Original 10x matrix was not sparse integer counts")
            mat = matrix.tocsc()
            if mat.shape != (len(genes), cell_count) or (mat.data < 0).any() or (
                abs(mat.data - np.rint(mat.data)) > 0).any():
                raise ValueError(f"Original source count dimensions/UMIs invalid: {record.gsm}")
            row = {"gsm": record.gsm, "sample": record.sample,
                   "source_total_nuclei": cell_count, "source_total_UMIs": int(mat.sum()),
                   "reference_feature_count": len(genes)}
            for margin in MARGINS:
                picked = gate_cells(mat, genes, margin)
                row[f"putative_microglia_nuclei_gate_{margin}"] = int(picked.sum())
                vector = np.asarray(mat[:, picked].sum(axis=1)).ravel()
                symbols, inv = np.unique(genes, return_inverse=True)
                by_symbol = np.bincount(inv, weights=vector, minlength=len(symbols))
                aggregated[margin].append(dict(zip(symbols.tolist(), by_symbol.tolist())))
            quality.append(row)
            print(f"GSE260461 {record.gsm}: {cell_count:,} nuclei, "
                  f"{row['putative_microglia_nuclei_gate_0.0']:,} putative microglia", flush=True)
            del matrix, mat
    if not reference_union:
        raise ValueError("Original GEO tar was empty")
    shared = sorted(reference_union)
    values = {gate: pd.DataFrame(rows, index=metadata.gsm).reindex(
        columns=shared, fill_value=0).fillna(0).to_numpy(dtype=np.int64)
              for gate, rows in aggregated.items()}
    return metadata, values, np.asarray(shared, dtype=str), pd.DataFrame(quality)


def run() -> None:
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    meta, counts_by_gate, genes, qc = source_counts()
    qc.merge(meta, on=["gsm", "sample"], validate="one_to_one").to_csv(
        out / "GSE260461_FANS_gate_donor_QC.csv", index=False)
    genesets = get_gene_sets()
    genesets["DAM_activation_candidate_19_genes"] = DAM_PROXY
    transferred, transfer_status = source_derived_m3_markers()
    genesets.update(transferred)
    result_rows = []
    for gate, raw in counts_by_gate.items():
        valid = qc[f"putative_microglia_nuclei_gate_{gate}"].ge(50).to_numpy()
        if valid.sum() < 30:
            result_rows.append({"gate": gate, "status": "too_few_donor_libraries",
                                "n_donors": int(valid.sum())})
            continue
        depths = raw[valid].sum(axis=1)
        if (depths <= 0).any():
            raise ValueError("Zero library size despite >=50 gated original nuclei")
        selected = ((raw[valid] >= 5).sum(axis=0) >= 10)
        expr = pd.DataFrame(log_cpm(raw[valid])[:, selected].T,
                            index=genes[selected], columns=meta.gsm[valid])
        clinical = meta.loc[valid].set_index("gsm")
        cov = pd.DataFrame({"age": clinical.age.to_numpy(),
                            "male": (clinical.sex == "male").astype(float).to_numpy(),
                            "apoe_e4": clinical.apoe_e4.to_numpy()}, index=clinical.index)
        for signature, markers in genesets.items():
            try:
                y, covered = signature_score(expr, markers)
            except ValueError:
                continue
            design = sm.add_constant(pd.DataFrame({
                "AD": clinical.diagnosis.eq("AD").astype(float).to_numpy(),
                "age": cov.age, "male": cov.male, "apoe_e4": cov.apoe_e4},
                index=clinical.index))
            fit = sm.OLS(y.loc[clinical.index], design).fit(cov_type="HC3")
            low, high = fit.conf_int().loc["AD"]
            result_rows.append({"gate": gate, "signature": signature,
                                "n_donors": len(clinical), "n_ad": int(clinical.diagnosis.eq("AD").sum()),
                                "n_control": int(clinical.diagnosis.eq("CTRL").sum()),
                                "n_genes_covered": covered,
                                "beta_AD_age_sex_APOE_adjusted": fit.params["AD"],
                                "ci_low": low, "ci_high": high, "p_hc3": fit.pvalues["AD"],
                                "gate_status": "exploratory_putative_microglia_no_original_celltype_labels"})
        if gate == 0.0:
            pd.DataFrame(raw.T.astype(np.int64), index=genes, columns=meta.gsm).rename_axis(
                "gene").to_csv(ROOT / "data/processed/GSE260461_microglia_gate_0p0_raw_UMIs.tsv.gz",
                                   sep="\t", compression="gzip")
    table = pd.DataFrame(result_rows)
    if "p_hc3" in table.columns:
        for gate, group in table.groupby("gate"):
            valid = group.p_hc3.notna()
            table.loc[group.index[valid], "q_within_gate_signature_family"] = bh_adjust(
                group.loc[valid, "p_hc3"].to_numpy())
    table.to_csv(out / "GSE260461_39donor_external_validation.csv", index=False)
    state = table.loc[(table.gate == 0.0) & table.signature.isin(
        ["SEAAD_M3_up_transferred", "SEAAD_M3_down_transferred", "SenMayo"])]
    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    if not state.empty:
        idx = np.arange(len(state))
        ax.errorbar(state.beta_AD_age_sex_APOE_adjusted, idx,
                    xerr=[state.beta_AD_age_sex_APOE_adjusted - state.ci_low,
                          state.ci_high - state.beta_AD_age_sex_APOE_adjusted],
                    fmt="o", color="#257783", capsize=3)
        ax.axvline(0, color="#b85662", linestyle="--")
        ax.set(yticks=idx, yticklabels=state.signature.tolist(),
               xlabel="Donor-level AD association, HC3 95% CI",
               title="GSE260461: FANS glia, putative microglia marker-gated (n≤39)")
        fig.tight_layout()
        for extension in ("pdf", "png", "tiff"):
            fig.savefig(ROOT / "figures" / f"Fig18_GSE260461_39donor_external.{extension}",
                        dpi=250 if extension != "pdf" else None)
    plt.close(fig)
    audit = {"accession": "GSE260461", "source_original_donors": len(meta),
             "original_phenotypes": meta.diagnosis.value_counts().to_dict(),
             "source": "39 original sample-specific 10x sparse UMI matrices and original NCBI SOFT",
             "putative_microglia_gating": {"positive_markers": list(MICRO),
                                           "negative_marker_sets": OTHER,
                                           "minimum_UMI": 500, "minimum_genes": 200,
                                           "mitochondrial_fraction_max": 0.10,
                                           "minimum_positive_micro_markers": 2,
                                           "predeclared_gate_margins": MARGINS},
             "celltype_labels_own_gate_not_authors": True,
             "m3_program_transferred": transfer_status,
             "strong_limits": ["APOE genotype and sex interactions not separately powered",
                               "M3 state is not directly label-transferred into GEO",
                               "Nuclear FANS/marker gating may alter cell composition"]}
    (out / "GSE260461_provenance.json").write_text(json.dumps(audit, indent=2) + "\n")
    (ROOT / "reports/GSE260461.md").write_text(
        "# Second independent GEO: GSE260461 (39 authentic donor libraries)\n\n"
        "Original NCBI SOFT identifies 18 AD and 21 controls, with donor-level "
        "age, sex, APOE genotype and neuropathology. All 39 individual original "
        "10x count matrices were processed without making pseudo-replicate "
        "cell observations. Since source processed files lack reference per-cell "
        "annotations, a *putative microglia* FANS marker gate is documented and "
        "tested for −0.25/0.0/0.1 score margins; any result must disclose marker-gate "
        "uncertainty. The original SEA-AD Micro-PVM_3 markers are transported "
        "as gene program signatures, NOT equivalent cell-state labels. "
        "AD vs control donor contrasts adjust for age, sex and APOE4 dosage. "
        "All tested gene-programs are BH adjusted within each gate sensitivity family.\n")
    print(f"source-discovery analysis 39-donor GEO: {len(meta)} source libraries; {len(table)} tests; "
          f"original AD={meta.diagnosis.eq('AD').sum()}, CTRL={meta.diagnosis.eq('CTRL').sum()}")


if __name__ == "__main__":
    run()
