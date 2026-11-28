"""Original GSE254205 human-brain snRNA: 26 donors, explicit lineage gating.

Not the 9+8 isogenic iPSC samples in the same GEO series. We stream the real
121,165-nucleus sparse h5ad; NEVER treat individual nuclei as replicates.
Only sample (donor) + disease/APOE strata are supplied, NOT original cell
subtype annotations, Braak, sex, age or region.
"""
from __future__ import annotations

from collections import Counter
import gzip
import json
import shutil

import h5py
import numpy as np
import pandas as pd
from scipy import sparse, stats

from geroscience.analysis import ROOT, bh_adjust
from geroscience.geo39_validation import gate_cells, MICRO, OTHER
from geroscience.source_signatures import programs, scores

EXT, RES, REP = ROOT / "data/external", ROOT / "results", ROOT / "reports"
ARCHIVE = EXT / "GSE254205_ad_raw.h5ad.gz"
EXTRACTED = EXT / "GSE254205_ad_raw.h5ad"


def ensure_uncompressed() -> None:
    if EXTRACTED.is_file():
        try:
            with h5py.File(EXTRACTED, "r") as f:
                if "X" in f and f["X"].attrs.get("encoding-type") == "csr_matrix":
                    return
        except (OSError, KeyError):
            pass
    if not ARCHIVE.is_file():
        raise FileNotFoundError("Run 'make download-extended' for original human brain source")
    temporary = EXTRACTED.with_suffix(".h5ad.partial")
    with gzip.open(ARCHIVE, "rb") as inp, temporary.open("wb") as out:
        shutil.copyfileobj(inp, out, 8 * 1024 * 1024)
    with h5py.File(temporary, "r") as f:
        if "X" not in f:
            raise ValueError("Original human GEO source is not AnnData H5AD")
    temporary.replace(EXTRACTED)


def decode(series) -> tuple[np.ndarray, np.ndarray]:
    categories = np.asarray([x.decode() if isinstance(x, bytes) else str(x)
                             for x in series["categories"][:]], dtype=str)
    codes = series["codes"][:].astype(int)
    if (codes < 0).any() or (codes >= len(categories)).any():
        raise ValueError("Original human brain clinical category codes missing")
    return categories, codes


def astro_gate(matrix: sparse.csc_matrix, genes: list[str]) -> np.ndarray:
    index = {gene: i for i, gene in enumerate(genes)}
    def score(markers):
        found = [index[x] for x in markers if x in index]
        if len(found) < 2:
            raise ValueError("Source human brain missing astrocyte/microglial marker genes")
        values = matrix[found].toarray()
        return np.log1p(values).mean(axis=0), (values > 0).sum(axis=0)
    astro, detected = score(OTHER["astrocytes"])
    micro, _ = score(MICRO)
    competitors = [score(OTHER[name])[0] for name in ("oligodendrocytes", "neurons", "vascular")]
    depth = np.asarray(matrix.sum(axis=0)).ravel()
    ngenes = np.diff(matrix.indptr)
    mt_indices = [i for i,g in enumerate(genes) if g.startswith("MT-")]
    mt = np.asarray(matrix[mt_indices, :].sum(axis=0)).ravel() / np.maximum(depth, 1)
    return ((astro > np.maximum.reduce([micro, *competitors]) + 0.1)
            & (detected >= 2) & (depth >= 500) & (ngenes >= 200) & (mt <= .10))


def original_donor_pseudobulk(chunk: int = 512) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ensure_uncompressed()
    with h5py.File(EXTRACTED, "r") as f:
        group = f["X"]
        shape = tuple(map(int, group.attrs["shape"]))
        if shape != (121165, 33538):
            raise ValueError("Authentic GSE254205 human brain nuclei/gene matrix changed")
        genes = [x.decode() if isinstance(x, bytes) else str(x) for x in f["var/_index"][:]]
        samples, sample_codes = decode(f["obs/sample"])
        diagnosis, status_codes = decode(f["obs/type"])
        if len(samples) != 26 or set(diagnosis) != {"ad apoe 33", "ad apoe 44", "nd apoe 33"}:
            raise ValueError("Original human-brain 26-donor diagnostic source labels changed")
        if len(set(genes)) != len(genes):
            raise ValueError("Original feature names are not unique")
        clinical = []
        for code, patient in enumerate(samples):
            classes = set(status_codes[sample_codes == code])
            if len(classes) != 1:
                raise ValueError("Original donor contains contradictory source patient groups")
            clinical.append({"donor": patient, "original_group": diagnosis[next(iter(classes))],
                             "n_original_nuclei": int((sample_codes == code).sum())})
        patient_meta = pd.DataFrame(clinical)
        counts = {"putative_microglia": np.zeros((len(samples), shape[1]), dtype=np.int64),
                  "putative_astrocytes": np.zeros((len(samples), shape[1]), dtype=np.int64)}
        selected = {key: Counter() for key in counts}
        indptr = group["indptr"][:]
        for start in range(0, shape[0], chunk):
            end = min(start + chunk, shape[0])
            index_start, index_end = int(indptr[start]), int(indptr[end])
            data = group["data"][index_start:index_end]
            if (data < 0).any() or not np.allclose(data, np.rint(data)):
                raise ValueError("Human h5ad source is not unmodified integer UMIs")
            indices = group["indices"][index_start:index_end]
            csr = sparse.csr_matrix((data, indices,
                                     indptr[start:end + 1] - index_start),
                                    shape=(end - start, shape[1]))
            t = csr.T.tocsc()
            is_micro = gate_cells(t, genes, margin=0.0)
            is_astro = astro_gate(t, genes) & ~is_micro
            for name, include in (("putative_microglia", is_micro),
                                  ("putative_astrocytes", is_astro)):
                candidate = sample_codes[start:end]
                for code in np.unique(candidate[include]):
                    choose = include & (candidate == code)
                    if choose.any():
                        counts[name][int(code)] += np.asarray(csr[choose].sum(axis=0)).ravel().astype(np.int64)
                        selected[name][str(samples[int(code)])] += int(choose.sum())
            if start % (chunk * 30) == 0:
                print(f"GSE254205 authentic human brain nuclei processed {end}/{shape[0]}", flush=True)
        patient_meta["n_putative_microglia"] = patient_meta.donor.map(selected["putative_microglia"]).fillna(0).astype(int)
        patient_meta["n_putative_astrocytes"] = patient_meta.donor.map(selected["putative_astrocytes"]).fillna(0).astype(int)
        report = {}
        for name, array in counts.items():
            keep = (patient_meta["n_" + name] >= 10).to_numpy()
            if keep.sum() < 12:
                raise ValueError(f"Too few original GEO donor-level {name} libraries")
            donor_names = patient_meta.donor.to_numpy()[keep]
            report[name] = pd.DataFrame(array[keep].T, index=genes, columns=donor_names)
    return report["putative_microglia"], report["putative_astrocytes"], patient_meta


def source_patient_contrasts(pts: pd.DataFrame, clinical: pd.DataFrame, lineage: str) -> pd.DataFrame:
    combined = pts.merge(clinical, left_on="library", right_on="donor", validate="many_to_one")
    rows = []
    comparisons = [("ad apoe 33", "nd apoe 33", "AD_vs_control_APOE3"),
                   ("ad apoe 44", "ad apoe 33", "APOE4_vs_3_within_AD")]
    for group_a, group_b, label in comparisons:
        for signature in sorted(combined.signature.unique()):
            a = combined.loc[(combined.original_group == group_a) &
                             (combined.signature == signature), "score"]
            b = combined.loc[(combined.original_group == group_b) &
                             (combined.signature == signature), "score"]
            if len(a) < 3 or len(b) < 3:
                continue
            # Note: for AD_vs_control_APOE3, positive AD effect = group_a - group_b.
            p = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
            rows.append({"lineage": lineage, "comparison": label, "signature": signature,
                         "n_source_group_a": len(a), "n_source_group_b": len(b),
                         "group_a_minus_b": float(a.mean() - b.mean()),
                         "p_mannwhitney": p, "unit": "original patient donor"})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["q_BH_assay_family"] = bh_adjust(out.p_mannwhitney.to_numpy())
    return out


def main():
    RES.mkdir(exist_ok=True)
    REP.mkdir(exist_ok=True)
    micro, astro, clinical = original_donor_pseudobulk()
    clinical.to_csv(RES / "GSE254205_human_26donor_original_QC.csv", index=False)
    comparisons = []
    for cell, counts in (("microglia", micro), ("astrocytes", astro)):
        pts, coverage = scores(counts, programs())
        pts.merge(clinical, left_on="library", right_on="donor",
                  validate="many_to_one").to_csv(
            RES / f"GSE254205_human_{cell}_patient_program_scores.csv", index=False)
        coverage.to_csv(RES / f"GSE254205_human_{cell}_coverage.csv", index=False)
        comparisons.append(source_patient_contrasts(pts, clinical, cell))
    all_tests = pd.concat(comparisons, ignore_index=True)
    all_tests["q_BH_both_lineages_all_tests"] = bh_adjust(all_tests.p_mannwhitney.to_numpy())
    all_tests.to_csv(RES / "GSE254205_human_original_patient_lineage_specificity.csv",
                     index=False)
    audit = {"GEO": "GSE254205", "source": "original genuine human brain raw h5ad sparse UMIs",
             "n_original_human_donors": len(clinical), "n_original_nuclei": int(clinical.n_original_nuclei.sum()),
             "original_strata": clinical.original_group.value_counts().to_dict(),
             "microglia_donor_pseudobulks": micro.shape[1], "astrocyte_donor_pseudobulks": astro.shape[1],
             "n_stratum_signature_tests": len(all_tests),
             "limitation": "putative lineage gates without source-author cell labels; age, Braak, region, sex absent; APOE4 controls absent; possible contamination and selection bias"}
    (RES / "GSE254205_human_provenance.json").write_text(json.dumps(audit, indent=2) + "\n")
    (REP / "GSE254205_human.md").write_text(
        "# GSE254205 authentic original human brain disease/APOE transcriptomic validation\n\n"
        f"**{audit['n_original_human_donors']} independent original human donors** in "
        f"three original diagnosis/APOE strata and **{audit['n_original_nuclei']:,} nuclei**. "
        "We streamed original sparse source UMIs, used canonical transparent marker gates, "
        "pseudobulked by donor, and scored source-frozen SEA-AD M3-up/down, DAM and senescence programs. "
        "The APOE3/3 AD versus APOE3/3 control test differs from the APOE4/4 AD versus "
        "APOE3/3 AD test, which does not have APOE4 controls. "
        "A putative astrocyte program comparison is included as lineage specificity control. "
        "No pseudoreplication by nucleus; no source-unavailable Braak/age/sex adjustment. "
        "These analyses transfer RNA programs, **not SEA-AD Micro-PVM_3 subtype labels**.\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
