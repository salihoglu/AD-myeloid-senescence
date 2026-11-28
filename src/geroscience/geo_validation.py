"""Independent GEO GSE243292 donor-level microglial program validation.

This is an independent study from SEA-AD, NOT the controlled ROSMAP atlas.
Its 15 donors include only TWO A-T- normal controls. Source labels 'ARM' and
'Micro-PVM_3-SEAAD' are NOT equated by fiat. We transport a *transcriptional
program*, not a supervised one-to-one cell type assignment.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import warnings

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import sparse, stats

from geroscience.analysis import ROOT, bh_adjust, signature_score
from geroscience.donor_pseudobulk import get_gene_sets
from geroscience.sparse_h5ad import log_cpm

GZ = ROOT / "data/external/GSE243292_Microglia_GEO.h5ad.gz"
EXTRACTED = ROOT / "data/external/GSE243292_Microglia_GEO.h5ad"
STAGES = {"A-T-": 0, "A+T-": 1, "A+T+": 2}


def decode_old_category(obs: h5py.Group, name: str) -> np.ndarray:
    categories = obs["__categories"][name][:]
    names = np.asarray([x.decode("utf-8") if isinstance(x, bytes) else str(x)
                        for x in categories])
    codes = obs[name][:]
    if (codes < 0).any() or codes.max() >= len(names):
        raise ValueError(f"Unrecognized missing/invalid source category {name}")
    return names[codes]


def extract() -> None:
    if EXTRACTED.is_file():
        return
    if not GZ.is_file():
        raise FileNotFoundError(f"Download verified GEO source first: {GZ}")
    import shutil
    with gzip.open(GZ, "rb") as source, EXTRACTED.open("wb") as target:
        shutil.copyfileobj(source, target)


def source_data() -> tuple[pd.DataFrame, sparse.csr_matrix, np.ndarray]:
    extract()
    with h5py.File(EXTRACTED, "r") as f:
        obs = pd.DataFrame({k: decode_old_category(f["obs"], k)
                            for k in ("sampleID", "atscore", "apoe", "trem2",
                                      "microglia_subpopulations")})
        genes = np.array([x.decode("utf-8") if isinstance(x, bytes) else str(x)
                          for x in f["var/genename"][:]], dtype=str)
        x = f["X"]
        if x.attrs.get("encoding-type") != "csr_matrix":
            raise ValueError("GSE243292 must expose authentic CSR raw UMI counts")
        shape = tuple(map(int, x.attrs["shape"]))
        mat = sparse.csr_matrix((x["data"][:], x["indices"][:], x["indptr"][:]), shape=shape)
    if shape != (3982, 26423) or obs.sampleID.nunique() != 15 or len(set(genes)) != len(genes):
        raise ValueError("GEO source shape, donor count, or gene identity unexpectedly changed")
    if (mat.data < 0).any() or np.any(np.abs(mat.data - np.rint(mat.data)) > 1e-6):
        raise ValueError("GSE243292 source is not authentic integer UMI counts")
    if obs.groupby("sampleID")[["atscore", "apoe", "trem2"]].nunique().gt(1).any().any():
        raise ValueError("GEO donor clinical fields inconsistent within sampleID")
    if not set(obs.atscore) <= set(STAGES):
        raise ValueError("GSE243292 has unexpected source A/T labels")
    return obs, mat, genes


def aggregate(mat: sparse.csr_matrix, labels: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    names, codes = np.unique(labels.astype(str).to_numpy(), return_inverse=True)
    selector = sparse.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))),
                                 shape=(len(names), len(codes)))
    return (selector @ mat).toarray(), names


def gene_set_scores(counts: np.ndarray, names: np.ndarray, genes: np.ndarray,
                    groups: dict[str, set[str]]) -> pd.DataFrame:
    expressed = (counts >= 5).sum(axis=0) >= max(3, len(counts) // 4)
    expression = pd.DataFrame(log_cpm(counts)[:, expressed].T,
                              index=pd.Index(genes[expressed]), columns=names)
    rows = []
    for label, markers in groups.items():
        # Require >=10 genes independently measured; report failures rather
        # than substituting synthetic signature scores.
        try:
            values, covered = signature_score(expression, markers)
        except ValueError:
            continue
        rows.extend({"group": group, "signature": label, "score": value,
                     "n_genes_covered": covered, "n_genes_original": len(markers)}
                    for group, value in values.items())
    return pd.DataFrame(rows)


def source_derived_m3_markers() -> tuple[dict[str, set[str]], str]:
    marker_path = ROOT / "results/seaad_M3_state_markers.csv"
    if not marker_path.is_file():
        return {}, "unavailable_M3_source_markers"
    markers = pd.read_csv(marker_path)
    if not {"gene", "log2fold_M3_vs_other", "q_fdr"} <= set(markers):
        raise ValueError("Source discovery M3 markers schema unexpected")
    valid = markers.loc[(markers.q_fdr < .05) &
                        (~markers.gene.str.startswith("MT-")) &
                        (~markers.gene.str.match("^RP[SL]"))].copy()
    up = set(valid.loc[valid.log2fold_M3_vs_other > .5].sort_values(
        "log2fold_M3_vs_other", ascending=False).head(60).gene)
    down = set(valid.loc[valid.log2fold_M3_vs_other < -.5].sort_values(
        "log2fold_M3_vs_other").head(60).gene)
    out = {}
    if len(up) >= 10:
        out["SEAAD_M3_up_transferred"] = up
    if len(down) >= 10:
        out["SEAAD_M3_down_transferred"] = down
    return out, ("transferred_source_derived_state_markers" if out else "no_stable_M3_discovery_markers")


def fit_stage(values: pd.DataFrame) -> list[dict]:
    """Donor-level exploratory ordinal score; 15 participants, two controls."""
    out = []
    for signature, cohort in values.groupby("signature", observed=True):
        if len(cohort) != 15:
            continue
        frame = cohort.sort_values("sampleID").copy()
        X = sm.add_constant(frame[["stage", "apoe_e4", "trem2_r47h"]].astype(float))
        try:
            model = sm.OLS(frame.score.astype(float), X).fit(cov_type="HC3")
        except (ValueError, np.linalg.LinAlgError):
            continue
        rho, rho_p = stats.spearmanr(frame.stage, frame.score)
        lo, hi = model.conf_int().loc["stage"]
        out.append({"signature": signature, "n_donors": 15,
                    "n_nonpathological_donors": int((frame.stage == 0).sum()),
                    "n_pathological_aging": int((frame.stage == 1).sum()),
                    "n_AD": int((frame.stage == 2).sum()),
                    "beta_stage_hc3_adjusted_apoe_trem2": model.params["stage"],
                    "ci_low": lo, "ci_high": hi, "p_hc3": model.pvalues["stage"],
                    "spearman_unadjusted": rho, "p_spearman": rho_p,
                    "adjustment": "APOE_e4_dosage + TREM2_R47H; age and sex absent from source",
                    "validation_level": "external program association; not exact Micro-PVM_3 cell-label replication"})
    result = pd.DataFrame(out)
    if not result.empty:
        result["q_hc3_all_tested_signatures"] = bh_adjust(result.p_hc3.to_numpy())
    return out if result.empty else result.to_dict(orient="records")


def run() -> None:
    source, matrix, genes = source_data()
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    per_cell_depth = np.asarray(matrix.sum(axis=1)).ravel()
    per_cell_genes = np.diff(matrix.indptr)
    is_mt = np.char.startswith(genes.astype(str), "MT-")
    mtcounts = np.asarray(matrix[:, is_mt].sum(axis=1)).ravel()
    source["umis"] = per_cell_depth
    source["genes_detected"] = per_cell_genes
    source["mito_fraction"] = mtcounts / np.maximum(per_cell_depth, 1)
    qc = source.groupby("sampleID", observed=True).agg(
        n_source_microglia=("sampleID", "size"),
        median_UMI=("umis", "median"), median_genes=("genes_detected", "median"),
        median_mt_fraction=("mito_fraction", "median"),
        fraction_mt_gt_20pct=("mito_fraction", lambda v: float((v > .2).mean()))).reset_index()
    qc.to_csv(out / "GSE243292_source_quality.csv", index=False)

    clinical = source.groupby("sampleID", observed=True)[["atscore", "apoe", "trem2"]].first()
    clinical["stage"] = clinical.atscore.map(STAGES)
    clinical["apoe_e4"] = clinical.apoe.str.count("E4")
    clinical["trem2_r47h"] = clinical.trem2.eq("R47H").astype(int)
    donor_counts, donors = aggregate(matrix, source.sampleID)
    if not np.array_equal(np.sort(donors), np.sort(clinical.index.astype(str).to_numpy())):
        raise ValueError("GEO source donor IDs do not align expression and clinical metadata")
    groups = get_gene_sets()
    transferred, status = source_derived_m3_markers()
    groups.update(transferred)
    scores = gene_set_scores(donor_counts, donors, genes, groups)
    if scores.empty:
        raise ValueError("No genuine source GEO signature genes could be scored")
    scores["sampleID"] = scores["group"].astype(str)
    scores = scores.merge(clinical.reset_index(), on="sampleID", validate="many_to_one")
    scores.to_csv(out / "GSE243292_donor_signature_scores.csv", index=False)
    donor_fits = pd.DataFrame(fit_stage(scores))
    donor_fits.to_csv(out / "GSE243292_external_donor_models.csv", index=False)

    subpop = pd.crosstab(source.sampleID, source.microglia_subpopulations).reindex(
        index=donors, fill_value=0)
    subpop["n_total"] = subpop.sum(axis=1)
    subpop["ARM_vs_Homeostatic_logratio"] = np.log(
        (subpop["ARM"] + .5) / (subpop["Homeostatic"] + .5))
    subpop = subpop.merge(clinical, left_index=True, right_index=True, validate="one_to_one")
    subpop.rename_axis("sampleID").to_csv(out / "GSE243292_donor_subpopulation_counts.csv")

    # Source annotated ARM is not relabeled as SEAAD Micro-PVM_3. A donor-
    # paired ARM/Homeostatic profile is an optional orthogonal biology test.
    sub_key = source.sampleID.astype(str) + "|" + source.microglia_subpopulations.astype(str)
    counts, pair_names = aggregate(matrix, sub_key)
    select = []
    for donor in donors:
        for subtype in ("ARM", "Homeostatic"):
            key = donor + "|" + subtype
            found = np.flatnonzero(pair_names == key)
            if len(found) == 1 and int((sub_key == key).sum()) >= 5:
                select.append((donor, subtype, int(found[0])))
    paired_score_rows = []
    if select:
        ix = np.asarray([index for _, _, index in select], dtype=int)
        prof_scores = gene_set_scores(counts[ix], np.array([f"{d}|{t}" for d, t, _ in select]),
                                      genes, groups)
        paired_score_rows = prof_scores.to_dict(orient="records")
    pd.DataFrame(paired_score_rows, columns=["group", "signature", "score", "n_genes_covered",
                                              "n_genes_original"]).to_csv(
        out / "GSE243292_microglia_subtype_signature_scores.csv", index=False)
    paired_tests = []
    if paired_score_rows:
        for sig, group in pd.DataFrame(paired_score_rows).groupby("signature", observed=True):
            matrix_scores = group.assign(
                donor=group.group.str.split("|", regex=False).str[0],
                subtype=group.group.str.split("|", regex=False).str[1]).pivot(
                    index="donor", columns="subtype", values="score").dropna()
            if len(matrix_scores) >= 6:
                diff = matrix_scores["ARM"] - matrix_scores["Homeostatic"]
                stat, p = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
                paired_tests.append({"signature": sig, "n_paired_original_donors": len(diff),
                                     "median_ARM_minus_Homeostatic": float(np.median(diff)),
                                     "p_wilcoxon": p,
                                     "caution": "ARM vs homeostatic from source taxonomy; not SEAAD subtype labels"})
    tests = pd.DataFrame(paired_tests, columns=[
        "signature", "n_paired_original_donors", "median_ARM_minus_Homeostatic",
        "p_wilcoxon", "caution"])
    if len(tests):
        tests["q_paired_signatures"] = bh_adjust(tests.p_wilcoxon.to_numpy())
    tests.to_csv(out / "GSE243292_ARM_vs_homeostatic_paired.csv", index=False)

    figure = scores.loc[scores.signature == "SenMayo"].copy().sort_values("stage")
    fig, ax = plt.subplots(figsize=(7.8, 4.5))
    rng = np.random.default_rng(243292)
    ax.scatter(figure.stage.to_numpy() + rng.normal(0, .06, len(figure)), figure.score,
               c="#267881", alpha=.85)
    ax.set(xticks=[0, 1, 2], xticklabels=["A−T− (2)", "A+T− (5)", "A+T+ (8)"],
           ylabel="SenMayo donor pseudobulk z-score",
           title="Independent GEO GSE243292: n=15 original microglia donors")
    fig.tight_layout()
    for suffix in ("png", "pdf", "tiff"):
        fig.savefig(ROOT / "figures" / f"Fig16_GSE243292_external_microglia.{suffix}",
                    dpi=250 if suffix != "pdf" else None)
    plt.close(fig)
    provenance = {"accession": "GSE243292", "n_original_donors": int(len(donors)),
                  "n_original_microglial_nuclei": int(len(source)),
                  "phenotype_counts": clinical.atscore.value_counts().to_dict(),
                  "source_raw_integer_UMI_verified": True,
                  "marker_transfer": status, "transferred_gene_sets": {k: len(v) for k, v in transferred.items()},
                  "GEO_independent_study": True,
                  "donor_identity_crosswalk_with_SEAAD": "unavailable; cannot cryptographically exclude cross-cohort overlap",
                  "statistical_limits": ["Only two A-T- normal donors", "Age/sex source metadata unavailable",
                                         "APOE genotype/TREM2 stage confounding", "Not exact original SEA-AD state classification"]}
    (out / "GSE243292_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (ROOT / "reports/external_GEO.md").write_text(
        "# External GEO GSE243292, executed with source raw UMI\n\n"
        f"Original 3982 microglial nuclei and {len(donors)} genuine donor samples: "
        "2 A−T−, 5 A+T− and 8 A+T+. The study is not the Mathys ROSMAP "
        "controlled 48-donor atlas. Source classification ARM/Homeostatic is preserved. "
        "Transported SEA-AD Micro-PVM_3 markers are *program-level* comparison "
        "only: direct subtype identity replication is NOT established. "
        "Donor-stage associations are exploratory and underpowered, particularly "
        "because only two normal donors are available and source age/sex unavailable. "
        "HC3 APOE/TREM2-adjusted estimates, full-family BH q, and donor-paired "
        "Wilcoxon tests are recorded; no cell-level pseudoreplication.\n\n"
        f"Transferred source-derived marker status: `{status}`.\n")
    print(f"source-discovery analysis external GEO: {len(source)} source nuclei, {len(donors)} donors; "
          f"{len(donor_fits)} donor-level tests, marker transfer {status}")


if __name__ == "__main__":
    run()
