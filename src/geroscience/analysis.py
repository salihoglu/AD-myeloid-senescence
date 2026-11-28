"""Real-data exploratory evaluation of senescence in public AD microarrays.

This module deliberately does not imply cell-specific, spatial or epigenomic
analyses. Primary biological units are donor-region observations; models are
fit separately by brain region to avoid pseudoreplication across regions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import warnings
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from geroscience.geo import (clinical_gse48350, clinical_gse5281,
                             gene_expression, load_series, parse_platform)


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"


def markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in frame.itertuples(index=False, name=None):
        cells = [f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join(v.replace("|", "/") for v in cells) + " |")
    return "\n".join(lines)


def bh_adjust(pvalues: np.ndarray) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    out = np.full(p.shape, np.nan)
    keep = np.flatnonzero(np.isfinite(p))
    if len(keep) == 0:
        return out
    order = keep[np.argsort(p[keep])]
    ranks = np.arange(1, len(order) + 1)
    adjusted = np.minimum.accumulate((p[order] * len(order) / ranks)[::-1])[::-1]
    out[order] = np.clip(adjusted, 0, 1)
    return out


def regress(y: np.ndarray, X: np.ndarray, term: int = 1) -> dict[str, np.ndarray]:
    """Multiple OLS with shared complete design; results in feature order."""
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    X = np.asarray(X, dtype=np.float64)
    if len(X) != len(y) or not np.isfinite(y).all() or not np.isfinite(X).all():
        raise ValueError("Invalid regression dimensions or missing values")
    n, k = X.shape
    if n <= k + 3 or np.linalg.matrix_rank(X) != k:
        raise ValueError("Insufficient samples or rank-deficient design")
    inv = np.linalg.inv(X.T @ X)
    coefficient = inv @ (X.T @ y)
    residual = y - X @ coefficient
    stderr = np.sqrt(np.maximum((residual ** 2).sum(axis=0) / (n - k), 0) * inv[term, term])
    t = np.divide(coefficient[term], stderr, out=np.zeros_like(stderr), where=stderr > 0)
    p = 2 * stats.t.sf(np.abs(t), df=n - k)
    ci_low = coefficient[term] - stats.t.ppf(0.975, n - k) * stderr
    ci_high = coefficient[term] + stats.t.ppf(0.975, n - k) * stderr
    return {"beta": coefficient[term], "se": stderr, "p": p, "ci_low": ci_low,
            "ci_high": ci_high, "n": np.full(y.shape[1], n)}


def signatures(raw: Path) -> tuple[dict[str, set[str]], pd.DataFrame]:
    book = pd.read_excel(raw / "Saul2022_MOESM4.xlsx", sheet_name="human")
    senmayo = set(book["Gene(human)"].dropna().astype(str))
    if len(senmayo) != 125:
        raise ValueError(f"Original SenMayo supplement has {len(senmayo)} genes, expected 125")
    pathways = {}
    with zipfile.ZipFile(raw / "ReactomePathways.gmt.zip") as z:
        for row in z.read("ReactomePathways.gmt").decode().splitlines():
            name, ident, *genes = row.strip().split("\t")
            if ident in ("R-HSA-168249", "R-HSA-2559583"):
                pathways[ident] = set(genes)
    if set(pathways) != {"R-HSA-168249", "R-HSA-2559583"}:
        raise ValueError("Missing official Reactome pathways")
    gene_sets = {"SenMayo": senmayo, "Reactome_Cellular_Senescence": pathways["R-HSA-2559583"],
                 "Reactome_Innate_Immune": pathways["R-HSA-168249"]}
    overlap = []
    for a in gene_sets:
        for b in gene_sets:
            if a < b:
                overlap.append({"signature_a": a, "signature_b": b,
                                "intersection": len(gene_sets[a] & gene_sets[b]),
                                "union": len(gene_sets[a] | gene_sets[b]),
                                "jaccard": len(gene_sets[a] & gene_sets[b]) / len(gene_sets[a] | gene_sets[b])})
    return gene_sets, pd.DataFrame(overlap)


def signature_score(expression: pd.DataFrame, genes: set[str]) -> tuple[pd.Series, int]:
    valid = sorted(set(expression.index) & genes)
    if len(valid) < 10:
        raise ValueError(f"Only {len(valid)} genes of signature detected")
    values = expression.loc[valid].to_numpy(dtype=float)
    sd = values.std(axis=1, ddof=1)
    good = sd > 1e-8
    if good.sum() < 10:
        raise ValueError("Too few variable signature genes")
    z = (values[good] - values[good].mean(axis=1, keepdims=True)) / sd[good, None]
    return pd.Series(z.mean(axis=0), index=expression.columns), int(good.sum())


def design(meta: pd.DataFrame, adjust_immune: pd.Series | None = None) -> np.ndarray:
    X = [np.ones(len(meta)), (meta.group == "AD").to_numpy(dtype=float),
         (meta.age - meta.age.mean()).to_numpy(dtype=float),
         (meta.sex == "male").to_numpy(dtype=float)]
    if adjust_immune is not None:
        X.append(adjust_immune.loc[meta.index].to_numpy(dtype=float))
    return np.column_stack(X)


def run(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    figdir = ROOT / "figures"
    figdir.mkdir(exist_ok=True)
    sigs, overlap = signatures(RAW)
    overlap.to_csv(out / "signature_overlap.csv", index=False)
    platform = parse_platform(RAW / "GPL570.annot.gz")
    summaries = []
    sig_results = []
    differential = []
    age_results = []
    braak_results = []
    effect_tables = {}
    for accession in ("GSE48350", "GSE5281"):
        metadata, probe_expr = load_series(RAW / f"{accession}_series_matrix.txt.gz")
        meta = (clinical_gse48350(metadata) if accession == "GSE48350"
                else clinical_gse5281(metadata, RAW / "GSE5281_sample_characteristics.xls"))
        expr = gene_expression(probe_expr, platform, accession)
        meta.to_csv(out / f"{accession}_sample_metadata.csv", index=False)
        if accession == "GSE48350" and meta.gsm.nunique() != 253:
            raise ValueError("Unexpected GSE48350 sample count")
        if accession == "GSE5281" and meta.gsm.nunique() != 161:
            raise ValueError("Unexpected GSE5281 sample count")
        for region in sorted(meta.region.unique()):
            all_region = meta.loc[meta.region == region].copy()
            sample = all_region.loc[(all_region.age >= 65) & all_region.sex.notna()].copy()
            count = sample.group.value_counts().to_dict()
            info = {"dataset": accession, "region": region, "samples_total": len(all_region),
                    "samples_age_65_plus": len(sample), "AD": count.get("AD", 0),
                    "control": count.get("Control", 0),
                    "donors_verified": sample.donor.nunique() if accession == "GSE48350" else np.nan,
                    "independent_samples_assumed": len(sample),
                    "min_age": float(sample.age.min()) if len(sample) else None,
                    "max_age": float(sample.age.max()) if len(sample) else None}
            summaries.append(info)
            if min(count.get("AD", 0), count.get("Control", 0)) < 7 or len(sample) < 20:
                continue
            if sample.donor.nunique() != len(sample):
                raise ValueError(f"Non-independent donor observations within {accession} {region}")
            X = design(sample)
            if np.linalg.matrix_rank(X) < 4:
                warnings.warn(f"Rank-deficient group model: {accession} {region}")
                continue
            values = expr[sample.index]
            gene_stats = regress(values.to_numpy().T, X)
            gene_de = pd.DataFrame({"gene": values.index, "beta_log2": gene_stats["beta"],
                                    "se": gene_stats["se"], "ci_low": gene_stats["ci_low"],
                                    "ci_high": gene_stats["ci_high"], "p": gene_stats["p"]})
            gene_de["fdr"] = bh_adjust(gene_de.p.to_numpy())
            gene_de["dataset"] = accession
            gene_de["region"] = region
            differential.append(gene_de)
            effect_tables[(accession, region)] = gene_de.set_index("gene").beta_log2
            scores = {}
            for name, genes in sigs.items():
                score, coverage = signature_score(values, genes)
                scores[name] = score
                main = regress(score.loc[sample.index].to_numpy(), X)
                result = {"dataset": accession, "region": region, "signature": name,
                          "n": len(sample), "n_ad": count["AD"], "n_control": count["Control"],
                          "genes_measured": coverage, "beta": float(main["beta"][0]),
                          "ci_low": float(main["ci_low"][0]), "ci_high": float(main["ci_high"][0]),
                          "p": float(main["p"][0]), "model": "AD + age + sex"}
                sig_results.append(result)
            for name in ("SenMayo", "Reactome_Cellular_Senescence"):
                adjusted = regress(scores[name].loc[sample.index].to_numpy(),
                                   design(sample, scores["Reactome_Innate_Immune"]))
                sig_results.append({"dataset": accession, "region": region, "signature": name,
                                    "n": len(sample), "n_ad": count["AD"], "n_control": count["Control"],
                                    "genes_measured": len(sigs[name] & set(values.index)),
                                    "beta": float(adjusted["beta"][0]),
                                    "ci_low": float(adjusted["ci_low"][0]),
                                    "ci_high": float(adjusted["ci_high"][0]),
                                    "p": float(adjusted["p"][0]), "model": "AD + age + sex + innate_immune_score"})
            if accession == "GSE48350":
                controls = all_region.loc[all_region.group == "Control"]
                if len(controls) >= 12:
                    try:
                        X_age = np.column_stack([np.ones(len(controls)), controls.age.to_numpy(dtype=float),
                                                 (controls.sex == "male").to_numpy(dtype=float)])
                        age_score, _ = signature_score(expr[controls.index], sigs["SenMayo"])
                        agefit = regress(age_score.to_numpy(), X_age)
                        age_results.append({"region": region, "n_controls": len(controls),
                                            "beta_per_year": float(agefit["beta"][0]),
                                            "p": float(agefit["p"][0])})
                    except ValueError:
                        pass
                ad = sample.loc[(sample.group == "AD") & sample.braak.notna()]
                if len(ad) >= 12 and ad.braak.nunique() >= 2:
                    try:
                        X_b = np.column_stack([np.ones(len(ad)), ad.braak.to_numpy(dtype=float),
                                               (ad.age - ad.age.mean()).to_numpy(dtype=float),
                                               (ad.sex == "male").to_numpy(dtype=float)])
                        b_score, _ = signature_score(expr[ad.index], sigs["SenMayo"])
                        br = regress(b_score.to_numpy(), X_b)
                        braak_results.append({"region": region, "n_ad": len(ad),
                                              "beta_per_braak_stage": float(br["beta"][0]),
                                              "p": float(br["p"][0])})
                    except ValueError:
                        pass
        del expr, probe_expr
    if not sig_results:
        raise RuntimeError("No eligible, identifiable clinical comparison succeeded")
    cohort = pd.DataFrame(summaries)
    cohort.to_csv(out / "cohort_counts.csv", index=False)
    sigdf = pd.DataFrame(sig_results)
    sigdf["fdr_all_signature_tests"] = bh_adjust(sigdf.p.to_numpy())
    sigdf.to_csv(out / "signature_associations.csv", index=False)
    pd.concat(differential, ignore_index=True).to_csv(out / "regional_differential_expression.csv.gz",
                                                      index=False, compression="gzip")
    age = pd.DataFrame(age_results)
    age["fdr"] = bh_adjust(age.p.to_numpy()) if len(age) else []
    age.to_csv(out / "healthy_control_age_associations.csv", index=False)
    braak = pd.DataFrame(braak_results)
    braak["fdr"] = bh_adjust(braak.p.to_numpy()) if len(braak) else []
    braak.to_csv(out / "AD_only_braak_associations.csv", index=False)
    comparisons = []
    for (accession, region), gene_effect in effect_tables.items():
        if accession != "GSE48350" or ("GSE5281", region) not in effect_tables:
            continue
        counterpart = effect_tables[("GSE5281", region)]
        shared = gene_effect.index.intersection(counterpart.index)
        r, _ = stats.spearmanr(gene_effect.loc[shared], counterpart.loc[shared])
        comparisons.append({"region": region, "n_genes": len(shared),
                            "spearman_beta": r,
                            "warning": "bulk tissue vs laser-captured neurons; not same cell-type replication"})
    pd.DataFrame(comparisons).to_csv(out / "cross_context_gene_concordance.csv", index=False)
    make_figures(sigdf, cohort, figdir)
    provenance = {"date_utc": datetime.now(timezone.utc).isoformat(),
                  "software": "geroscience 0.1.0", "input_sha256": {}}
    # Only explicitly registered, complete source files count as provenance;
    # ignore unrelated temporary or partial files in the download directory.
    registered = json.loads((ROOT / "data" / "manifest.json").read_text())
    for entry in registered:
        file = RAW / entry["filename"]
        digest = hashlib.sha256()
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        observed = digest.hexdigest()
        if observed != entry["sha256"]:
            raise ValueError(f"Source digest conflict: {file.name}")
        provenance["input_sha256"][file.name] = observed
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    report = ["# Real-data execution report", "",
              "This execution contains **human GPL570 microarrays** and a separate descriptive GSE138852 snRNA-seq analysis. It does not contain spatial transcriptomics or epigenomics.",
              "The full multimodal Original Research protocol was **not completed**. The repository is an honest executed partial analysis, NOT submission-ready.",
              "", "## Measured cohort counts", "", markdown_table(cohort), "",
              "## SenMayo model estimates", "",
              markdown_table(sigdf.loc[sigdf.signature.eq("SenMayo")]), "",
              "## Inference and limitations", "",
              "- GSE48350 is bulk tissue; GSE5281 is laser-captured neuronal material. They cannot independently validate cell-type-specific senescence.",
              "- Multiple sampled brain regions are not treated as independent observations within region-specific models.",
              "- GSE5281 cross-region donor linking is unverified. We do not pool regions.",
              "- SenMayo predominantly reflects SASP-related transcription, so inflammatory specificity remains uncertain.",
              "- GSE48350 tissue expression was preprocessed and per-gene normalized by the original submitters; coefficients are transformed-microarray units, not RNA-seq log fold changes.",
              "- Braak analyses in AD cases only are exploratory and do not identify disease progression temporally.",
              "- GSE138852 authentic snRNA-seq is analyzed separately, at pooled-library level only. See reports/snrna_observations.md; no donor-level P values are produced.",
              "- No original neuropathology images, spatial transcriptomics or ATAC data were analyzed.",
              "- No clinical or translational target claim is warranted without multimodal replication.",
              "", "## Provenance", "",
              "All input checksums are recorded in results/provenance.json; download sources and licenses are described in README.md."]
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "execution_report.md").write_text("\n".join(report) + "\n")


def make_figures(results: pd.DataFrame, cohort: pd.DataFrame, directory: Path) -> None:
    focus = results.loc[(results.signature == "SenMayo") & (results.model == "AD + age + sex")].copy()
    focus = focus.sort_values(["dataset", "region"])
    y = np.arange(len(focus))
    fig, ax = plt.subplots(figsize=(8.5, max(4, 0.44 * len(focus) + 1.6)))
    colors = np.where(focus.dataset.eq("GSE48350"), "#166088", "#ae5a24")
    ax.errorbar(focus.beta, y, xerr=[focus.beta - focus.ci_low, focus.ci_high - focus.beta],
                fmt="none", color="#4b5563", lw=1.2, capsize=2)
    ax.scatter(focus.beta, y, c=colors, s=35, zorder=3)
    ax.set_yticks(y, [f"{r.dataset}: {r.region} (AD={r.n_ad}, C={r.n_control})" for r in focus.itertuples()])
    ax.axvline(0, color="black", lw=0.8, ls="--")
    ax.set_xlabel("AD association with SenMayo standardized score (95% CI)\nAdjusted for age and sex")
    ax.set_title("Age-adjusted SenMayo associations by brain region")
    ax.invert_yaxis()
    fig.tight_layout()
    for ext in ("png", "pdf", "tiff"):
        fig.savefig(directory / f"Fig1_senmayo_regional_forest.{ext}", dpi=300)
    plt.close(fig)
    size = cohort.loc[cohort.samples_age_65_plus > 0]
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(size))
    ax.bar(x - .18, size.control, .35, label="Control", color="#166088")
    ax.bar(x + .18, size.AD, .35, label="Alzheimer", color="#ae5a24")
    ax.set_xticks(x, [f"{r.dataset}\n{r.region}" for r in size.itertuples()], rotation=45, ha="right")
    ax.set_ylabel("Samples aged ≥65 per region")
    ax.set_title("Verified GEO clinical sample counts")
    ax.legend(frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf", "tiff"):
        fig.savefig(directory / f"Fig2_sample_counts.{ext}", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    run(args.out)


if __name__ == "__main__":
    main()
