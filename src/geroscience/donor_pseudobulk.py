"""Authentic GSE264648 donor-aware glial pseudobulk reanalysis.

Scientific unit is an original donor (17), never 89,771 sequenced nuclei.
Donor-by-region profiles are used only for descriptive regional contrasts and
for computing tissue-composition summaries. The primary estimates collapse
all original regions to one donor profile per cell type.
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rdata
from scipy import sparse, stats

from geroscience.analysis import ROOT, RAW, bh_adjust, regress, signature_score, markdown_table
from geroscience.new_cohorts import hc3_inference

CELL_TYPES = {
    "microglia": "Micro",
    "astrocytes": "Astro",
    "oligodendrocytes": "Oligo",
}
SOURCE = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE264648"
RANDOM_SEED = 264648


def get_gene_sets() -> dict[str, set[str]]:
    # Only independently curated, downloaded source definitions; no hard-coded
    # signatures inferred from disease results.
    book = pd.read_excel(RAW / "Saul2022_MOESM4.xlsx", sheet_name="human")
    senmayo = set(book["Gene(human)"].dropna().astype(str))
    if len(senmayo) != 125:
        raise AssertionError("Authentic Saul et al. SenMayo gene set must have 125 genes")
    requested = {
        "SenMayo": None,
        "Reactome_Cellular_Senescence": "R-HSA-2559583",
        "Reactome_DNA_Damage_Senescence": "R-HSA-2559586",
        "Reactome_SASP": "R-HSA-2559582",
        "Reactome_Innate_Immune": "R-HSA-168249",
        "Reactome_Interferon": "R-HSA-909733",
    }
    sets = {"SenMayo": senmayo}
    lookup = {v: k for k, v in requested.items() if v is not None}
    with zipfile.ZipFile(RAW / "ReactomePathways.gmt.zip") as z:
        for row in z.read("ReactomePathways.gmt").decode().splitlines():
            _, ident, *genes = row.split("\t")
            if ident in lookup:
                sets[lookup[ident]] = set(genes)
    if set(sets) != set(requested):
        raise AssertionError(f"Missing independently curated signature: {set(requested)-set(sets)}")
    return sets


def source_metadata(name: str) -> pd.DataFrame:
    metadata = rdata.read_rds(RAW / f"GSE264648_metadata_{name}.rds.gz")
    if not isinstance(metadata, pd.DataFrame):
        raise TypeError(f"Unexpected source metadata type for {name}")
    required = {"individual", "diagnosis", "brain_region", "age", "sex", "manifest", "braak"}
    if not required.issubset(metadata.columns):
        raise ValueError(f"Missing authentic metadata fields: {required-set(metadata.columns)}")
    if metadata.index.has_duplicates or metadata[sorted(required)].isna().any().any():
        raise ValueError(f"Missing source field or duplicated barcode: {name}")
    if not set(metadata.diagnosis.astype(str)) <= {"AD", "Control"}:
        raise ValueError(f"Uncertified AD/control label in {name}")
    return metadata


def donor_metadata(meta: pd.DataFrame) -> pd.DataFrame:
    base = meta[["individual", "diagnosis", "age", "sex", "braak"]].copy()
    if (base.groupby("individual", observed=True).nunique(dropna=False) > 1).any().any():
        raise ValueError("Conflicting original clinical annotations within a donor")
    out = base.drop_duplicates("individual").set_index("individual").sort_index()
    out["age"] = pd.to_numeric(out.age, errors="raise")
    out["braak"] = pd.to_numeric(out.braak, errors="raise")
    if out.index.nunique() != 17 or (out.diagnosis == "AD").sum() != 9:
        raise ValueError("Source GSE264648 original donor totals changed")
    return out


def source_counts(cell: str, meta: pd.DataFrame) -> tuple[sparse.csc_matrix, list[str]]:
    original = rdata.read_rds(RAW / f"GSE264648_counts_{cell}.rds.gz")
    # rdata explicitly returns the S4 dgCMatrix slots as a namespace. Convert
    # genuine R column-compressed counts to SciPy, never densify the nuclei matrix.
    if "dgCMatrix" not in set(original.__dict__.get("class", [])):
        raise ValueError("Unexpected RDS matrix class; refuse to infer RDS layout")
    shape = tuple(int(v) for v in original.Dim)
    names = [str(v) for v in original.Dimnames[0]]
    cells = [str(v) for v in original.Dimnames[1]]
    if cells != meta.index.astype(str).tolist() or shape[1] != len(meta):
        raise ValueError("Original RNA counts and source cell metadata do not align")
    if len(set(names)) != len(names):
        raise ValueError("Duplicate RDS gene symbols require explicit source remapping")
    matrix = sparse.csc_matrix((original.x, original.i, original.p), shape=shape)
    if (matrix.data < 0).any() or not np.isfinite(matrix.data).all():
        raise ValueError("Nonfinite or negative source counts")
    return matrix, names


def sum_by_group(mat: sparse.csc_matrix, keys: list[str]) -> tuple[np.ndarray, list[str]]:
    unique = sorted(set(keys))
    index = {name: i for i, name in enumerate(unique)}
    groups = sparse.csr_matrix((np.ones(len(keys)),
                                (np.arange(len(keys)), np.array([index[x] for x in keys]))),
                               shape=(len(keys), len(unique)))
    result = (mat @ groups).toarray()
    return result, unique


def log_cpm(counts: np.ndarray) -> np.ndarray:
    if not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("Invalid counts")
    depths = counts.sum(axis=0)
    if np.any(depths <= 0):
        raise ValueError("Zero library size: cannot normalize")
    return np.log2(1.0 + 1e6 * counts / depths)


def model_design(donors: pd.DataFrame, immune: np.ndarray | None = None,
                 composition: np.ndarray | None = None) -> np.ndarray:
    exposure = (donors.diagnosis == "AD").to_numpy(dtype=float)
    age = donors.age.to_numpy(dtype=float)
    if not set(donors.sex.astype(str)) <= {"M", "F"}:
        raise ValueError("Unknown sex code")
    cols = [np.ones(len(donors)), exposure, age-age.mean(),
            (donors.sex == "M").to_numpy(dtype=float)]
    for extra in (immune, composition):
        if extra is not None:
            v = np.asarray(extra, dtype=float)
            cols.append(v-v.mean())
    X = np.column_stack(cols)
    if not np.isfinite(X).all() or np.linalg.matrix_rank(X) != X.shape[1]:
        raise ValueError("Missing covariate or rank-deficient donor model")
    return X


def random_signature_empirical(y: np.ndarray, z: np.ndarray, candidates: np.ndarray,
                               length: int, X: np.ndarray, seed: int, B: int = 499) -> float:
    """Signed effect magnitude against size-matched non-signature gene sets.

    A gene-set benchmarking null, not a clinical sample-label permutation test.
    """
    if len(candidates) < length:
        return float("nan")
    betas = []
    rng = np.random.default_rng(seed)
    for _ in range(B):
        chosen = rng.choice(candidates, length, replace=False)
        score = z[chosen].mean(axis=0)
        betas.append(float(regress(score, X)["beta"][0]))
    observed = float(regress(y, X)["beta"][0])
    return float((1 + sum(abs(x) >= abs(observed) for x in betas)) / (B + 1))


def full_cell_composition() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    meta = source_metadata("all_celltype")
    donor = donor_metadata(meta)
    if meta.manifest.nunique() != 49:
        raise ValueError("Expected 49 published source tissue blocks")
    table = pd.crosstab([meta.individual, meta.brain_region], meta.celltype_global)
    table = table.reindex(columns=sorted(table.columns.astype(str)), fill_value=0)
    units = table.reset_index().rename(columns={"individual": "donor", "brain_region": "region"})
    units["n_all_nuclei"] = table.sum(axis=1).to_numpy()
    for cell, celltype in CELL_TYPES.items():
        units[f"fraction_{cell}"] = units[celltype] / units["n_all_nuclei"]
    pooled = pd.crosstab(meta.individual, meta.celltype_global).reindex(donor.index, fill_value=0)
    proportions = pd.DataFrame(index=donor.index)
    for cell, celltype in CELL_TYPES.items():
        proportions[f"fraction_{cell}"] = pooled[celltype] / pooled.sum(axis=1)
    return units, proportions, pooled, donor


def cell_composition_associations(pooled: pd.DataFrame, donor: pd.DataFrame) -> pd.DataFrame:
    """Captured nucleus fractions, not histological tissue abundances."""
    X = model_design(donor)
    total = pooled.sum(axis=1).to_numpy(dtype=float)
    rows = []
    for cell in pooled.columns:
        num = pooled[cell].to_numpy(dtype=float)
        response = np.log((num + .5) / (total - num + .5))
        fit = regress(response, X)
        robust = hc3_inference(response, X)
        rows.append({"cell_type": str(cell), "n_donors": len(donor), "n_source_nuclei": int(num.sum()),
                     "beta_log_odds_fraction": float(fit["beta"][0]),
                     "ci_low": float(fit["ci_low"][0]), "ci_high": float(fit["ci_high"][0]),
                     "p": float(fit["p"][0]), "p_hc3": robust["p_hc3"],
                     "measurement": "sequenced nucleus fraction, not tissue cell abundance"})
    results = pd.DataFrame(rows)
    results["fdr_7_cell_fractions"] = bh_adjust(results.p.to_numpy())
    return results


def run() -> None:
    outputs = ROOT / "results"
    outputs.mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)
    sets = get_gene_sets()
    units, fractions, pooled_all, clinical_all = full_cell_composition()
    units.to_csv(outputs / "cell_type_composition_by_donor_region.csv", index=False)
    fractions.rename_axis("donor").to_csv(outputs / "cell_type_composition_by_donor.csv")
    composition_tests = cell_composition_associations(pooled_all, clinical_all)
    composition_tests.to_csv(outputs / "cell_type_composition_associations.csv", index=False)
    all_results, all_de, count_records, donor_scores, regions, sensitivity = [], [], [], [], [], []
    for cell_number, (cell, category) in enumerate(CELL_TYPES.items()):
        meta = source_metadata(cell)
        donors = donor_metadata(meta)
        if not meta.individual.isin(donors.index).all() or meta.manifest.nunique() != 49:
            raise ValueError("Invalid original donor/sample join")
        mat, genes = source_counts(cell, meta)
        gene_index = pd.Index(genes)
        counts, donor_ids = sum_by_group(mat, meta.individual.astype(str).tolist())
        if donor_ids != sorted(donors.index.astype(str).tolist()):
            raise ValueError("Donor order mismatch")
        # Detection filter determined without looking at case/control outcomes.
        expressed = (counts >= 10).sum(axis=1) >= 4
        expr = pd.DataFrame(log_cpm(counts[expressed]), index=gene_index[expressed],
                            columns=donor_ids)
        clinical = donors.loc[donor_ids]
        X = model_design(clinical)
        # All denominators are explicitly donor counts; original nuclei merely
        # influence library precision and QC.
        count_records.append({"cell_type": cell, "n_source_nuclei": len(meta),
                              "n_original_libraries": meta.manifest.nunique(),
                              "n_original_donors": len(donors), "n_AD_donors": (donors.diagnosis == "AD").sum(),
                              "n_control_donors": (donors.diagnosis == "Control").sum(),
                              "n_detected_genes": len(expr), "sample_unit": "donor"})
        innate, _ = signature_score(expr, sets["Reactome_Innate_Immune"])
        z = expr.to_numpy(dtype=float)
        sd = z.std(axis=1, ddof=1)
        variable = sd > 1e-8
        z[variable] = (z[variable] - z[variable].mean(axis=1, keepdims=True)) / sd[variable, None]
        z[~variable] = 0
        universe = np.flatnonzero(variable)
        for sig_number, (signature, gene_set) in enumerate(sets.items()):
            try:
                score, coverage = signature_score(expr, gene_set)
            except ValueError:
                continue
            fit = regress(score.to_numpy(), X)
            robust = hc3_inference(score.to_numpy(), X)
            candidate = np.array([i for i in universe if expr.index[i] not in gene_set], dtype=int)
            empirical = random_signature_empirical(score.to_numpy(), z, candidate, coverage,
                                                  X, RANDOM_SEED + 100 * cell_number + sig_number)
            result = {"dataset": "GSE264648", "cell_type": cell, "signature": signature,
                      "model": "AD + age + sex", "n_donors": len(donors),
                      "n_AD": int((clinical.diagnosis == "AD").sum()),
                      "n_control": int((clinical.diagnosis == "Control").sum()),
                      "genes_measured": coverage, "beta": float(fit["beta"][0]),
                      "ci_low": float(fit["ci_low"][0]), "ci_high": float(fit["ci_high"][0]),
                      "p": float(fit["p"][0]), "p_hc3": robust["p_hc3"],
                      "p_random_genes": empirical}
            all_results.append(result)
            for donor_id, score_value in score.items():
                donor_scores.append({"donor": donor_id, "diagnosis": clinical.loc[donor_id, "diagnosis"],
                                     "age": clinical.loc[donor_id, "age"], "sex": clinical.loc[donor_id, "sex"],
                                     "braak": clinical.loc[donor_id, "braak"], "cell_type": cell,
                                     "signature": signature, "score": float(score_value)})
            if signature != "Reactome_Innate_Immune":
                for model, confounder in [
                    ("AD + age + sex + innate immune score", (innate.to_numpy(), None)),
                    ("AD + age + sex + own cell fraction", (None, fractions.loc[donor_ids, f"fraction_{cell}"].to_numpy()))]:
                    try:
                        design = model_design(clinical, *confounder)
                        fit2 = regress(score.to_numpy(), design)
                        robust2 = hc3_inference(score.to_numpy(), design)
                        sensitivity.append({"cell_type": cell, "signature": signature,
                                            "model": model, "n_donors": len(donors),
                                            "beta": float(fit2["beta"][0]),
                                            "p": float(fit2["p"][0]), "p_hc3": robust2["p_hc3"]})
                    except ValueError:
                        sensitivity.append({"cell_type": cell, "signature": signature,
                                            "model": model, "n_donors": len(donors),
                                            "beta": np.nan, "p": np.nan, "p_hc3": np.nan})
        de_fit = regress(expr.T.to_numpy(dtype=float), X)
        de = pd.DataFrame({"cell_type": cell, "gene": expr.index, "beta_logcpm": de_fit["beta"],
                           "p": de_fit["p"]})
        de["fdr_within_cell_type"] = bh_adjust(de.p.to_numpy())
        all_de.append(de)

        # Same-donor regional profiles are never pooled as independent people.
        regional_keys = [f"{d}|{r}" for d, r in zip(meta.individual, meta.brain_region)]
        regional_counts, profile_ids = sum_by_group(mat, regional_keys)
        regional_data = pd.DataFrame(log_cpm(regional_counts[expressed]),
                                     index=expr.index, columns=profile_ids)
        for region in sorted(set(meta.brain_region.astype(str))):
            block_ids = [x for x in profile_ids if x.endswith("|"+region)]
            if len(block_ids) < 13:
                continue
            chosen = [x.split("|", 1)[0] for x in block_ids]
            if len(chosen) != len(set(chosen)):
                raise ValueError("Repeated donor within region")
            submeta = donors.loc[chosen]
            design = model_design(submeta)
            for signature, gene_set in sets.items():
                try:
                    score, coverage = signature_score(regional_data[block_ids], gene_set)
                    fit = regress(score.to_numpy(), design)
                except ValueError:
                    continue
                regions.append({"cell_type": cell, "brain_region": region, "signature": signature,
                                "n_distinct_donors": len(block_ids), "n_AD": int((submeta.diagnosis == "AD").sum()),
                                "n_control": int((submeta.diagnosis == "Control").sum()),
                                "beta": float(fit["beta"][0]), "p": float(fit["p"][0])})
    main = pd.DataFrame(all_results)
    if not len(main) or set(main.cell_type) != set(CELL_TYPES):
        raise AssertionError("All three authentic glial cell-type analyses are mandatory")
    main["fdr_18_glial_signature_tests"] = bh_adjust(main.p.to_numpy())
    main["fdr_18_hc3_tests"] = bh_adjust(main.p_hc3.to_numpy())
    main.to_csv(outputs / "donor_pseudobulk_signatures.csv", index=False)
    pd.DataFrame(count_records).to_csv(outputs / "pseudobulk_source_qc.csv", index=False)
    pd.DataFrame(donor_scores).to_csv(outputs / "donor_signature_scores.csv", index=False)
    pd.DataFrame(regions).assign(
        fdr_regional_family=lambda x: bh_adjust(x.p.to_numpy())
    ).to_csv(outputs / "regional_donor_signatures.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(outputs / "glial_confounder_sensitivity.csv", index=False)
    pd.concat(all_de, ignore_index=True).to_csv(outputs / "glial_differential_expression.csv.gz", index=False, compression="gzip")
    make_figure(main, ROOT / "figures" / "Fig9_GSE264648_donor_aware_glia")
    make_composition_figure(composition_tests, ROOT / "figures" / "Fig10_GSE264648_nuclear_composition")
    summary = ["# donor-level analysis donor-aware GSE264648 validation", "",
               f"Original GEO accession: {SOURCE}; previously published by Fancy et al. (2024).",
               "The source has 17 independent donors (9 AD / 8 Control), 49 donor-region libraries,",
               "and three mutually exclusive glial cell-type matrices. Nuclei are NOT independent samples.",
               "Scores come from independent published gene sets. Statistical contrasts are cross-sectional.",
               "Donor-level models collapse three source regions before testing disease, and adjust age/sex.",
               "HC3 and size-matched random-gene-set sensitivity are exploratory; no causal inference.",
               "Additional inflammation and observed all-cell fractions are observational sensitivities.", "",
               "## Three-cell-type donor-level results", "", markdown_table(main[[
                   "cell_type", "signature", "n_donors", "beta", "p", "p_hc3",
                   "fdr_18_glial_signature_tests", "p_random_genes"]]), "",
               "Donor groups are reused across cell types; significant effects are NOT independent replication.",
               "Published Fancy et al. data are a public source for methodological transfer, not an",
               "independent biological validation of their own claims.", "",
               "## Captured all-atlas cell-class composition (not histology)", "",
               "The denominators derive from 203,970 sequenced nuclei across seven classes",
               "from these same 17 donors, not physical in situ cell abundance.",
               "The seven AD/control regression tests have separate within-family BH correction.", "",
               markdown_table(composition_tests[["cell_type", "n_donors", "n_source_nuclei",
                                                 "beta_log_odds_fraction", "p", "p_hc3",
                                                 "fdr_7_cell_fractions"]]), ""]
    (ROOT / "reports" / "donor_pseudobulk_execution.md").write_text("\n".join(summary))
    print(f"GSE264648 DONE: {sum(x['n_source_nuclei'] for x in count_records)} nuclei across 3 glial types; 17 actual donors; {len(main)} tests")


def make_figure(result: pd.DataFrame, prefix: Path) -> None:
    focus = result[result.signature == "SenMayo"].sort_values("cell_type")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    positions = np.arange(len(focus))
    ax.errorbar(focus.beta, positions,
                xerr=[focus.beta-focus.ci_low, focus.ci_high-focus.beta],
                fmt="o", color="#174f8d", capsize=3)
    ax.axvline(0, color="black", linewidth=1, linestyle="--")
    ax.set_yticks(positions, focus.cell_type.to_numpy())
    ax.set_xlabel("AD − control SenMayo score (donor-level 95% OLS CI)")
    ax.set_title("GSE264648: 17 donors, three glial cell types (age/sex adjusted)")
    fig.tight_layout()
    for ext in ("png", "pdf", "tiff"):
        fig.savefig(prefix.with_suffix("." + ext), dpi=300)
    plt.close(fig)


def make_composition_figure(result: pd.DataFrame, prefix: Path) -> None:
    data = result.sort_values("cell_type")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    positions = np.arange(len(data))
    ax.errorbar(data.beta_log_odds_fraction, positions,
                xerr=[data.beta_log_odds_fraction-data.ci_low, data.ci_high-data.beta_log_odds_fraction],
                fmt="o", color="#9a4c22", capsize=3)
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_yticks(positions, data.cell_type.to_numpy())
    ax.set_xlabel("AD − control log-odds of captured nuclei (95% OLS CI)")
    ax.set_title("GSE264648: captured nuclear cell composition; not histological abundance")
    fig.tight_layout()
    for ext in ("png", "pdf", "tiff"):
        fig.savefig(prefix.with_suffix("." + ext), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    run()
