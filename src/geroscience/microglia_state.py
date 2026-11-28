"""SEA-AD within-donor Micro-PVM_3 specificity and technical sensitivity.

Source-labelled M3 versus other source-labelled Micro-PVM are aggregated
into original integer UMIs by donor/brain region, not by nucleus as a replicate.
All source-derived marker genes are discovery markers, not senescence proof.
"""
from __future__ import annotations

import json
import warnings

import h5py
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from geroscience.analysis import ROOT, bh_adjust, signature_score
from geroscience.donor_pseudobulk import get_gene_sets
from geroscience.seaad_multiregion import FILE, REGION_ORDER, prepare, gene_sets
from geroscience.sparse_h5ad import decode_h5ad_field, pseudobulk_csr, log_cpm
from geroscience.pathology_associations import joined_data, add_mundlak

STATE = "Micro-PVM_3-SEAAD"
CACHE = ROOT / "data/processed/M3_vs_other_integer_pseudobulk.npz"
DAM_PROXY = {"TREM2", "APOE", "TYROBP", "LPL", "CST7", "SPP1", "CTSD",
             "ITGAX", "AXL", "CLEC7A", "CD68", "CD9", "GPNMB", "LGALS3",
             "C1QA", "C1QB", "C1QC", "FTL", "FTH1"}


def paired_source_counts(obs: pd.DataFrame, genes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    micro = obs.supertype.str.startswith("Micro-PVM").to_numpy()
    kind = np.where(obs.supertype.to_numpy() == STATE, "M3", "Other")
    keys = (obs.donor.astype(str) + "|" + obs.region.astype(str) + "|" + kind).to_numpy(dtype=str)
    labels, codes = np.unique(keys[micro], return_inverse=True)
    if CACHE.is_file():
        cache = np.load(CACHE, allow_pickle=False)
        if not np.array_equal(cache["labels"], labels) or not np.array_equal(cache["genes"], genes):
            raise ValueError("Cached original M3 counts mismatch source identifiers")
        return cache["counts"], labels
    all_codes = np.full(len(obs), -1, dtype=np.int32)
    all_codes[micro] = codes
    with h5py.File(FILE, "r") as file:
        out = pseudobulk_csr(file["layers/UMIs"], all_codes, len(labels), chunk=1024)
    if np.any(np.abs(out - np.rint(out)) > 1e-7):
        raise ValueError("Source M3 pseudobulk counts are not integer UMIs")
    CACHE.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(CACHE, labels=labels, genes=genes, counts=out.astype(np.int64))
    return out, labels


def paired_meta(obs: pd.DataFrame) -> pd.DataFrame:
    original = obs.loc[obs.supertype.str.startswith("Micro-PVM")].copy()
    original["state_class"] = np.where(original.supertype == STATE, "M3", "Other")
    original["unit"] = original.donor.astype(str) + "|" + original.region.astype(str)
    for name, source in [("mitochondrial_fraction", "Fraction mitochondrial UMIs"),
                         ("genes_detected", "Genes detected"),
                         ("n_umi", "Number of UMIs"),
                         ("doublet_score", "Doublet score")]:
        with h5py.File(FILE, "r") as file:
            source_array = decode_h5ad_field(file["obs"], source)
        original[name] = pd.to_numeric(source_array[original.index.to_numpy()], errors="coerce")
    group = original.groupby(["unit", "state_class"], observed=True)
    summary = group.agg(
        n_nuclei=("unit", "size"),
        median_mito_fraction=("mitochondrial_fraction", "median"),
        median_genes_detected=("genes_detected", "median"),
        median_umi=("n_umi", "median"),
        median_doublet_score=("doublet_score", "median"),
        frac_nuclei_mito_gt_5pct=("mitochondrial_fraction", lambda v: (v > .05).mean()),
    ).reset_index()
    return summary


def select_pairs(counts: np.ndarray, labels: np.ndarray, region: str | None = None,
                 min_m3: int = 20, min_other: int = 30) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pointers = {label: idx for idx, label in enumerate(labels)}
    candidates = sorted({"|".join(label.split("|")[:2]) for label in labels})
    use = []
    for donor_region in candidates:
        if region is not None and donor_region.split("|")[-1] != region:
            continue
        m3 = pointers.get(donor_region + "|M3")
        other = pointers.get(donor_region + "|Other")
        if (m3 is not None and other is not None and
            counts[m3].sum() > 0 and counts[other].sum() > 0):
            use.append((donor_region, m3, other))
    if not use:
        raise ValueError("No original source paired Micro-PVM groups")
    m3_ix = np.array([b for _, b, _ in use], dtype=int)
    other_ix = np.array([c for _, _, c in use], dtype=int)
    # Actual n nuclei checks are performed on original captured count table.
    return np.array([a for a, _, _ in use]), m3_ix, other_ix


def marker_discovery(counts: np.ndarray, labels: np.ndarray, genes: np.ndarray,
                     captured: pd.DataFrame) -> pd.DataFrame:
    names, mi, oi = select_pairs(counts, labels, "MTG")
    keep_units = set(captured.loc[(captured.region == "MTG") &
                                  (captured[STATE] >= 20) &
                                  (captured.n_nuclei - captured[STATE] >= 30),
                                  "donor"].astype(str) + "|MTG")
    choice = np.asarray([unit in keep_units for unit in names])
    names, mi, oi = names[choice], mi[choice], oi[choice]
    if len(names) < 35:
        raise ValueError("Too few source MTG M3 donor-paired libraries for state markers")
    mi_count, other_count = counts[mi], counts[oi]
    eligible = ((mi_count >= 4).sum(axis=0) >= len(mi) // 3) & (
        (other_count >= 4).sum(axis=0) >= len(mi) // 3)
    delta = log_cpm(mi_count)[:, eligible] - log_cpm(other_count)[:, eligible]
    mean = delta.mean(axis=0)
    se = stats.sem(delta, axis=0)
    with np.errstate(invalid="ignore"):
        p = stats.ttest_1samp(delta, 0, axis=0).pvalue
    p = np.where(np.isfinite(p), p, 1)
    marker = pd.DataFrame({"gene": genes[eligible], "n_paired_donors": len(names),
                           "log2fold_M3_vs_other": mean, "se": se, "p": p,
                           "q_fdr": bh_adjust(p)})
    marker.sort_values("p").to_csv(ROOT / "results/seaad_M3_state_markers.csv", index=False)
    return marker


def run() -> None:
    directory = ROOT / "results"
    directory.mkdir(exist_ok=True)
    obs, clinical, source_counts, genes = prepare()
    raw, labels = paired_source_counts(obs, genes)
    if not np.array_equal(raw, np.rint(raw)):
        raise ValueError("Paired subtype raw count integers have changed")
    captured = pd.read_csv(ROOT / "results/seaad_immune_captured_subtype_counts.csv")
    captured["n_nuclei"] = captured.filter(regex="^Micro-PVM").sum(axis=1)
    markers = marker_discovery(raw, labels, genes, captured)

    # Genuine matched M3/Other MTG UMI design for edgeR quasi-likelihood:
    # donor fixed effects prevent false cell-level independence.
    original, m3_index, other_index = select_pairs(raw, labels, "MTG")
    eligible = set(captured.loc[(captured.region == "MTG") &
                                (captured[STATE] >= 20) &
                                (captured.n_nuclei - captured[STATE] >= 30),
                                "donor"].astype(str) + "|MTG")
    keep_mtg = np.asarray([unit in eligible for unit in original])
    original, m3_index, other_index = (x[keep_mtg] for x in
                                       (original, m3_index, other_index))
    all_index = np.concatenate([m3_index, other_index])
    edge_names = [f"sample_{i:03d}" for i in range(len(all_index))]
    pd.DataFrame(raw[all_index].T.astype(np.int64), index=genes,
                 columns=edge_names).rename_axis("gene").to_csv(
        ROOT / "data/processed/seaad_MTG_M3_other_raw_UMIs.tsv.gz",
        sep="\t", compression="gzip")
    pd.DataFrame({"sample_id": edge_names,
                  "donor": [u.split("|")[0] for u in original] * 2,
                  "state_class": ["M3"] * len(original) + ["Other"] * len(original),
                  "region": "MTG"}).to_csv(
        ROOT / "results/seaad_MTG_M3_other_design.csv", index=False)

    # Per-nucleus source QC comes directly from the original AnnData obs,
    # unlike ambient RNA removal (which requires empty droplet libraries).
    quality = paired_meta(obs)
    quality.to_csv(directory / "seaad_M3_nucleus_QC_by_donor_region.csv", index=False)
    source_m3 = quality.loc[quality.state_class == "M3", ["unit", "n_nuclei",
                "median_mito_fraction", "median_genes_detected", "median_umi",
                "median_doublet_score"]].rename(columns={
        "n_nuclei": "m3_captured_nuclei", "median_mito_fraction": "m3_mito",
        "median_genes_detected": "m3_genes", "median_umi": "m3_umi",
        "median_doublet_score": "m3_doublet"})
    available = pd.read_csv(directory / "regional_model_observations.csv.gz")
    valid = available.merge(source_m3, left_on="donor_region_id", right_on="unit",
                            how="left", validate="one_to_one")
    valid = valid.loc[valid.m3_captured_nuclei >= 20].copy()
    for var in ("m3_mito", "m3_genes", "m3_umi", "m3_doublet"):
        valid[var] = pd.to_numeric(valid[var], errors="coerce")
    qc_models = []
    main = "microPVM3_logit ~ tau_within + tau_between + amyloid_within + amyloid_between + C(region) + age + C(sex)"
    for label, extension in [
        ("unadjusted_for_source_qc", ""),
        ("mitochondrial_fraction", " + m3_mito"),
        ("nucleus_genes_and_umi", " + np.log1p(m3_genes) + np.log1p(m3_umi)"),
        ("doublet_score", " + m3_doublet"),
    ]:
        fields = ["m3_mito"] if "mitochondrial" in label else (
            ["m3_genes", "m3_umi"] if "genes_and_umi" in label else (
            ["m3_doublet"] if "doublet" in label else []))
        subset = valid.dropna(subset=fields)
        if subset.donor.nunique() < 40:
            qc_models.append({"model": label, "status": "insufficient_original_donors"})
            continue
        fit = smf.gee(main + extension, groups="donor", data=subset,
                      cov_struct=sm.cov_struct.Exchangeable(),
                      family=sm.families.Gaussian()).fit()
        for term in ("tau_within", "amyloid_within"):
            low, high = fit.conf_int().loc[term]
            qc_models.append({"model": label, "term": term,
                              "n_donors": subset.donor.nunique(),
                              "n_donor_regions": len(subset),
                              "beta": fit.params[term], "ci_low": low, "ci_high": high,
                              "p": fit.pvalues[term], "status": "estimated"})
    pd.DataFrame(qc_models).to_csv(directory / "seaad_M3_technical_QC_sensitivity.csv", index=False)

    # Compare original source M3 to co-located other Micro-PVM for all
    # independently curated senescence/inflammatory signatures. Threshold
    # >=20 M3 nuclei and >=30 others is documented and applied before testing.
    names, mi, oi = select_pairs(raw, labels)
    selected = set(captured.loc[(captured[STATE] >= 20) &
                                (captured.n_nuclei - captured[STATE] >= 30),
                                "donor"].astype(str) + "|" +
                                captured.loc[(captured[STATE] >= 20) &
                                             (captured.n_nuclei - captured[STATE] >= 30),
                                             "region"].astype(str))
    pick = np.asarray([key in selected for key in names])
    names, mi, oi = names[pick], mi[pick], oi[pick]
    if len(names) < 150:
        raise ValueError("Insufficient authentic M3/other paired donor-region profiles")
    focus = get_gene_sets()
    focus["DAM_activation_candidate_19_genes"] = DAM_PROXY
    # Expression z-scored on the pooled panel, so M3 - Other scores use a
    # common feature-level scale, not two incompatible normalizations.
    joint = np.vstack([raw[mi], raw[oi]])
    keep = ((joint >= 5).sum(axis=0) >= len(joint) // 7)
    subset = pd.DataFrame(log_cpm(joint)[:, keep].T, index=genes[keep],
                          columns=[f"M3_{i}" for i in range(len(names))] +
                                  [f"OTHER_{i}" for i in range(len(names))])
    all_scores = []
    for setname, setgenes in focus.items():
        try:
            y, covered = signature_score(subset, setgenes)
        except ValueError:
            continue
        delta = y.to_numpy()[:len(names)] - y.to_numpy()[len(names):]
        all_scores.extend({"unit": name, "signature": setname,
                           "m3_minus_other_zscore": float(effect),
                           "n_source_signature_genes": len(setgenes), "n_covered": covered}
                          for name, effect in zip(names, delta))
    scores = pd.DataFrame(all_scores)
    if scores.empty:
        raise ValueError("Cannot calculate authentic source M3 signature differences")
    scores["donor"] = scores.unit.str.split("|", regex=False).str[0]
    scores["region"] = scores.unit.str.split("|", regex=False).str[1]
    scores.to_csv(directory / "M3_vs_other_paired_senescence_signatures.csv", index=False)
    for_mtg = scores.loc[scores.region == "MTG"].copy()
    results = []
    for signature, frame in for_mtg.groupby("signature", observed=True):
        difference = frame.m3_minus_other_zscore.to_numpy()
        if len(difference) < 35:
            continue
        estimate = stats.ttest_1samp(difference, 0)
        wilcox = stats.wilcoxon(difference)
        results.append({"signature": signature, "n_independent_MTG_donors": len(difference),
                        "mean_M3_minus_other": float(np.mean(difference)),
                        "median_M3_minus_other": float(np.median(difference)),
                        "p_paired_t": estimate.pvalue, "p_wilcoxon": wilcox.pvalue})
    table = pd.DataFrame(results)
    table["q_wilcoxon_signature_family"] = bh_adjust(table.p_wilcoxon.to_numpy())
    table.to_csv(directory / "MTG_M3_specificity_donor_paired_tests.csv", index=False)

    # Orthogonality: does disease-related M3-specific SenMayo remain when
    # conditioning on an independently declared DAM/immune activation proxy?
    orthogonal = for_mtg.pivot(index="donor", columns="signature", values="m3_minus_other_zscore")
    metadata = clinical.loc[clinical.region == "MTG"].set_index("donor")
    orthogonal = orthogonal.join(metadata[["adnc_numeric", "age", "sex"]], how="inner")
    rhs = ("adnc_numeric + age + C(sex) + Q('DAM_activation_candidate_19_genes')")
    row = {}
    try:
        fit = smf.ols("SenMayo ~ " + rhs, data=orthogonal).fit(cov_type="HC3")
        low, high = fit.conf_int().loc["adnc_numeric"]
        row = {"n_original_donors": int(fit.nobs), "beta_ADNC": fit.params["adnc_numeric"],
               "ci_low": low, "ci_high": high, "p_hc3_ADNC_conditioned_on_DAM": fit.pvalues["adnc_numeric"],
               "status": "exploratory_association_not_causal_mediation"}
    except (ValueError, KeyError, np.linalg.LinAlgError) as error:
        row = {"status": "non_estimable", "reason": str(error)}
    pd.DataFrame([row]).to_csv(directory / "MTG_senescence_after_DAM_adjustment.csv", index=False)
    qc = {"n_source_micro_nuclei": int(obs.supertype.str.startswith("Micro-PVM").sum()),
          "n_paired_donor_region": int(len(names)),
          "n_paired_MTG_donors": int(markers.n_paired_donors.iloc[0]),
          "n_marker_genes_fdr_lt_0_05": int((markers.q_fdr < .05).sum()),
          "n_mito_genes_fdr_lt_0_05": int((markers.loc[markers.gene.str.startswith("MT-"), "q_fdr"] < .05).sum()),
          "ambient_RNA_decontamination": "NOT PERFORMED: empty droplet counts unavailable",
          "source_doublet_mito_QC": "assessed from published per-nucleus source fields",
          "source_taxonomy": "Micro-PVM includes potential perivascular macrophages"}
    (directory / "source_state_QC.json").write_text(json.dumps(qc, indent=2) + "\n")
    (ROOT / "reports/microglial_senescence_specificity.md").write_text(
        "# Original donor-paired Micro-PVM_3 versus other immune Micro-PVM\n\n"
        f"{len(names)} donor/region paired groups passed >=20 M3 and >=30 other "
        "captured nuclei. MTG is the one-donor/one-region primary specificity "
        "family; seven canonical senescence/immune sets and a 19-gene DAM "
        "proxy are reported with FDR. The 19 candidate DAM genes are literature-"
        "motivated, NOT a validated fixed DAM predictor. SenMayo residual "
        "association after DAM adjustment is exploratory, not proof of "
        "p16/p21-mediated irreversible cell-cycle arrest. Original mitochondrial "
        "fractions, UMIs, genes and doublet scores were evaluated using "
        "published cell-level QC. Ambient RNA removal is **not** performed "
        "without empty droplets. We do not claim spatial single-cell co-staining.\n")
    print(f"source-discovery analysis state: {len(names)} paired donor-region profiles; "
          f"{len(markers)} tested MTG genes, {(markers.q_fdr < .05).sum()} subtype marker q<.05")


if __name__ == "__main__":
    run()
