"""Execute real 84-donor SEA-AD immune/micro-PVM multiregional RNA analysis.

The downloaded June-2026 AnnData is *not* all glial cell types; only its
source-labelled Micro-PVM supertypes are analyzed for expression. The 10
regions share the SAME 84 donors, never 532 independent people. Clinical
outcomes describe cross-sectional neuropathology, not disease progression.
"""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from geroscience.analysis import ROOT, bh_adjust, regress, signature_score, markdown_table
from geroscience.donor_pseudobulk import get_gene_sets
from geroscience.new_cohorts import hc3_inference
from geroscience.sparse_h5ad import decode_h5ad_field, pseudobulk_csr, log_cpm

FILE = ROOT / "data/external/SEAAD_Immune_HIP_MEC_LEC_ITG_MTG_FI_STG_DFC_AnG_V1C_RNAseq_final-nuclei.2026-06-22.h5ad"
CACHE = ROOT / "data/processed/seaad_micro_pseudobulk.npz"
ADNC_MAP = {"Not AD": 0, "Low": 1, "Intermediate": 2, "High": 3}
BRAAK_MAP = {"Braak 0": 0, "Braak I": 1, "Braak II": 2, "Braak III": 3,
             "Braak IV": 4, "Braak V": 5, "Braak VI": 6}
REGION_ORDER = ["HIP", "MEC", "LEC", "ITG", "MTG", "FI", "STG", "DFC", "AnG", "V1C"]


def gene_sets() -> dict[str, set[str]]:
    sets = get_gene_sets().copy()
    file = ROOT / "data/external/SenePy_Universal_human.txt"
    genes = {line.strip() for line in file.read_text().splitlines() if line.strip()}
    if len(genes) < 500:
        raise ValueError("Official source SenePy universal human gene set truncated")
    sets["SenePy_Universal_Human"] = genes
    return sets


def source_obs(group: h5py.Group) -> pd.DataFrame:
    fields = {"donor": "Donor ID", "region": "Brain Region", "supertype": "Supertype",
              "sex": "Sex", "adnc": "Overall AD neuropathological Change",
              "braak": "Braak", "method": "method", "apoe": "APOE Genotype"}
    frame = pd.DataFrame({out: decode_h5ad_field(group, original)
                          for out, original in fields.items()})
    frame["age"] = decode_h5ad_field(group, "Age at Death")
    frame["pmi"] = decode_h5ad_field(group, "PMI")
    frame["rin"] = decode_h5ad_field(group, "RIN")
    frame["reference"] = decode_h5ad_field(group, "Neurotypical reference")
    if not set(frame.apoe) <= {"2/2", "2/3", "2/4", "3/3", "3/4", "4/4"}:
        raise ValueError("Source APOE genotype needs an explicit reviewed mapping")
    frame["apoe_e4_dosage"] = frame.apoe.str.count("4")
    if len(frame) != 240651 or frame.donor.nunique() != 84:
        raise ValueError("SEA-AD atlas size or original donor count changed")
    if set(frame.region) != set(REGION_ORDER) or set(frame.adnc) != set(ADNC_MAP):
        raise ValueError("SEA-AD brain region or original pathology categories changed")
    if frame.reference.any():
        raise ValueError("Do not silently pool neurotypical external reference donors")
    if not set(frame.supertype.str.startswith("Micro-PVM")) <= {True, False}:
        raise ValueError("Invalid source supertype labels")
    for field in ("age", "sex", "adnc", "braak", "apoe"):
        if frame.groupby("donor", observed=True)[field].nunique(dropna=False).max() != 1:
            raise ValueError(f"Contradictory source {field} for a donor")
    return frame


def prepare() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(FILE, "r") as handle:
        obs = source_obs(handle["obs"])
        genes = np.asarray(decode_h5ad_field(handle["var"], "index"), dtype="U128")
        if len(genes) != 36601 or len(np.unique(genes)) != len(genes):
            raise ValueError("Unexpected original SEA-AD reference genes")
        micro = obs.supertype.str.startswith("Micro-PVM").to_numpy()
        if micro.sum() < 200_000:
            raise ValueError("SEA-AD source micro-PVM coverage changed")
        keys = obs.donor.astype(str) + "|" + obs.region.astype(str)
        labels, codes = np.unique(np.asarray(keys[micro].tolist(), dtype="U128"),
                                  return_inverse=True)
        all_codes = np.full(len(obs), -1, dtype=np.int32)
        all_codes[micro] = codes
        if len(labels) < 400:
            raise ValueError("Insufficient distinct genuine donor-region libraries")
        unit = obs.loc[micro].copy()
        unit["unit"] = keys.loc[micro].to_numpy()
        clinical = unit.groupby("unit", sort=True, observed=True).first().reindex(labels)
        clinical["n_nuclei"] = unit.groupby("unit", observed=True).size().reindex(labels)
        clinical["n_supertype_1"] = unit.loc[unit.supertype == "Micro-PVM_1"].groupby("unit").size().reindex(labels).fillna(0).astype(int)
        clinical["adnc_numeric"] = clinical.adnc.map(ADNC_MAP)
        clinical["braak_numeric"] = clinical.braak.map(BRAAK_MAP)
        clinical.index.name = "donor_region_id"
        if clinical.adnc_numeric.isna().any() or clinical.braak_numeric.isna().any():
            raise ValueError("Unsupported original pathology category")
        if not set(clinical.sex) <= {"Male", "Female"}:
            raise ValueError("Unsupported original sex code")
        if CACHE.is_file():
            cache = np.load(CACHE, allow_pickle=False)
            if (np.array_equal(cache["labels"], labels)
                    and np.array_equal(cache["genes"], genes)
                    and int(cache["source_cell_count"]) == len(obs)):
                counts = cache["counts"]
            else:
                raise ValueError("Cached sample/gene identities differ from the original source")
        else:
            counts = pseudobulk_csr(handle["layers/UMIs"], all_codes, len(labels), chunk=1024)
            np.savez_compressed(CACHE, labels=labels, genes=genes, counts=counts,
                                source_cell_count=np.array(len(obs)))
        if counts.shape != (len(labels), len(genes)) or (counts < 0).any():
            raise ValueError("Invalid aggregated source UMI dimensions")
        return obs, clinical, counts, genes


def make_design(meta: pd.DataFrame, predictor: str = "adnc_numeric",
                extra: np.ndarray | None = None) -> np.ndarray:
    exposure = pd.to_numeric(meta[predictor], errors="raise").to_numpy(dtype=float)
    age = pd.to_numeric(meta.age, errors="raise").to_numpy(dtype=float)
    columns = [np.ones(len(meta)), exposure, age-age.mean(),
               (meta.sex == "Male").to_numpy(dtype=float)]
    if extra is not None:
        x = np.asarray(extra, dtype=float)
        if len(x) != len(meta):
            raise ValueError("Incorrect per-donor additional covariate")
        columns.append(x-x.mean())
    X = np.column_stack(columns)
    if (not np.isfinite(X).all() or len(X) <= X.shape[1] + 3
            or np.linalg.matrix_rank(X) != X.shape[1]):
        raise ValueError("Nonidentifiable original donor design")
    return X


def freedman_lane(y: np.ndarray, X: np.ndarray, iterations: int = 999,
                  seed: int = 20261027) -> float:
    """Residual permutation at original DONOR level conditional on nuisance."""
    full = regress(y, X)
    observed = abs(float(full["beta"][0]))
    null_X = np.delete(X, 1, axis=1)
    fit = null_X @ np.linalg.lstsq(null_X, y, rcond=None)[0]
    residual = y - fit
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(iterations):
        contrast = abs(float(regress(fit + residual[rng.permutation(len(y))], X)["beta"][0]))
        extreme += contrast >= observed
    return (extreme + 1) / (iterations + 1)


def stratified_bootstrap(y: np.ndarray, X: np.ndarray, status: np.ndarray,
                         iterations: int = 1000, seed: int = 264648) -> tuple[float, float, int]:
    rng = np.random.default_rng(seed)
    membership = [np.flatnonzero(status == a) for a in np.unique(status)]
    values = []
    for _ in range(iterations):
        indices = np.concatenate([rng.choice(g, len(g), replace=True) for g in membership])
        try:
            values.append(float(regress(y[indices], X[indices])["beta"][0]))
        except ValueError:
            continue
    if len(values) < .9 * iterations:
        raise ValueError("Donor-stratified bootstrap has too many rank-deficient models")
    return (*np.quantile(values, [.025, .975]), len(values))


def run() -> None:
    result_dir, figdir, reports = (ROOT / x for x in ("results", "figures", "reports"))
    for directory in (result_dir, figdir, reports):
        directory.mkdir(exist_ok=True)
    obs, clinical, counts, genes = prepare()
    clinical.reset_index().to_csv(result_dir / "seaad_micro_donor_region_metadata.csv", index=False)
    obs_c = obs.loc[obs.supertype.str.startswith("Micro-PVM")]
    report = pd.DataFrame([{"n_source_nuclei_immune": len(obs),
                            "n_source_micro_PVM_nuclei": len(obs_c),
                            "n_source_donors": obs.donor.nunique(),
                            "n_micro_donor_region_libraries": len(clinical),
                            "n_source_brain_regions": obs.region.nunique(),
                            "n_original_genes": len(genes),
                            "n_neurotypical_reference_nuclei": int(obs.reference.sum()),
                            "unit_of_inference": "one donor per region; shared donors across regions"}])
    report.to_csv(result_dir / "seaad_source_qc.csv", index=False)
    sets = gene_sets()
    genemap = pd.Index(genes.astype(str))
    summaries, donor_score_rows = [], []
    region_data = {}
    for region in REGION_ORDER:
        mask = clinical.region.eq(region).to_numpy()
        meta = clinical.loc[mask]
        if meta.donor.duplicated().any():
            raise ValueError(f"Repeated SEA-AD donor in {region}")
        data = counts[mask]
        valid = (data >= 10).sum(axis=0) >= max(4, round(len(meta) / 10))
        expression = pd.DataFrame(log_cpm(data)[:, valid].T, index=genemap[valid],
                                  columns=meta.index)
        region_data[region] = (meta, data, expression)
        for endpoint in ("adnc_numeric", "braak_numeric"):
            if meta[endpoint].nunique() < 3 or len(meta) < 25:
                continue
            X = make_design(meta, endpoint)
            for signature, geneset in sets.items():
                try:
                    values, coverage = signature_score(expression, geneset)
                except ValueError:
                    continue
                y = values.to_numpy(dtype=float)
                model = regress(y, X)
                robust = hc3_inference(y, X)
                summaries.append({"dataset": "SEA-AD-Multiregion-2026", "region": region,
                                  "outcome": endpoint, "signature": signature,
                                  "n_donors": len(meta), "n_source_nuclei": int(meta.n_nuclei.sum()),
                                  "n_signature_genes": coverage,
                                  "n_annotated_signature_genes": len(geneset),
                                  "beta": float(model["beta"][0]),
                                  "ci_low": float(model["ci_low"][0]),
                                  "ci_high": float(model["ci_high"][0]),
                                  "p": float(model["p"][0]), "p_hc3": float(robust["p_hc3"]),
                                  "design": f"{endpoint} + age + sex",
                                  "biological_unit": "donor within brain region"})
                if endpoint == "adnc_numeric" and signature in {"SenMayo", "Reactome_Innate_Immune"}:
                    donor_score_rows.extend({"donor": donor, "region": region,
                                             "adnc": source.adnc, "braak": source.braak,
                                             "signature": signature, "score": float(val)}
                                            for donor, (_, source), val in zip(meta.donor,
                                                                             meta.iterrows(), y))
    out = pd.DataFrame(summaries)
    expected_tests = 10 * 2 * len(sets)
    if len(out) != expected_tests:
        raise ValueError(f"Expected all {expected_tests} original gene-set tests, got {len(out)}")
    for endpoint in ("adnc_numeric", "braak_numeric"):
        selection = out.outcome == endpoint
        out.loc[selection, "fdr_endpoint_family"] = bh_adjust(out.loc[selection, "p"].to_numpy())
        out.loc[selection, "fdr_hc3_endpoint_family"] = bh_adjust(out.loc[selection, "p_hc3"].to_numpy())
    out.to_csv(result_dir / "seaad_multiregion_signature_associations.csv", index=False)
    scores = pd.DataFrame(donor_score_rows)
    if scores.duplicated(["donor", "region", "signature"]).any():
        raise ValueError("Duplicate donor-region-signature export keys")
    scores.to_csv(result_dir / "seaad_donor_region_signature_scores.csv", index=False)

    # Freeze the 84-donor MTG, age/sex-adjusted SenMayo ADNC contrast as the
    # single designated analysis analysis (NOT a historical preregistration).
    meta, data, expression = region_data["MTG"]
    if meta.donor.nunique() != 84:
        raise ValueError("multiregion analysis designated MTG analysis unexpectedly lost SEA-AD donors")
    y = signature_score(expression, sets["SenMayo"])[0].to_numpy()
    X = make_design(meta)
    primary = out.loc[(out.region == "MTG") & (out.outcome == "adnc_numeric")
                      & (out.signature == "SenMayo")].iloc[0].to_dict()
    bmin, bmax, n_boot = stratified_bootstrap(y, X, meta.adnc_numeric.to_numpy(), 1000)
    primary.update({"p_freedman_lane_999": freedman_lane(y, X),
                    "bootstrap_stratified_low": bmin, "bootstrap_stratified_high": bmax,
                    "bootstrap_valid_replicates": n_boot,
                    "primary_declared_in_code_before_expression_results": True,
                    "historically_preregistered": False})
    pd.DataFrame([primary]).to_csv(result_dir / "seaad_designated_MTG_primary.csv", index=False)
    loo = []
    for omit in range(len(meta)):
        index = np.arange(len(meta)) != omit
        effect = regress(y[index], X[index])
        loo.append({"excluded_donor": str(meta.donor.iloc[omit]),
                    "n_remaining_donors": int(index.sum()),
                    "beta_ADNC": float(effect["beta"][0]), "p": float(effect["p"][0])})
    pd.DataFrame(loo).to_csv(result_dir / "seaad_MTG_donor_leave_one_out.csv", index=False)

    # Confounder sensitivity is secondary: adding an immune program can
    # over-adjust a pathway on the causal route; it is not proof of mediation.
    sensitivity = []
    for label, value in (("primary_age_sex", None),
                         ("innate_immune_score", signature_score(expression,
                                                                    sets["Reactome_Innate_Immune"])[0].to_numpy()),
                         ("APOE_e4_allele_dosage", pd.to_numeric(meta.apoe_e4_dosage, errors="coerce").to_numpy()),
                         ("postmortem_interval", pd.to_numeric(meta.pmi, errors="coerce").to_numpy()),
                         ("rna_integrity_number", pd.to_numeric(meta.rin, errors="coerce").to_numpy())):
        eligible = np.ones(len(meta), dtype=bool) if value is None else np.isfinite(value)
        if eligible.sum() < 45:
            sensitivity.append({"covariate": label, "fit_status": "not_estimable_missing_covariate",
                                "n_donors": int(eligible.sum())})
            continue
        try:
            Xs = make_design(meta.loc[eligible], extra=None if value is None else value[eligible])
            ys = y[eligible]
            fit = regress(ys, Xs)
            hc3 = hc3_inference(ys, Xs)
            sensitivity.append({"covariate": label, "fit_status": "estimated",
                                "n_donors": int(eligible.sum()), "beta_ADNC": float(fit["beta"][0]),
                                "p": float(fit["p"][0]), "p_hc3": float(hc3["p_hc3"])})
        except ValueError:
            sensitivity.append({"covariate": label, "fit_status": "not_identifiable",
                                "n_donors": int(eligible.sum())})
    pd.DataFrame(sensitivity).to_csv(result_dir / "seaad_MTG_primary_covariate_sensitivity.csv",
                                     index=False)

    # Full transcriptome exploratory differential expression: one MTG donor
    # is a single biological unit, never a nucleus; BH is gene-wise in MTG.
    expressed = (data >= 10).sum(axis=0) >= 10
    # edgeR optional Mac/Linux R script consumes genuinely integer UMIs.
    # This input is excluded from release ZIP and regenerated on every run.
    (ROOT / "data/processed").mkdir(parents=True, exist_ok=True)
    if not np.array_equal(data, np.rint(data)):
        raise ValueError("Source RNA UMI pseudobulk counts are unexpectedly fractional")
    pd.DataFrame(data.T.astype(np.int64), index=genemap,
                 columns=meta.donor.to_numpy(dtype=str)).rename_axis("gene").to_csv(
                     ROOT / "data/processed/seaad_MTG_raw_UMIs.tsv.gz",
                     sep="\t", compression="gzip")
    log = log_cpm(data)[:, expressed]
    de = regress(log, X)
    diff = pd.DataFrame({"gene": genemap[expressed].to_numpy(),
                         "beta_ADNC_adjusted_age_sex": de["beta"],
                         "p": de["p"], "se": de["se"],
                         "ci_low": de["ci_low"], "ci_high": de["ci_high"]})
    diff["fdr_MTG_genes"] = bh_adjust(diff.p.to_numpy())
    diff.to_csv(result_dir / "seaad_MTG_gene_differential_expression.csv.gz",
                index=False, compression="gzip")
    concordance = []
    for signature, gene_set in sets.items():
        subset = diff.loc[diff.gene.isin(gene_set)]
        concordance.append({"signature": signature, "source_genes": len(gene_set),
                            "tested_genes": len(subset),
                            "fraction_positive_beta": float((subset.beta_ADNC_adjusted_age_sex > 0).mean()),
                            "median_beta": float(subset.beta_ADNC_adjusted_age_sex.median()),
                            "MTG_gene_FDR_lt_005": int((subset.fdr_MTG_genes < .05).sum())})
    pd.DataFrame(concordance).to_csv(result_dir / "seaad_MTG_gene_set_direction_audit.csv", index=False)

    # Composition of sequenced immune-class nuclei is a QC proxy, NOT brain
    # microglia abundance in tissue; percentages can reflect nuclei capture.
    comp = pd.crosstab([obs.donor, obs.region], obs.supertype).reset_index()
    comp.to_csv(result_dir / "seaad_immune_captured_subtype_counts.csv", index=False)
    # Regional substate fraction regression, with pseudocounts for zeros:
    # reported as source nucleus capture fractions rather than actual tissue.
    subtype_models = []
    subtype_names = [s for s in pd.Index(obs.supertype).unique()
                     if str(s).startswith("Micro-PVM")]
    for region in REGION_ORDER:
        sub = comp.loc[comp.region == region].copy().set_index("donor")
        clinical_reg = clinical.loc[clinical.region == region].set_index("donor").loc[sub.index]
        if sub.index.duplicated().any():
            raise ValueError("Duplicated original donor in source subtype fraction")
        # Denominator is the explicitly source-labelled Micro-PVM lineage;
        # exclude unrelated Monocyte/Lymphocyte classes from this proportion.
        total = sub[subtype_names].sum(axis=1).to_numpy(dtype=float)
        X = make_design(clinical_reg)
        for cell_type in subtype_names:
            numbers = sub[cell_type].to_numpy(dtype=float)
            response = np.log((numbers + .5) / (total-numbers + .5))
            fit = regress(response, X)
            robust = hc3_inference(response, X)
            subtype_models.append({"region": region, "supertype": cell_type,
                                   "n_donors": len(sub), "n_source_nuclei": int(numbers.sum()),
                                   "beta_logit_capture_fraction_per_ADNC_step": float(fit["beta"][0]),
                                   "ci_low": float(fit["ci_low"][0]),
                                   "ci_high": float(fit["ci_high"][0]),
                                   "p": float(fit["p"][0]), "p_hc3": float(robust["p_hc3"]),
                                   "measurement": "fraction of captured Micro-PVM nuclei, not tissue abundance"})
    subtype = pd.DataFrame(subtype_models)
    subtype["fdr_captured_subtype_family"] = bh_adjust(subtype.p.to_numpy())
    subtype["fdr_hc3_captured_subtype_family"] = bh_adjust(subtype.p_hc3.to_numpy())
    subtype.to_csv(result_dir / "seaad_regional_captured_subtype_models.csv", index=False)

    # One focused confirmation-oriented source phenotype contrast, selected
    # *after observing the broader family*; never call it preregistered or
    # separately independent validation. Preserve the overall 60-model q.
    state_name = "Micro-PVM_3-SEAAD"
    mtg_comp = comp.loc[comp.region == "MTG"].set_index("donor")
    mtg_meta = meta.set_index("donor").loc[mtg_comp.index]
    totals = mtg_comp[subtype_names].sum(axis=1).to_numpy(dtype=float)
    numbers = mtg_comp[state_name].to_numpy(dtype=float)
    response = np.log((numbers + .5) / (totals - numbers + .5))
    Xstate = make_design(mtg_meta)
    state = subtype.loc[(subtype.region == "MTG") & (subtype.supertype == state_name)].iloc[0].to_dict()
    lower, upper, valid_draws = stratified_bootstrap(response, Xstate,
                                                      mtg_meta.adnc_numeric.to_numpy(),
                                                      iterations=1000, seed=202611)
    state.update({"p_freedman_lane_999": freedman_lane(response, Xstate, seed=202612),
                  "bootstrap_stratified_low": lower, "bootstrap_stratified_high": upper,
                  "bootstrap_valid_replicates": valid_draws,
                  "selected_posthoc_from_subtype_family": True,
                  "preregistered": False})
    pd.DataFrame([state]).to_csv(result_dir / "seaad_MTG_microPVM3_posthoc_focused.csv",
                                index=False)
    state_loo = []
    for omit in range(len(mtg_meta)):
        valid = np.arange(len(mtg_meta)) != omit
        coef = regress(response[valid], Xstate[valid])
        state_loo.append({"excluded_donor": mtg_meta.index[omit],
                          "n_remaining_donors": int(valid.sum()),
                          "beta_ADNC": float(coef["beta"][0])})
    pd.DataFrame(state_loo).to_csv(result_dir / "seaad_MTG_microPVM3_posthoc_LOO.csv", index=False)
    method = pd.crosstab([obs.donor, obs.region], obs.method).reset_index()
    mtg_method = method.loc[method.region == "MTG"].set_index("donor").loc[mtg_meta.index]
    method_denom = mtg_method.drop(columns="region").sum(axis=1)
    multi_col = "10xMulti"
    multi_frac = (mtg_method.get(multi_col, pd.Series(0, index=mtg_method.index))
                  / method_denom).to_numpy(dtype=float)
    state_sensitivity = []
    for label, extra in (("age_sex_only", None),
                         ("fraction_source_nuclei_multiome", multi_frac),
                         ("APOE_e4_allele_dosage", pd.to_numeric(mtg_meta.apoe_e4_dosage, errors="coerce").to_numpy()),
                         ("postmortem_interval", pd.to_numeric(mtg_meta.pmi, errors="coerce").to_numpy()),
                         ("rna_integrity_number", pd.to_numeric(mtg_meta.rin, errors="coerce").to_numpy())):
        valid = np.ones(len(mtg_meta), dtype=bool) if extra is None else np.isfinite(extra)
        if valid.sum() < 45:
            state_sensitivity.append({"covariate": label, "status": "insufficient_original_donors",
                                      "n_donors": int(valid.sum())})
            continue
        try:
            Xm = make_design(mtg_meta.iloc[np.flatnonzero(valid)],
                             extra=None if extra is None else extra[valid])
            fit = regress(response[valid], Xm)
            hc = hc3_inference(response[valid], Xm)
            state_sensitivity.append({"covariate": label, "status": "estimated",
                                      "n_donors": int(valid.sum()),
                                      "beta_ADNC": float(fit["beta"][0]),
                                      "p": float(fit["p"][0]), "p_hc3": float(hc["p_hc3"])})
        except ValueError:
            state_sensitivity.append({"covariate": label, "status": "not_identifiable",
                                      "n_donors": int(valid.sum())})
    pd.DataFrame(state_sensitivity).to_csv(result_dir / "seaad_MTG_microPVM3_posthoc_sensitivity.csv",
                                             index=False)

    display = subtype.loc[subtype.supertype == state_name].copy()
    display["order"] = display.region.map({region: rank for rank, region in enumerate(REGION_ORDER)})
    display = display.sort_values("order")
    figstate, axstate = plt.subplots(figsize=(9.0, 5.0))
    iy = np.arange(len(display))
    axstate.errorbar(display.beta_logit_capture_fraction_per_ADNC_step, iy,
                     xerr=[display.beta_logit_capture_fraction_per_ADNC_step-display.ci_low,
                           display.ci_high-display.beta_logit_capture_fraction_per_ADNC_step],
                     color="#37767B", fmt="o", capsize=3)
    axstate.axvline(0, linewidth=1, linestyle="--", color="#B24F59")
    axstate.set(yticks=iy,
                yticklabels=[f"{reg}  (n={num})" for reg, num in zip(display.region, display.n_donors)],
                xlabel="ADNC-associated log-odds of captured Micro-PVM_3 fraction (95% OLS CI)",
                title="SEA-AD: source-defined Micro-PVM_3 nuclear substate across overlapping donors")
    axstate.invert_yaxis()
    figstate.tight_layout()
    for ext in ("pdf", "png", "tiff"):
        figstate.savefig(figdir / f"Fig14_SEAAD_MicroPVM3_captured_state.{ext}",
                         dpi=250 if ext != "pdf" else None)
    plt.close(figstate)
    df = out.loc[(out.outcome == "adnc_numeric") & (out.signature == "SenMayo")].copy()
    df["order"] = df.region.map({reg: j for j, reg in enumerate(REGION_ORDER)})
    df = df.sort_values("order")
    fig, ax = plt.subplots(figsize=(8.9, 5.0))
    yy = np.arange(len(df))
    ax.errorbar(df.beta, yy, xerr=[df.beta-df.ci_low, df.ci_high-df.beta],
                fmt="o", color="#246A77", ecolor="#7EA8B0", capsize=3)
    ax.axvline(0, color="#B23A48", linestyle="--", linewidth=1)
    ax.set(yticks=yy, yticklabels=[f"{r}  (n={n})" for r, n in zip(df.region, df.n_donors)],
           xlabel="Age/sex-adjusted SenMayo score per ADNC category step (95% OLS CI)",
           title="SEA-AD: immune Micro-PVM nuclei, 84 donors over 10 overlapping regions")
    ax.invert_yaxis()
    fig.tight_layout()
    for suffix in ("png", "pdf", "tiff"):
        fig.savefig(ROOT / "figures" / f"Fig12_SEAAD_micro_multiregion.{suffix}",
                    dpi=250 if suffix != "pdf" else None)
    plt.close(fig)
    sig_q = int((out.fdr_endpoint_family < .05).sum())
    (reports / "seaad_execution.md").write_text(
        "# multiregion analysis: executed June-2026 SEA-AD immune-enriched micro-PVM RNA\n\n"
        "The single original `.h5ad` includes 240,651 immune-enriched nuclei, "
        f"{len(obs_c):,} original Micro-PVM-labelled nuclei, 36,601 genes, "
        f"84 original donors and {len(clinical)} donor-region profiles. Original gene UMI "
        "counts from `layers/UMIs`, **not pre-normalized `X`**, were summed "
        "over authentic donor×region biological units. Supertype designations Micro-PVM "
        "include perivascular macrophage possibilities; do not equate to purified microglia.\n\n"
        "## Primary (code-declared, not prospectively preregistered)\n\n"
        f"MTG SenMayo beta={primary['beta']:.4f}; p={primary['p']:.4g}; "
        f"HC3 p={primary['p_hc3']:.4g}; Freedman–Lane donor permutation "
        f"p={primary['p_freedman_lane_999']:.4g}; donor-stratified "
        f"bootstrap 95% interval [{bmin:.4f}, {bmax:.4f}]; n=84.\n\n"
        f"The total exploratory association family contains {len(out)} tests "
        f"(two distinct endpoint-specific {len(sets)*10}-test BH families); {sig_q} q<0.05.\n\n"
        "Multiple regions represent the **same** donors, not external independent validation. "
        "ADNC/Braak are correlated cross-sectional pathologies, not incidence. "
        "RNA signature scores do not demonstrate SA-beta-gal or p16 protein senescence. "
        "The nuclear capture subtype counts are not stereological tissue abundance. "
        f"Regional captured-subtype models: {len(subtype)} tests, "
        f"{int((subtype.fdr_captured_subtype_family < .05).sum())} q<0.05. "
        f"Post-hoc Micro-PVM_3 MTG source fraction beta={state['beta_logit_capture_fraction_per_ADNC_step']:.4f}, "
        f"p={state['p']:.4g}, HC3 p={state['p_hc3']:.4g}, "
        f"full subtype family q={state['fdr_captured_subtype_family']:.4g}, "
        f"stratified bootstrap 95% [{lower:.4f}, {upper:.4f}]. "
        "The focused test was identified after the exploratory screen; "
        "other brain regions share donors and are not independent replication. "
        "Immune-score/PMI/RIN covariate analyses are explicitly secondary "
        "and adjusted innate immunity could lie on the causal pathway. "
        "The MTG transcriptome-wide FDR table is exploratory; no causal inference.\n\n"
        + markdown_table(pd.DataFrame([primary])[["region", "n_donors", "beta", "p", "p_hc3", "p_freedman_lane_999"]])
    )
    print(f"SEAAD multiregion analysis DONE: {len(obs):,} nuclei / 84 donors / {len(clinical)} region profiles; "
          f"primary beta={primary['beta']:.4f}, p={primary['p']:.4g}; "
          f"{sig_q}/{len(out)} exploratory q<0.05")


if __name__ == "__main__":
    run()
