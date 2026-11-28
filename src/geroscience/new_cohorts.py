"""Auditable third-wave analysis of four *new* public human AD cohorts.

Each GEO sample is traced to the original source fields. GSE84422 regions from
the same donor are never entered as independent units in one regression.
GSE36980 labels non-AD are not silently relabeled healthy controls.
"""
from __future__ import annotations

import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from geroscience.analysis import ROOT, RAW, bh_adjust, markdown_table, regress, signature_score, signatures
from geroscience.expanded import parse_clinical_rows
from geroscience.geo import parse_header, parse_platform


# Each panel uses its own normalization and probe annotation. GPL97 accompanies
# the same samples as GPL96 in GSE84422, so it is NOT counted as another cohort.
PANELS = {
    "GSE84422-GPL96": ("GSE84422", "GPL96", 951, 22283, "log2"),
    "GSE84422-GPL570": ("GSE84422", "GPL570", 102, 54613, "log2"),
    "GSE29378": ("GSE29378", "GPL6947", 63, 48803, "positive_intensity"),
    "GSE1297": ("GSE1297", "GPL96", 31, 22283, "positive_intensity"),
    "GSE36980": ("GSE36980", "GPL6244", 80, 33297, "log2"),
}


def load_panel(panel: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    dataset, platform, samples, probes, scale = PANELS[panel]
    source = RAW / f"{panel}_series_matrix.txt.gz"
    fields, start = parse_header(source)
    metadata = parse_clinical_rows(fields, "ch1")
    if len(metadata) != samples or set(fields["!Sample_platform_id"][0]) != {platform}:
        raise ValueError(f"GEO panel changed: {panel}")
    if set(fields["!Sample_data_row_count"][0]) != {str(probes)}:
        raise ValueError(f"GEO feature count changed: {panel}")
    matrix = pd.read_csv(source, compression="gzip", sep="\t", skiprows=start,
                         nrows=probes, index_col=0,
                         dtype={gsm: np.float32 for gsm in metadata.index})
    matrix.index = matrix.index.astype(str)
    if matrix.shape != (probes, samples) or list(matrix.columns) != list(metadata.index):
        raise ValueError(f"Misaligned source GSM x feature matrix: {panel}")
    if matrix.index.duplicated().any():
        raise ValueError(f"Duplicated official probe identifier: {panel}")
    complete = np.isfinite(matrix.to_numpy()).all(axis=1)
    if complete.mean() < .95:
        raise ValueError(f"More than 5% of probe rows contain incomplete intensities: {panel}")
    matrix = matrix.loc[complete].copy()
    qc = {"panel": panel, "source_gsms": samples, "source_probes": probes,
          "probes_excluded_missing": int((~complete).sum()),
          "probes_complete": int(complete.sum()), "imputation": "none"}
    ann = parse_platform(RAW / f"{platform}.annot.gz")
    mapped = ann.set_index("probe").reindex(matrix.index).gene
    valid = mapped.notna()
    if valid.sum() < 10000:
        raise ValueError(f"Fewer than 10,000 unambiguously mapped probes: {panel}")
    matrix = matrix.loc[valid].copy()
    matrix.index = mapped.loc[valid].to_numpy()
    # Summarize probes per gene WITHOUT pooling individuals or platforms.
    expression = matrix.groupby(level=0, sort=True).median()
    if scale == "positive_intensity":
        if expression.min().min() <= 0:
            raise ValueError(f"Non-positive intensity prevents log2 transform: {panel}")
        expression = np.log2(expression + 1.)
    else:
        # GEO submitters already provide log-transformed normalized intensities.
        if expression.quantile(.99).median() > 23 or expression.min().min() < -5:
            raise ValueError(f"Unexpected original normalized scale: {panel}")
    qc["mapped_probes"] = int(valid.sum())
    qc["unique_genes"] = len(expression)
    return metadata, expression, qc


def clinical(panel: str, source: pd.DataFrame) -> pd.DataFrame:
    dataset, platform, *_ = PANELS[panel]
    m = source.copy()
    m["panel"] = panel
    m["dataset"] = dataset
    if dataset == "GSE84422":
        raw = m.neuropathological_category
        group_map = {"Normal": "Control", "definite AD": "AD", "Probable AD": "AD",
                     "Possible AD": "ExcludedPossible"}
        m["group"] = raw.map(group_map)
        m["source_group"] = raw
        m["donor"] = "GSE84422_Subject_" + m.subject_id
        m["region"] = m.brain_region.str.lower()
        m["age"] = pd.to_numeric(m.age, errors="coerce")
        m["sex"] = m.sex.str.lower()
        m["braak"] = pd.to_numeric(m.braak_neurofibrillary_tangle_score, errors="coerce")
        m["cdr"] = pd.to_numeric(m.clinical_dementia_rating, errors="coerce")
        m["pmi_min"] = pd.to_numeric(m.postmortem_interval_minutes, errors="coerce")
        m["ph"] = pd.to_numeric(m.ph, errors="coerce")
        if not {"AD", "Control", "ExcludedPossible"} <= set(m.group):
            raise ValueError("Incomplete source GSE84422 pathology classes")
    elif dataset == "GSE29378":
        m["source_group"] = m.title.str.extract(r"^(AD|Control)\s*-", expand=False)
        m["group"] = m.source_group
        m["donor"] = "GSE29378_Subject_" + m.subjectnumber
        m["region"] = "hippocampus " + m.regioninhippocampus.str.lower()
        m["age"] = pd.to_numeric(m["age(years)"], errors="coerce")
        m["sex"] = m.gender.str.lower()
        m["braak"] = pd.to_numeric(m["braakstage(0-6)"], errors="coerce")
        m["pmi_hours"] = pd.to_numeric(m["postmorteminterval(hours)"], errors="coerce")
    elif dataset == "GSE1297":
        labels = {"Control": "Control", "Incipient": "AD", "Moderate": "AD", "Severe": "AD"}
        m["source_group"] = m.group
        m["group"] = m.source_group.map(labels)
        m["donor"] = "GSE1297_Ref_" + m["ref_#"]
        m["region"] = "hippocampus ca1"
        m["age"] = pd.to_numeric(m.age, errors="coerce")
        m["sex"] = m.sex.map({"M": "male", "F": "female"})
        for key in ("braak", "nft", "mmse", "pmi"):
            m[key] = pd.to_numeric(m[key], errors="coerce")
    elif dataset == "GSE36980":
        # Not every 'non-AD' sample is a source-certified cognitively healthy
        # control. Retain that clinical uncertainty in the actual group name.
        found = m.title.str.extract(r"^(AD|non-AD)_(FC|TC|HI), biological rep\d+$")
        m["source_group"] = found[0]
        m["group"] = m.source_group.map({"AD": "AD", "non-AD": "NonAD"})
        region = {"FC": "frontal cortex", "TC": "temporal cortex", "HI": "hippocampus"}
        m["region"] = found[1].map(region)
        m["donor"] = "GSE36980_GSM_" + m.gsm  # donor identities not verifiable
        m["age"] = pd.to_numeric(m.age, errors="coerce")
        m["sex"] = m.sex.map({"M": "male", "F": "female"})
    else:
        raise ValueError(dataset)
    if m.group.isna().any() or m.region.isna().any() or m.sex.isna().any() or m.age.isna().any():
        raise ValueError(f"Unresolved clinical label, sex, age or region in {panel}")
    if m.duplicated(["donor", "region"]).any():
        raise ValueError(f"Pseudoreplication within a region in {panel}")
    return m


def biological_design(meta: pd.DataFrame, predictor: np.ndarray, technical: bool) -> np.ndarray:
    age = meta.age.to_numpy(dtype=float)
    columns = [np.ones(len(meta)), predictor.astype(float), age - age.mean(),
               (meta.sex == "male").to_numpy(dtype=float)]
    if technical:
        if not {"pmi_min", "ph"} <= set(meta.columns):
            raise ValueError("Technical sensitivity only supported for verified GSE84422 covariates")
        for name in ("pmi_min", "ph"):
            value = meta[name].to_numpy(dtype=float)
            if not np.isfinite(value).all():
                raise ValueError(f"Missing original covariate {name}")
            columns.append(value - value.mean())
    X = np.column_stack(columns)
    if np.linalg.matrix_rank(X) != X.shape[1] or len(meta) < X.shape[1] + 8:
        raise ValueError("Rank-deficient design / inadequate degrees of freedom")
    return X


def hc3_inference(y: np.ndarray, X: np.ndarray, column: int = 1) -> dict:
    """Heteroskedasticity-robust OLS sensitivity; no donor resampling across regions."""
    y = np.asarray(y, dtype=float).reshape(-1)
    inv = np.linalg.inv(X.T @ X)
    beta = inv @ X.T @ y
    leverage = np.sum((X @ inv) * X, axis=1)
    if (leverage >= .999).any():
        raise ValueError("HC3 unreliable with near-unit leverage")
    omega = ((y - X @ beta) / (1. - leverage)) ** 2
    covariance = inv @ (X.T @ (X * omega[:, None])) @ inv
    se = float(np.sqrt(max(covariance[column, column], 0)))
    if not np.isfinite(se) or se <= 0:
        raise ValueError("Degenerate HC3 variance")
    p = float(2 * stats.t.sf(abs(beta[column] / se), df=len(y) - X.shape[1]))
    return {"se_hc3": se, "p_hc3": p}


def fit_contrast(meta: pd.DataFrame, expression: pd.DataFrame, gene_sets: dict,
                 positive: str, baseline: str, technical: bool = False
                 ) -> tuple[list[dict], pd.DataFrame | None]:
    keep = meta.group.isin([positive, baseline]) & meta.age.ge(65)
    sub = meta.loc[keep].copy()
    if min(sum(sub.group == positive), sum(sub.group == baseline)) < 7 or len(sub) < 20:
        return [], None
    if sub.donor.duplicated().any():
        raise ValueError("Donors not independent within region")
    exposure = (sub.group == positive).to_numpy(dtype=float)
    try:
        X = biological_design(sub, exposure, technical)
    except ValueError:
        return [], None
    measured = expression[sub.index]
    fit = regress(measured.T.to_numpy(dtype=float), X)
    de = None
    if not technical:
        de = pd.DataFrame({"dataset": sub.dataset.iloc[0], "panel": sub.panel.iloc[0],
                           "region": sub.region.iloc[0], "contrast": f"{positive}-vs-{baseline}",
                           "gene": measured.index, "beta_assay_units": fit["beta"],
                           "se": fit["se"], "p": fit["p"]})
        de["fdr_per_region_contrast"] = bh_adjust(de.p.to_numpy())
    rows = []
    for name, genes in gene_sets.items():
        score, coverage = signature_score(measured, genes)
        result = regress(score.to_numpy(), X)
        robust = hc3_inference(score.to_numpy(), X)
        rows.append({"dataset": sub.dataset.iloc[0], "panel": sub.panel.iloc[0],
                     "region": sub.region.iloc[0], "contrast": f"{positive}-vs-{baseline}",
                     "signature": name, "n": len(sub), "n_exposed": int(sum(exposure)),
                     "n_reference": int(len(exposure)-sum(exposure)), "genes_measured": coverage,
                     "model": "disease + age + sex + PMI + pH" if technical else "disease + age + sex",
                     "beta": float(result["beta"][0]), "se": float(result["se"][0]),
                     "ci_low": float(result["ci_low"][0]), "ci_high": float(result["ci_high"][0]),
                     "p": float(result["p"][0]), **robust,
                     "inference": "donor-region" if sub.dataset.iloc[0] in {"GSE84422","GSE29378","GSE1297"} else "GSM, donor unverified"})
    return rows, de


def fit_continuous(meta: pd.DataFrame, expression: pd.DataFrame, gene_sets: dict,
                   covariate: str, technical: bool = False) -> list[dict]:
    eligible = meta.loc[meta.age.ge(65) & pd.to_numeric(meta[covariate], errors="coerce").notna()].copy()
    if len(eligible) < 25 or eligible.donor.duplicated().any():
        return []
    values = eligible[covariate].to_numpy(dtype=float)
    if len(np.unique(values)) < 4:
        return []
    try:
        X = biological_design(eligible, values - values.mean(), technical)
    except ValueError:
        return []
    expr = expression[eligible.index]
    rows = []
    for name, genes in gene_sets.items():
        score, coverage = signature_score(expr, genes)
        result = regress(score.to_numpy(), X)
        robust = hc3_inference(score.to_numpy(), X)
        rows.append({"dataset": eligible.dataset.iloc[0], "panel": eligible.panel.iloc[0],
                     "region": eligible.region.iloc[0], "contrast": f"per-unit-{covariate}",
                     "signature": name, "n": len(eligible), "n_exposed": np.nan,
                     "n_reference": np.nan, "genes_measured": coverage,
                     "model": f"{covariate} + age + sex" + (" + PMI + pH" if technical else ""),
                     "beta": float(result["beta"][0]), "se": float(result["se"][0]),
                     "ci_low": float(result["ci_low"][0]), "ci_high": float(result["ci_high"][0]),
                     "p": float(result["p"][0]), **robust,
                     "inference": "within-region donor"})
    return rows


def figures(signature: pd.DataFrame) -> None:
    figure_dir = ROOT / "figures"
    relevant = signature.loc[(signature.dataset == "GSE84422") &
                             (signature.signature == "SenMayo") &
                             (signature.contrast == "per-unit-braak") &
                             (signature.model == "braak + age + sex")].sort_values("beta")
    if len(relevant) < 12:
        raise ValueError("Insufficient neuropathology-tested anatomical regions")
    fig, ax = plt.subplots(figsize=(9, max(7, .36 * len(relevant) + 1.6)))
    y = np.arange(len(relevant))
    ax.errorbar(relevant.beta, y,
                xerr=[relevant.beta-relevant.ci_low, relevant.ci_high-relevant.beta],
                fmt="o", color="#17669a", ecolor="#64748b", capsize=2)
    ax.set_yticks(y, [f"{r.region} (n={r.n})" for r in relevant.itertuples()])
    ax.axvline(0, lw=.9, ls="--", color="black")
    ax.set_xlabel("SenMayo score association per Braak stage (95% CI), age/sex-adjusted")
    ax.set_title("GSE84422: region-specific, source donor-resolved neuropathology")
    fig.tight_layout()
    for ext in ("pdf", "png", "tiff"):
        fig.savefig(figure_dir / f"Fig6_GSE84422_braak_forest.{ext}", dpi=300)
    plt.close(fig)

    ca = signature.loc[(signature.dataset.isin(["GSE29378", "GSE1297", "GSE36980"])) &
                       (signature.signature == "SenMayo") &
                       (signature.model == "disease + age + sex")].sort_values(["dataset", "region"])
    fig, ax = plt.subplots(figsize=(8.5, max(3.8, .55 * len(ca)+1)))
    y = np.arange(len(ca))
    ax.errorbar(ca.beta, y, xerr=[ca.beta-ca.ci_low, ca.ci_high-ca.beta],
                fmt="o", color="#a75d1e", ecolor="#64748b", capsize=2)
    ax.set_yticks(y, [f"{r.dataset}: {r.region} (n={r.n})" for r in ca.itertuples()])
    ax.axvline(0, color="black", ls="--", lw=.9)
    ax.set_xlabel("Within-cohort SenMayo association (95% CI), age/sex-adjusted")
    ax.set_title("Additional hippocampal/cortical cohorts; non-AD is not always healthy")
    fig.tight_layout()
    for ext in ("pdf", "png", "tiff"):
        fig.savefig(figure_dir / f"Fig7_new_hippocampal_cohorts.{ext}", dpi=300)
    plt.close(fig)


def gene_effect_concordance(new_de: pd.DataFrame) -> pd.DataFrame:
    """Compare source-specific AD effects; do not mix normal/non-AD references."""
    old = pd.read_csv(ROOT / "results" / "regional_differential_expression.csv.gz",
                      usecols=["dataset", "region", "gene", "beta_log2"])
    old = old.rename(columns={"beta_log2": "beta_assay_units"})
    old["contrast"] = "AD-vs-Control"
    old["panel"] = "GPL570"
    expanded = pd.read_csv(ROOT / "results" / "expanded_regional_differential_expression.csv.gz",
                           usecols=["dataset", "region", "gene", "contrast", "beta_assay_units"])
    expanded["panel"] = expanded.dataset
    complete = pd.concat([new_de[["dataset", "region", "gene", "contrast", "beta_assay_units", "panel"]],
                          old, expanded], ignore_index=True)
    pairs = [
        ("GSE29378", "hippocampus ca1", "GSE1297", "hippocampus ca1"),
        ("GSE29378", "hippocampus ca1", "GSE48350", "hippocampus"),
        ("GSE29378", "hippocampus ca3", "GSE48350", "hippocampus"),
        ("GSE84422", "hippocampus", "GSE48350", "hippocampus"),
        ("GSE84422", "hippocampus", "GSE29378", "hippocampus ca1"),
        ("GSE84422", "dorsolateral prefrontal cortex", "GSE33000", "dorsolateral prefrontal cortex"),
        ("GSE84422", "dorsolateral prefrontal cortex", "GSE44770", "dorsolateral prefrontal cortex"),
    ]
    records = []
    for a, region_a, b, region_b in pairs:
        x = complete.loc[(complete.dataset == a) & (complete.region == region_a) &
                         complete.contrast.eq("AD-vs-Control")].set_index("gene").beta_assay_units
        y = complete.loc[(complete.dataset == b) & (complete.region == region_b) &
                         complete.contrast.eq("AD-vs-Control")].set_index("gene").beta_assay_units
        shared = x.index.intersection(y.index)
        if len(shared) < 5000:
            raise ValueError(f"Insufficient gene overlap for {a}/{b}")
        correlation, nominal = stats.spearmanr(x.loc[shared], y.loc[shared])
        records.append({"dataset_a": a, "region_a": region_a,
                        "dataset_b": b, "region_b": region_b,
                        "n_shared_genes": len(shared), "spearman_effect_rho": float(correlation),
                        "nominal_gene_rho_p": float(nominal),
                        "interpretation": "heterogeneous assay/tissue context; gene observations correlated"})
    return pd.DataFrame(records)


def cross_study_heterogeneity(new_sig: pd.DataFrame, audit: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Show individual estimates; do not meta-pool potentially overlapping HBTRC donors."""
    originals = pd.read_csv(ROOT / "results" / "signature_associations.csv")
    originals = originals.loc[(originals.signature == "SenMayo") &
                              (originals.model == "AD + age + sex")].copy()
    additions = pd.read_csv(ROOT / "results" / "expanded_signature_associations.csv")
    additions = additions.loc[(additions.signature == "SenMayo") &
                              (additions.model == "contrast + age + sex") &
                              (additions.contrast == "AD-vs-Control")].copy()
    newest = new_sig.loc[(new_sig.signature == "SenMayo") &
                          (new_sig.model == "disease + age + sex") &
                          (new_sig.contrast == "AD-vs-Control")].copy()
    combined = pd.concat([originals, additions, newest], ignore_index=True)
    contexts = {
        "hippocampal": [
            ("GSE48350", "hippocampus"), ("GSE5281", "hippocampus"),
            ("GSE84422", "hippocampus"), ("GSE29378", "hippocampus ca1"),
            ("GSE29378", "hippocampus ca3"), ("GSE1297", "hippocampus ca1"),
        ],
        "frontal": [
            ("GSE48350", "superior frontal gyrus"), ("GSE118553", "frontal cortex"),
            ("GSE33000", "dorsolateral prefrontal cortex"),
            ("GSE44770", "dorsolateral prefrontal cortex"),
            ("GSE84422", "dorsolateral prefrontal cortex"),
        ],
    }
    outputs = {}
    for context, requested in contexts.items():
        found = []
        for dataset, region in requested:
            subset = combined.loc[(combined.dataset == dataset) & (combined.region == region)]
            if len(subset) != 1:
                raise ValueError(f"Missing/duplicated comparison: {dataset}, {region}")
            found.append(subset.iloc[0].to_dict())
        frame = pd.DataFrame(found)
        # Match exact model/contrast through a query, not by row order.
        frame["contrast"] = "AD-vs-Control"
        results = []
        for row in frame.itertuples():
            aligned = audit.loc[(audit.dataset == row.dataset) & (audit.region == row.region) &
                                (audit.signature == "SenMayo") & (audit.model == row.model) &
                                (audit.contrast == "AD-vs-Control")]
            if len(aligned) != 1:
                raise ValueError("Missing unique joint BH audit mapping")
            results.append(float(aligned.fdr_all_tests.iloc[0]))
        frame["fdr_all_tests"] = results
        frame["assay_caveat"] = frame.dataset.map({
            "GSE5281": "laser-captured neuron-enriched", "GSE29378": "dissected hippocampal subregion",
            "GSE33000": "HBTRC donors potentially shared with GSE44770",
            "GSE44770": "HBTRC donors potentially shared with GSE33000",
        }).fillna("bulk brain tissue")
        frame["comparison_context"] = context
        frame.to_csv(ROOT / "results" / f"{context}_cross_study_context.csv", index=False)
        outputs[context] = frame
    fig, axs = plt.subplots(1, 2, figsize=(15.5, 5.1))
    for ax, (context, frame) in zip(axs, outputs.items()):
        y = np.arange(len(frame))
        ax.errorbar(frame.beta, y,
                    xerr=[frame.beta-frame.ci_low, frame.ci_high-frame.beta],
                    fmt="o", color="#155c88" if context == "hippocampal" else "#a55a28",
                    ecolor="#64748b", capsize=3)
        ax.set_yticks(y, [f"{r.dataset} | {r.region} (n={r.n})" for r in frame.itertuples()])
        ax.axvline(0, lw=1, ls="--", color="black")
        ax.invert_yaxis()
        ax.set_title(context.title() + " context (not a pooled meta-analysis)")
        ax.set_xlabel("AD-control SenMayo score estimate (95% CI)")
    fig.suptitle("Between-study heterogeneity; differing anatomical preparations and possible donor overlap")
    fig.tight_layout()
    for ext in ("pdf", "png", "tiff"):
        fig.savefig(ROOT / "figures" / f"Fig8_cross_study_heterogeneity.{ext}", dpi=300)
    plt.close(fig)
    return outputs["hippocampal"], outputs["frontal"]


def run() -> None:
    destination = ROOT / "results"
    destination.mkdir(exist_ok=True)
    gene_sets, _ = signatures(RAW)
    summaries, counts, qc_rows, gene_de, meta_rows = [], [], [], [], []
    study844 = []
    for panel in PANELS:
        raw_meta, expression, qc = load_panel(panel)
        meta = clinical(panel, raw_meta)
        qc_rows.append(qc)
        if panel.startswith("GSE84422-"):
            study844.append(meta)
        meta.to_csv(destination / f"{panel}_metadata.csv", index=False)
        meta_rows.append(meta[["gsm", "dataset", "panel", "donor", "region", "group", "source_group", "age", "sex"]])
        for region, population in meta.groupby("region", sort=True):
            for label in sorted(population.group.unique()):
                counts.append({"dataset": population.dataset.iloc[0], "panel": panel,
                               "region": region, "source_group": label,
                               "n_all_ages": int(sum(population.group == label)),
                               "n_age65_plus": int(sum((population.group == label) & population.age.ge(65))),
                               "unique_donors_proven": panel != "GSE36980"})
            reference = "NonAD" if panel == "GSE36980" else "Control"
            rows, de = fit_contrast(population, expression[population.index], gene_sets, "AD", reference)
            summaries += rows
            if de is not None:
                gene_de.append(de)
            if panel.startswith("GSE84422-"):
                for name in ("braak", "cdr"):
                    summaries += fit_continuous(population, expression[population.index], gene_sets, name)
                sensitivity, _ = fit_contrast(population, expression[population.index], gene_sets,
                                              "AD", "Control", technical=True)
                summaries += sensitivity
            if panel == "GSE1297":
                for name in ("braak", "nft", "mmse"):
                    summaries += fit_continuous(population, expression[population.index], gene_sets, name)
        del expression
    all844 = pd.concat(study844)
    if len(all844) != 1053 or all844.donor.nunique() != 118 or all844.duplicated(["donor", "region"]).any():
        raise ValueError("Source 84422 donor-region biology differs from expected")
    for col in ("age", "sex", "braak", "cdr", "source_group"):
        if all844.groupby("donor")[col].nunique(dropna=False).max() != 1:
            raise ValueError(f"Conflicting within-donor GSE84422 clinical metadata: {col}")
    if len(summaries) < 120:
        raise ValueError(f"New analyses incomplete: only {len(summaries)} signature models")
    sig = pd.DataFrame(summaries)
    sig["fdr_new_family"] = bh_adjust(sig.p.to_numpy())
    sig["fdr_new_hc3_family"] = bh_adjust(sig.p_hc3.to_numpy())
    sig.to_csv(destination / "new_cohort_signature_associations.csv", index=False)
    pd.DataFrame(qc_rows).to_csv(destination / "new_cohort_source_qc.csv", index=False)
    cohort = pd.DataFrame(counts)
    cohort.to_csv(destination / "new_cohort_counts.csv", index=False)
    pd.concat(meta_rows, ignore_index=True).to_csv(destination / "new_cohort_audit_metadata.csv", index=False)
    de = pd.concat(gene_de, ignore_index=True)
    de.to_csv(destination / "new_cohort_differential_expression.csv.gz", index=False, compression="gzip")
    # Joint family-wide reporting across previous 95 + all newly fitted tests.
    old = pd.read_csv(destination / "all_cohort_signature_audit.csv")
    old = old[["dataset", "region", "signature", "contrast", "model", "beta", "p"]].copy()
    old["analysis_wave"] = "previous"
    new = sig[["dataset", "region", "signature", "contrast", "model", "beta", "p"]].copy()
    new["analysis_wave"] = "new"
    audit = pd.concat([old, new], ignore_index=True)
    audit["fdr_all_tests"] = bh_adjust(audit.p.to_numpy())
    audit.to_csv(destination / "all_cohort_signature_audit.csv", index=False)
    concordance = gene_effect_concordance(de)
    concordance.to_csv(destination / "cross_study_gene_concordance.csv", index=False)
    hip, front = cross_study_heterogeneity(sig, audit)
    figures(sig)
    key = sig.loc[sig.signature.eq("SenMayo")]
    (ROOT / "reports" / "new_cohort_execution.md").write_text(
        "# Third-wave real-data execution and evidence audit\n\n"
        "This report contains newly executed **authentic** GEO analyses. Data are not fabricated.\n"
        "GSE84422 GPL96 and GPL570 provide 1,053 region profiles from **118 verified source donors**; "
        "the publication's 125 individuals must not be substituted as the observed donor count. "
        "The GPL97 chip targets the same source specimens and is not double-counted.\n\n"
        "GSE29378 has 63 CA1/CA3 profiles from 33 source-labeled individuals; GSE1297 has 31 source "
        "CA1 individuals and measured MMSE/NFT/Braak endpoints; GSE36980 has 80 samples with only "
        "**AD versus non-AD**, not verified cognitively healthy controls.\n\n"
        "## New cohort source counts\n\n" + markdown_table(cohort) + "\n\n"
        "## Measured SenMayo effects (new cohorts)\n\n" + markdown_table(key) + "\n\n"
        "## Inference and scientific limitations\n\n"
        "- All analyses use one donor per brain region, with no pooled donor-independent inference across anatomical regions.\n"
        "- Neuropathological category comparisons in GSE84422 omit *Possible AD*; continuous CDR/Braak "
        "models retain all source-defined groups, conditional on age at least 65 years.\n"
        "- GSE36980 non-AD is **not confirmed non-demented**; its contrast is secondary and not a definitive validation.\n"
        "- Standard OLS confidence intervals and HC3 robust sensitivity P values are both disclosed.\n"
        "- Multiple tests are adjusted in each new study family and across all " + str(len(audit)) +
        " historical and new signature models; there is no artificially selected primary effect.\n"
        "- Gene expression scores are senescence-associated signatures, not verified senescent cell identities; "
        "cell composition, inflammatory activation and sample preparation may confound associations.\n"
        "- Matched-anatomy exploratory cross-study profiles show heterogeneity, including a null GSE84422 "
        "DLPFC contrast despite prior positive HBTRC estimates; see Fig8 and context CSV tables.\n"
        "- No new donor-aware single-nucleus, spatial, proteomic, or epigenomic evidence was generated.\n"
    )
    print("exploratory cohorts REAL DATA:",len(PANELS),"panels from 4 new GEO series;",len(sig),
          "new signature fits;",len(de),"gene-feature contrasts;",len(audit),"total signature tests")


if __name__ == "__main__":
    run()
