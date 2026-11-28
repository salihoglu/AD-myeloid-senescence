"""Additional authentic GEO cohorts with explicit donor/assay identity handling.

GSE118553 samples include repeated tissues from some of 112 identified donors;
those samples are aggregated to donor x region BEFORE statistical testing.
GSE33000 and GSE44770 are two-colour Agilent assays whose patient phenotype
is carried in SOURCE CHANNEL TWO (not the common reference pool in channel one).
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from geroscience.analysis import ROOT, RAW, bh_adjust, markdown_table, regress, signature_score, signatures
from geroscience.geo import parse_header, parse_platform


COHORTS = {
    "GSE118553": {"platform": "GPL10558", "channel": "ch1", "expected_gsm": 401, "expected_rows": 47323},
    "GSE33000": {"platform": "GPL4372", "channel": "ch2", "expected_gsm": 624, "expected_rows": 39280},
    "GSE44770": {"platform": "GPL4372", "channel": "ch2", "expected_gsm": 230, "expected_rows": 39280},
}


def parse_clinical_rows(fields: dict, channel: str) -> pd.DataFrame:
    """Recover metadata keyed by exact GEO GSM order; never use channel-1 pool traits."""
    ids = fields["!Sample_geo_accession"][0]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate GSM in original GEO file")
    clinical = {"gsm": ids, "title": fields["!Sample_title"][0]}
    key = f"!Sample_characteristics_{channel}"
    if key not in fields:
        raise ValueError(f"Expected authentic metadata {key}")
    for row in fields[key]:
        if len(row) != len(ids):
            raise ValueError("Clinical annotation length mismatch")
        names = [v.partition(":")[0].strip().lower().replace(" ", "_") for v in row]
        if len(set(names)) != 1 or ":" not in row[0]:
            raise ValueError(f"Malformed GEO clinical characteristic {row[0]}")
        name = names[0]
        if name in clinical:
            raise ValueError(f"Duplicate GEO clinical key {name}")
        clinical[name] = [v.partition(":")[2].strip() for v in row]
    return pd.DataFrame(clinical).set_index("gsm", drop=False)


def get_samples(accession: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    info = COHORTS[accession]
    path = RAW / f"{accession}_series_matrix.txt.gz"
    fields, skiprows = parse_header(path)
    meta = parse_clinical_rows(fields, info["channel"])
    if len(meta) != info["expected_gsm"]:
        raise ValueError(f"GSM count changed in {accession}")
    expected = fields["!Sample_data_row_count"][0]
    if set(expected) != {str(info["expected_rows"])}:
        raise ValueError(f"Probe count changed in {accession}")
    if set(fields["!Sample_platform_id"][0]) != {info["platform"]}:
        raise ValueError("Platform ID mismatch")
    probes = pd.read_csv(path, compression="gzip", sep="\t", skiprows=skiprows,
                         nrows=info["expected_rows"], index_col=0,
                         dtype={gsm: np.float32 for gsm in meta.index})
    # Pandas infers all-numeric Agilent IDs as integers, while GEO annotation
    # stores those exact IDs as strings. Canonicalize without numeric rounding.
    probes.index = probes.index.astype(str)
    if probes.shape != (info["expected_rows"], len(meta)) or list(probes.columns) != list(meta.index):
        raise ValueError(f"Misaligned GEO intensity matrix: {accession}")
    if probes.index.has_duplicates:
        raise ValueError("Duplicated GEO probe IDs")
    # Official two-colour arrays have a small number of genuinely missing
    # features (e.g. 546 / 39,280 rows in GSE33000). Do not impute signal.
    # Discard any probe with non-finite measurements across source samples.
    complete = np.isfinite(probes.to_numpy()).all(axis=1)
    n_lost = int((~complete).sum())
    if complete.mean() < .97:
        raise ValueError(f"Excessive missing GEO features: {accession}")
    probes = probes.iloc[np.flatnonzero(complete)].copy()
    qc = {"dataset": accession, "n_gsms": len(meta),
          "probes_original": info["expected_rows"], "probes_removed_any_nonfinite": n_lost,
          "probes_complete": int(complete.sum()), "imputation": "none"}
    return meta, probes, qc


def clinical(accession: str, meta: pd.DataFrame) -> pd.DataFrame:
    m = meta.copy()
    if accession == "GSE118553":
        lookup = {"control": "Control", "AD": "AD", "AsymAD": "AsymAD"}
        m["group"] = m.disease_state.map(lookup)
        m["region"] = m.tissue.str.replace("_", " ").str.lower()
        m["sex"] = m.gender.str.strip().str.lower()
        m["age"] = pd.to_numeric(m.age, errors="coerce")
        # This subject identifier is supplied by GEO. No between-study join.
        m["donor"] = "GSE118553_" + m.individual.str.replace(r"\s+", "", regex=True)
        if m.donor.nunique() != 112 or m.groupby("donor").group.nunique().max() != 1:
            raise ValueError("Source donor identities/diagnoses have changed")
    elif accession == "GSE33000":
        m["group"] = m.disease_status.map({"Alzheimer's disease": "AD",
                                           "non-demented": "Control",
                                           "Huntington's disease": "Excluded_HD"})
        m["region"] = "dorsolateral prefrontal cortex"
        m["age"] = pd.to_numeric(m.age.str.extract(r"(\d+(?:\.\d+)?)", expand=False), errors="coerce")
        m["sex"] = m.gender.str.lower()
        m["donor"] = "GSE33000_GSM_" + m.gsm
    elif accession == "GSE44770":
        m["group"] = m.disease.map({"A": "AD", "N": "Control"})
        m["region"] = "dorsolateral prefrontal cortex"
        m["age"] = pd.to_numeric(m.age, errors="coerce")
        m["sex"] = m.gender.map({"M": "male", "F": "female"})
        m["donor"] = "GSE44770_GSM_" + m.gsm
        for column in ("pmi", "rin", "ph", "batch"):
            m[column] = pd.to_numeric(m[column], errors="coerce")
    else:
        raise ValueError(accession)
    if m.group.isna().any() or not m.sex.isin(["male", "female"]).all():
        raise ValueError(f"Unmapped authentic disease/sex label: {accession}")
    if not m.donor.str.startswith(accession).all() or m.gsm.duplicated().any():
        raise ValueError("Invalid donor identifiers")
    return m


def collapse_probes(matrix: pd.DataFrame, annotation: pd.DataFrame, platform: str) -> pd.DataFrame:
    labels = annotation.set_index("probe").reindex(matrix.index).gene
    good = labels.notna()
    if good.sum() < 19000:
        raise ValueError(f"Insufficient uniquely annotated probes on {platform}: {good.sum()}")
    expr = matrix.loc[good].copy()
    expr.index = labels.loc[good].to_numpy()
    expr = expr.groupby(level=0, sort=True).median()
    if platform == "GPL10558":
        # Submitter-processed Illumina normalized signal is already on log2 scale.
        if expr.quantile(.99).median() > 22 or expr.min().min() < 0:
            raise ValueError("Unexpected Illumina intensity scale")
    else:
        # Two-colour RosettaResolver log expression ratios CAN be negative.
        # Never apply another logarithm to these values.
        if expr.min().min() > 2 or expr.max().max() > 35:
            raise ValueError("Unexpected 2-colour expression ratio scale")
    return expr


def aggregate_donor_region(meta: pd.DataFrame, expression: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Median expression across same-donor same-region samples; one donor per region."""
    if not meta.index.equals(expression.columns):
        raise ValueError("Source GSM identifiers not aligned")
    key = meta.donor + "__" + meta.region
    for _, block in meta.groupby(key, sort=True):
        if len(block[["age", "sex", "group", "region", "donor"]].drop_duplicates()) != 1:
            raise ValueError("Inconsistent clinical attributes within same-donor tissue replicates")
    transformed = expression.T.groupby(key, sort=True).median().T
    rows = []
    for label, block in meta.groupby(key, sort=True):
        row = block.iloc[0][["donor", "region", "group", "age", "sex"]].to_dict()
        row.update({"unit_id": label, "n_source_gsms": len(block),
                    "source_gsms": ";".join(sorted(block.gsm))})
        rows.append(row)
    donors = pd.DataFrame(rows).set_index("unit_id", drop=False)
    if donors.index.has_duplicates or not donors.index.equals(transformed.columns):
        raise ValueError("Duplicated/misaligned donor-region columns")
    return donors, transformed


def model_design(meta: pd.DataFrame, technical: bool = False) -> np.ndarray:
    X = np.column_stack([np.ones(len(meta)), (meta.group == "AD").astype(float),
                         (meta.age - meta.age.mean()).astype(float),
                         (meta.sex == "male").astype(float)])
    if technical:
        for covariate in ("pmi", "rin", "ph"):
            value = meta[covariate].to_numpy(dtype=float)
            if not np.isfinite(value).all():
                raise ValueError(f"Missing {covariate}; cannot run technical sensitivity")
            X = np.column_stack([X, value - value.mean()])
        # Batch is explicitly categorical and is not treated as an ordinal trend.
        batch = pd.get_dummies(meta.batch.astype(str), drop_first=True, dtype=float)
        if len(batch.columns):
            X = np.column_stack([X, batch.to_numpy()])
    return X


def contrast(meta: pd.DataFrame, expr: pd.DataFrame, gene_sets: dict[str, set[str]],
             group: str, baseline: str, accession: str, region: str,
             technical: bool = False) -> tuple[list[dict], pd.DataFrame | None]:
    sel = meta.loc[meta.group.isin([group, baseline]) & meta.age.ge(65) & meta.sex.notna()].copy()
    if min(sum(sel.group == group), sum(sel.group == baseline)) < 7 or len(sel) < 20:
        return [], None
    if sel.donor.duplicated().any():
        raise ValueError(f"Pseudoreplication detected: {accession}/{region}")
    # Regression's first non-intercept column always encodes the named positive arm.
    X = model_design(sel.assign(group=np.where(sel.group.eq(group), "AD", "Control")), technical)
    if len(sel) < X.shape[1] + 8 or np.linalg.matrix_rank(X) != X.shape[1]:
        return [], None
    sub = expr[sel.index]
    effect = regress(sub.T.to_numpy(dtype=float), X)
    de = pd.DataFrame({"dataset": accession, "region": region, "contrast": f"{group}-vs-{baseline}",
                       "gene": sub.index, "beta_assay_units": effect["beta"],
                       "se": effect["se"], "p": effect["p"]})
    de["fdr_within_contrast"] = bh_adjust(de.p.to_numpy())
    rows = []
    for signature, genes in gene_sets.items():
        scores, measured = signature_score(sub, genes)
        fit = regress(scores.loc[sel.index].to_numpy(), X)
        rows.append({"dataset": accession, "region": region,
                     "contrast": f"{group}-vs-{baseline}", "signature": signature,
                     "model": "AD + age + sex + PMI + RIN + pH + batch" if technical else "contrast + age + sex",
                     "n": len(sel), "n_exposed": sum(sel.group == group), "n_reference": sum(sel.group == baseline),
                     "genes_measured": measured, "beta": float(fit["beta"][0]),
                     "se": float(fit["se"][0]), "ci_low": float(fit["ci_low"][0]),
                     "ci_high": float(fit["ci_high"][0]), "p": float(fit["p"][0]),
                     "biological_unit": "verified donor-region" if accession == "GSE118553" else "GSM (donor ID unavailable)"})
    return rows, de


def compare_effects(de: pd.DataFrame) -> pd.DataFrame:
    """Gene-effect agreement on identical platform and cross-platform cortex contexts."""
    accession_region = [
        ("GSE33000", "dorsolateral prefrontal cortex", "GSE44770", "dorsolateral prefrontal cortex"),
        ("GSE118553", "frontal cortex", "GSE33000", "dorsolateral prefrontal cortex"),
        ("GSE118553", "frontal cortex", "GSE44770", "dorsolateral prefrontal cortex"),
    ]
    rows = []
    for a, ra, b, rb in accession_region:
        x = de.loc[(de.dataset == a) & (de.region == ra) & (de.contrast == "AD-vs-Control")]
        y = de.loc[(de.dataset == b) & (de.region == rb) & (de.contrast == "AD-vs-Control")]
        xx = x.set_index("gene").beta_assay_units
        yy = y.set_index("gene").beta_assay_units
        shared = xx.index.intersection(yy.index)
        if len(shared) < 5000:
            raise ValueError("Too few shared annotated genes")
        rho, p = stats.spearmanr(xx.loc[shared], yy.loc[shared])
        rows.append({"dataset_a": a, "region_a": ra, "dataset_b": b, "region_b": rb,
                     "shared_genes": len(shared), "spearman_rho": rho, "p_nominal_genewise": p,
                     "interpretation": "cross-context ranks; not proof of independent donor replication"})
    return pd.DataFrame(rows)


def fixed_effects(values: pd.DataFrame) -> dict:
    if values.empty or len(values) < 2 or (values.se <= 0).any():
        raise ValueError("Meta-analysis requires at least two valid estimates")
    weight = 1 / values.se.to_numpy(dtype=float) ** 2
    beta = values.beta.to_numpy(dtype=float)
    mean = float(np.sum(weight * beta) / sum(weight))
    se = float(np.sqrt(1 / weight.sum()))
    q = float(sum(weight * (beta - mean) ** 2))
    df = len(values) - 1
    return {"n_cohorts": len(values), "beta_fixed": mean, "se_fixed": se,
            "ci_low": mean - 1.96 * se, "ci_high": mean + 1.96 * se,
            "p_fixed": float(2 * stats.norm.sf(abs(mean / se))),
            "q_heterogeneity": q, "i2": max(0., (q - df) / q) if q > 0 else 0.}


def make_figure(signature: pd.DataFrame) -> None:
    selected = signature.loc[(signature.signature == "SenMayo") &
                             (signature.contrast == "AD-vs-Control") &
                             (signature.model == "contrast + age + sex")].sort_values(["dataset", "region"])
    y = np.arange(len(selected))
    fig, ax = plt.subplots(figsize=(9, max(4.5, 0.44 * len(selected) + 1.6)))
    ax.errorbar(selected.beta, y, xerr=[selected.beta-selected.ci_low, selected.ci_high-selected.beta],
                fmt="none", color="#64748b", capsize=2)
    ax.scatter(selected.beta, y, color="#145da0", s=35, zorder=3)
    ax.set_yticks(y, [f"{r.dataset} | {r.region} (n={r.n})" for r in selected.itertuples()])
    ax.axvline(0, ls="--", lw=1, color="#111827")
    ax.set_xlabel("AD–control difference in within-cohort SenMayo score (95% CI)\nAdjusted for age and sex")
    ax.set_title("Additional public-study regional analyses (donor overlap not fully verified)")
    ax.invert_yaxis()
    fig.tight_layout()
    for suffix in ("png", "pdf", "tiff"):
        fig.savefig(ROOT / "figures" / f"Fig4_expanded_senmayo_forest.{suffix}", dpi=300)
    plt.close(fig)

    # Three directly observed diagnostic classes in GSE118553, not a temporal trajectory.
    stages = signature.loc[(signature.dataset == "GSE118553") &
                           (signature.signature == "SenMayo") &
                           (signature.model == "contrast + age + sex")]
    cols = ["AsymAD-vs-Control", "AD-vs-Control", "AD-vs-AsymAD"]
    regions = sorted(stages.region.unique())
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharex=True, sharey=True)
    for i, (ax, group) in enumerate(zip(axes, cols)):
        subset = stages.loc[stages.contrast == group].set_index("region").loc[regions]
        yy = np.arange(len(regions))
        color = ("#14658c", "#b15821", "#535a90")[i]
        ax.errorbar(subset.beta, yy,
                    xerr=[subset.beta-subset.ci_low, subset.ci_high-subset.beta],
                    fmt="o", color=color, ecolor="#64748b", capsize=3)
        ax.axvline(0, ls="--", lw=.8, color="black")
        ax.set_title(group.replace("-vs-", " vs "))
        ax.set_yticks(yy, regions)
        ax.invert_yaxis()
        ax.set_xlabel("Adjusted SenMayo score difference")
    fig.suptitle("GSE118553: cross-sectional diagnosis contrasts (112 source donors)")
    fig.tight_layout()
    for suffix in ("png", "pdf", "tiff"):
        fig.savefig(ROOT / "figures" / f"Fig5_asymad_senmayo_contrasts.{suffix}", dpi=300)
    plt.close(fig)


def run() -> None:
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    gene_sets, _ = signatures(RAW)
    annotations = {name: parse_platform(RAW / f"{name}.annot.gz") for name in ("GPL10558", "GPL4372")}
    signatures_out, de_out, counts, source_qc = [], [], [], []
    for acc, config in COHORTS.items():
        source, matrix, qc = get_samples(acc)
        source_qc.append(qc)
        source = clinical(acc, source)
        expression = collapse_probes(matrix, annotations[config["platform"]], config["platform"])
        del matrix
        if acc == "GSE118553":
            source.to_csv(out / f"{acc}_source_gsm_metadata.csv", index=False)
            sample, expression = aggregate_donor_region(source, expression)
        else:
            sample = source.copy()
            sample["unit_id"] = sample.gsm
            sample["n_source_gsms"] = 1
            sample["source_gsms"] = sample.gsm
        sample.to_csv(out / f"{acc}_analysis_metadata.csv", index=False)
        for region, population in sample.groupby("region", sort=True):
            for group in sorted(population.group.unique()):
                counts.append({"dataset": acc, "region": region, "group": group,
                               "n_units_all_ages": int(sum(population.group == group)),
                               "n_units_age65": int(sum((population.group == group) & population.age.ge(65))),
                               "donor_ids_verified": acc == "GSE118553"})
            analysis_units = population.index
            if acc == "GSE118553":
                arms = [("AD", "Control"), ("AsymAD", "Control"), ("AD", "AsymAD")]
            else:
                arms = [("AD", "Control")]
            for group, baseline in arms:
                rows, de = contrast(population, expression[analysis_units], gene_sets, group, baseline, acc, region)
                signatures_out += rows
                if de is not None:
                    de_out.append(de)
            if acc == "GSE44770":
                rows, _ = contrast(population, expression[analysis_units], gene_sets,
                                   "AD", "Control", acc, region, technical=True)
                signatures_out += rows
        del expression
    if len(signatures_out) < 30:
        raise ValueError(f"Fewer validated signature models than planned: {len(signatures_out)}")
    sig = pd.DataFrame(signatures_out)
    sig["fdr_expanded_family"] = bh_adjust(sig.p.to_numpy())
    sig.to_csv(out / "expanded_signature_associations.csv", index=False)
    # The two analysis stages report their historical and new families
    # separately, but the paper-level audit must account for both families.
    original = pd.read_csv(out / "signature_associations.csv")
    old = original[["dataset", "region", "signature", "model", "p", "beta"]].copy()
    old["contrast"] = "AD-vs-Control"
    old["source_stage"] = "initial"
    new = sig[["dataset", "region", "signature", "model", "p", "beta", "contrast"]].copy()
    new["source_stage"] = "expanded"
    complete = pd.concat([old, new], ignore_index=True)
    complete["fdr_all_exploratory_tests"] = bh_adjust(complete.p.to_numpy())
    complete.to_csv(out / "all_cohort_signature_audit.csv", index=False)
    de = pd.concat(de_out, ignore_index=True)
    de.to_csv(out / "expanded_regional_differential_expression.csv.gz", index=False, compression="gzip")
    counts_df = pd.DataFrame(counts)
    counts_df.to_csv(out / "expanded_cohort_counts.csv", index=False)
    pd.DataFrame(source_qc).to_csv(out / "expanded_source_qc.csv", index=False)
    agree = compare_effects(de)
    agree.to_csv(out / "expanded_cross_cohort_gene_concordance.csv", index=False)

    # Cross-study frontal-cortex pooling is explicitly *sensitivity-only*:
    # different anatomical subregions/platforms; two HBTRC releases may overlap.
    frontal = sig.loc[(sig.signature == "SenMayo") & (sig.contrast == "AD-vs-Control") &
                      (sig.model == "contrast + age + sex") &
                      (sig.region.isin(["frontal cortex", "dorsolateral prefrontal cortex"]))]
    summaries = []
    if len(frontal) == 3:
        summary = fixed_effects(frontal)
        summary.update({"analysis": "three-study frontal exploratory sensitivity",
                        "warning": "HBTRC cohort overlap unverified; frontal cortex differs from DLPFC"})
        summaries.append(summary)
        for acc in frontal.dataset:
            loo = fixed_effects(frontal.loc[frontal.dataset != acc])
            loo.update({"analysis": f"leave out {acc}", "warning": "Exploratory; possible HBTRC overlap"})
            summaries.append(loo)
    pd.DataFrame(summaries).to_csv(out / "expanded_frontal_exploratory_meta.csv", index=False)
    make_figure(sig)
    report = ["# Expanded real-data results (GSE118553 / GSE33000 / GSE44770)", "",
              "All three GEO matrices, platform annotations and clinical covariates were read from authentic deposits.",
              "GSE118553 provides 401 GSMs from 112 authenticated subjects, with repeated donor–region",
              "samples aggregated to one value per subject and region before age/sex-adjusted modeling.",
              "The two-channel GPL4372 clinical phenotypes are taken only from sample channel 2 (Cy5),",
              "not the common reference pool (Cy3). GSE33000 Huntington's disease patients are excluded",
              "from all AD-control contrasts. Source-provided normalizations are kept on their own scales.",
              "", "## Counts by age and source condition", "", markdown_table(counts_df), "",
              "## SenMayo contrasts", "",
              markdown_table(sig.loc[sig.signature == "SenMayo"]), "",
              "## Genuine cross-context gene concordance", "", markdown_table(agree), "",
              "## Explicit inference limitations", "",
              "- Gene-set activity is not direct validation of cell senescence or SASP secretion.",
              "- GSE33000 and GSE44770 are from HBTRC; individual donor disjointness has not been proved.",
              "- GEO per-GSM clinical data lack verified between-study patient identifiers; avoid pooled patient-level analysis.",
              "- GSE118553 AsymAD is a neuropathology-defined cross-sectional class; contrasts do not prove temporal conversion.",
              "- Different platforms and prefrontal subregions prevent declaring a clinically validated pooled effect.",
              "- Fixed-effect meta summaries are exploratory sensitivity only, and are not used to claim independent replication.",
              "- No donor-resolved snRNA-seq, spatial transcriptomics, protein-level or epigenome test was added.",
              "- All probes with any original missing/nonfinite values were excluded without imputation; see expanded_source_qc.csv.",
              "- Expanded-only BH estimates are provided, plus a global BH audit across all " + str(len(complete)) +
              " original and expanded models in results/all_cohort_signature_audit.csv; do not treat nominal P as validated."]
    (ROOT / "reports" / "expanded_execution_report.md").write_text("\n".join(report) + "\n")
    print("EXPANDED:",len(COHORTS),"new GEO cohorts;",sum(v["expected_gsm"] for v in COHORTS.values()),
          "authenticated GSMs;",len(sig),"signature fits;",len(de),"gene-level contrasts")


if __name__ == "__main__":
    run()
