"""Donor-level influence and stratified bootstrap checks for GSE264648.

Use only the 17 genuine published donors; nuclei and repeated tissue regions
are never sampled as though they were independent people. This additional
analysis is exploratory, not an independent cohort or experimental validation.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from geroscience.analysis import ROOT, regress, markdown_table
from geroscience.donor_pseudobulk import model_design

SEED = 20261027


def donor_influence(scores: pd.DataFrame, primary: pd.DataFrame,
                    iterations: int = 1000, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-cell/signature leave-one-person-out and AD-stratified bootstraps.

    The bootstrap is a precision diagnostic (1000 independent *resampled
    donors* per source cell/signature), not out-of-cohort replication. The
    original observed case/control donor count is maintained in each draw.
    """
    required = {"donor", "diagnosis", "age", "sex", "cell_type", "signature", "score"}
    if not required <= set(scores.columns):
        raise ValueError(f"Missing source score columns: {required-set(scores.columns)}")
    rng = np.random.default_rng(seed)
    summaries, deletions = [], []
    for (cell, sig), group in scores.groupby(["cell_type", "signature"], sort=True):
        if group.donor.duplicated().any() or group.donor.nunique() != 17:
            raise ValueError("Independent GSE264648 individuals must equal 17 for each model")
        clinical = group.set_index("donor").sort_index()
        cases = clinical.diagnosis == "AD"
        controls = clinical.diagnosis == "Control"
        if cases.sum() != 9 or controls.sum() != 8 or not (cases | controls).all():
            raise ValueError("Invalid source original 9/8 donor labels")
        main = primary[(primary.cell_type == cell) & (primary.signature == sig)]
        if len(main) != 1:
            raise ValueError("Expected exactly one matching source-based primary fit")
        X = model_design(clinical)
        observed = float(regress(clinical.score.to_numpy(), X)["beta"][0])
        if not np.isclose(observed, float(main.beta.iloc[0]), atol=1e-8, rtol=1e-8):
            raise ValueError("Primary and donor-source score estimates are not reproducible")
        loo_betas = []
        for excluded in clinical.index:
            leave = clinical.drop(index=excluded)
            fit = regress(leave.score.to_numpy(), model_design(leave))
            estimate = float(fit["beta"][0])
            loo_betas.append(estimate)
            deletions.append({"cell_type": cell, "signature": sig, "excluded_donor": excluded,
                              "n_remaining_independent_donors": len(leave),
                              "beta_after_exclusion": estimate,
                              "p_after_exclusion": float(fit["p"][0]),
                              "difference_from_full": estimate-observed})
        # Stratified nonparametric donor resampling; fixed original arm sizes.
        ad_ids = np.flatnonzero(cases.to_numpy())
        ref_ids = np.flatnonzero(controls.to_numpy())
        boot = []
        for _ in range(iterations):
            idx = np.r_[rng.choice(ad_ids, len(ad_ids), replace=True),
                        rng.choice(ref_ids, len(ref_ids), replace=True)]
            sample = clinical.iloc[idx]
            try:
                fit = regress(sample.score.to_numpy(), model_design(sample))
            except ValueError:
                continue
            boot.append(float(fit["beta"][0]))
        if len(boot) < 0.90 * iterations:
            raise ValueError("Too many rank-deficient donor bootstrap samples")
        boot_values = np.asarray(boot)
        loo = np.asarray(loo_betas)
        influential_index = int(np.argmax(np.abs(loo-observed)))
        summaries.append({"cell_type": cell, "signature": sig, "n_unique_donors": len(clinical),
                          "n_AD": int(cases.sum()), "n_control": int(controls.sum()),
                          "beta_full": observed,
                          "loo_min_beta": float(loo.min()), "loo_max_beta": float(loo.max()),
                          "loo_sign_flip_count": int((loo * observed < 0).sum()),
                          "loo_max_absolute_change": float(np.max(np.abs(loo-observed))),
                          "most_influential_excluded_donor": str(clinical.index[influential_index]),
                          "bootstrap_draws_requested": iterations,
                          "bootstrap_draws_valid": len(boot),
                          "bootstrap_95pct_low": float(np.quantile(boot_values, .025)),
                          "bootstrap_95pct_high": float(np.quantile(boot_values, .975)),
                          "bootstrap_fraction_beta_positive": float(np.mean(boot_values > 0)),
                          "interpretation": "donor-level internal stability only; not external validation"})
    return pd.DataFrame(summaries), pd.DataFrame(deletions)


def plot_senmayo_influence(summary: pd.DataFrame, prefix: Path) -> None:
    focus = summary.loc[summary.signature == "SenMayo"].sort_values("cell_type")
    if len(focus) != 3:
        raise ValueError("Expected three glial class-specific SenMayo estimates")
    locations = np.arange(len(focus))
    fig, ax = plt.subplots(figsize=(9.1, 4.2))
    ax.hlines(locations, focus.loo_min_beta, focus.loo_max_beta,
              colors="#386e9f", linewidths=4, label="Range after omitting one donor")
    ax.scatter(focus.beta_full, locations, marker="D", s=50, color="#a13432",
               zorder=5, label="Full 17-donor adjusted estimate")
    ax.axvline(0, linestyle="--", color="black", linewidth=1)
    ax.set_yticks(locations, focus.cell_type)
    ax.set_xlabel("AD − control mean-z SenMayo effect (age/sex adjusted)")
    ax.set_title("GSE264648: genuine-donor leave-one-out influence (not new donors)")
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    for extension in ("pdf", "png", "tiff"):
        fig.savefig(prefix.with_suffix("." + extension), dpi=300)
    plt.close(fig)


def run() -> None:
    source = ROOT / "results" / "donor_signature_scores.csv"
    primary = ROOT / "results" / "donor_pseudobulk_signatures.csv"
    scores = pd.read_csv(source)
    main = pd.read_csv(primary)
    summary, deletions = donor_influence(scores, main)
    summary.to_csv(ROOT / "results" / "donor_influence_bootstrap.csv", index=False)
    deletions.to_csv(ROOT / "results" / "donor_leave_one_out_detail.csv", index=False)
    plot_senmayo_influence(summary, ROOT / "figures" / "Fig11_GSE264648_donor_stability")
    selected = summary[summary.signature == "SenMayo"]
    lines = ["# donor influence original-donor influence and bootstrap sensitivity", "",
             "All coefficients refer to the **same 17 GEO-documented people** (9 AD / 8 controls).",
             "The 306 LOO fits delete one **person**, and 1000 bootstrap iterations",
             "resample whole genuine donors within the original AD/control groups.",
             "Bootstrap intervals are exploratory small-sample uncertainty diagnostics",
             "rather than independent external or confirmatory replication.", "",
             markdown_table(selected[["cell_type", "beta_full", "loo_min_beta",
                                      "loo_max_beta", "loo_sign_flip_count",
                                      "bootstrap_95pct_low", "bootstrap_95pct_high",
                                      "bootstrap_draws_valid"]]), "",
             "These within-study tests cannot resolve capture batch, molecular protein state,",
             "causality, senescent-cell identity, or GSE33000/GSE44770 cross-bank donor overlap.", ""]
    (ROOT / "reports" / "donor_stability.md").write_text("\n".join(lines))
    print(f"DONOR STABILITY DONE: {len(summary)} signatures; {len(deletions)} "
          f"donor deletions; {len(selected)} SenMayo glial classes")


if __name__ == "__main__":
    run()
