"""Source-stratified donor composition checks on genuine author annotations.

Only donor-level observed fractions enter inference. Acquisition sources with
one diagnosis group are reported but never assigned inferential p-values.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from geroscience.analysis import bh_adjust


def source_stratified_composition(
    donors: pd.DataFrame, *, min_donors_per_group: int = 15,
    n_bootstrap: int = 2000, seed: int = 20261103,
) -> pd.DataFrame:
    """Source-specific AD-control difference in donor mean captured fractions.

    Independent donor resampling is stratified by the authentic diagnosis,
    separately within each original source. Bootstrap intervals describe the
    observed capture distribution; they are not prospective coverage claims.
    """
    if n_bootstrap < 100:
        raise ValueError("At least 100 deterministic donor-bootstrap draws required")
    required = {"source_original_donor", "source_disease_group", "source",
                "fraction_author_GPNMB", "n_source_microglial_cells", "n_author_GPNMB_cells"}
    if not required.issubset(donors):
        raise ValueError("Original donor composition/capture columns missing")
    if donors.source_original_donor.duplicated().any():
        raise ValueError("One original donor must contribute exactly one fraction")
    valid = donors.loc[donors.source_disease_group.isin(("AD", "Control"))].copy()
    if (valid.source.isna().any() or
            not np.isfinite(valid.fraction_author_GPNMB.to_numpy(dtype=float)).all() or
            not valid.fraction_author_GPNMB.between(0, 1).all()):
        raise ValueError("Missing or invalid source/proportion among strict AD-control donors")
    rows = []
    for source, data in valid.groupby("source", sort=True):
        a = data.loc[data.source_disease_group.eq("AD"), "fraction_author_GPNMB"].to_numpy(dtype=float)
        c = data.loc[data.source_disease_group.eq("Control"), "fraction_author_GPNMB"].to_numpy(dtype=float)
        row = {"source": str(source), "n_AD_original_donors": len(a),
               "n_Control_original_donors": len(c),
               "mean_AD_fraction": float(a.mean()) if len(a) else np.nan,
               "mean_Control_fraction": float(c.mean()) if len(c) else np.nan,
               "median_AD_fraction": float(np.median(a)) if len(a) else np.nan,
               "median_Control_fraction": float(np.median(c)) if len(c) else np.nan,
               "n_AD_zero_target_donors": int((a == 0).sum()),
               "n_Control_zero_target_donors": int((c == 0).sum()),
               "status": "ABSTAINED_INSUFFICIENT_BOTH_SOURCE_GROUPS",
               "reason": "Each source requires independent AD and Control donor support"}
        if len(a) >= min_donors_per_group and len(c) >= min_donors_per_group:
            rng = np.random.default_rng(seed)
            draws = np.empty(n_bootstrap, dtype=float)
            for i in range(n_bootstrap):
                draws[i] = rng.choice(a, size=len(a), replace=True).mean() - (
                    rng.choice(c, size=len(c), replace=True).mean())
            row.update(status="EXPLORATORY_WITHIN_ORIGINAL_SOURCE", reason="",
                       mean_fraction_AD_minus_Control=float(a.mean() - c.mean()),
                       bootstrap_ci95_low=float(np.quantile(draws, .025)),
                       bootstrap_ci95_high=float(np.quantile(draws, .975)),
                       p_welch_mean_difference_independent_donors=float(
                           stats.ttest_ind(a, c, equal_var=False).pvalue)
                       if np.var(a, ddof=1) + np.var(c, ddof=1) > 1e-15 else 1.0,
                       p_mannwhitney_independent_donors=float(stats.mannwhitneyu(a, c).pvalue),
                       n_donor_bootstrap_draws=n_bootstrap)
        rows.append(row)
    if not rows:
        raise ValueError("No original acquisition-source observations available")
    table = pd.DataFrame(rows)
    for p_column, q_column in (
        ("p_welch_mean_difference_independent_donors", "q_BH_all_testable_sources"),
        ("p_mannwhitney_independent_donors", "q_BH_mannwhitney_sensitivity"),
    ):
        table[q_column] = np.nan
        if p_column in table:
            mask = table[p_column].notna()
            if mask.any():
                table.loc[mask, q_column] = bh_adjust(table.loc[mask, p_column].to_numpy(dtype=float))
    table["interpretation_limit"] = (
        "Descriptive source-stratified capture fractions; not tissue prevalence, M3 identity, "
        "an age-adjusted effect, or a causal estimate")
    return table
