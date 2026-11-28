"""Donor-held-out M3 marker validation on *original* SEA-AD integer UMIs.

The discovery markers in source-discovery analyses came from the same donors used to display
M3 versus Other expression. This module reselects markers in training donors
only, then evaluates the held-out donors. It is INTERNAL validation, never
an independent external GEO cohort or evidence of true senescence.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold

from geroscience.analysis import ROOT, bh_adjust

RES = ROOT / "results"
COUNTS = ROOT / "data/processed/seaad_MTG_M3_other_raw_UMIs.tsv.gz"
DESIGN = RES / "seaad_MTG_M3_other_design.csv"


def fold_markers(train_diff: np.ndarray, genes: np.ndarray,
                 max_per_direction: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Paired DE marker selection strictly from the training donors."""
    if train_diff.ndim != 2 or len(train_diff) < 25:
        raise ValueError("Too few original independent training donors")
    effect = train_diff.mean(axis=0)
    with np.errstate(invalid="ignore"):
        p = stats.ttest_1samp(train_diff, 0, axis=0).pvalue
    p = np.where(np.isfinite(p), p, 1.0)
    q = bh_adjust(p)
    allowed = (q < .05) & np.isfinite(effect) & (np.abs(effect) > .5)
    allowed &= ~pd.Series(genes).str.match(r"^(MT-|RPS|RPL)").to_numpy()
    positive = np.flatnonzero(allowed & (effect > 0))
    negative = np.flatnonzero(allowed & (effect < 0))
    up = positive[np.argsort(-effect[positive])[:max_per_direction]]
    down = negative[np.argsort(effect[negative])[:max_per_direction]]
    if len(up) < 10 or len(down) < 10:
        raise ValueError("Insufficient source discovery genes within training donors")
    return up, down


def donor_pair_indices(meta: pd.DataFrame, columns: pd.Index) -> tuple[list[str], np.ndarray, np.ndarray]:
    required = {"sample_id", "donor", "state_class", "region"}
    if not required <= set(meta):
        raise ValueError("Original paired metadata lacks required fields")
    if meta.sample_id.duplicated().any() or not columns.is_unique:
        raise ValueError("Duplicate source library identifiers")
    if set(columns) != set(meta.sample_id):
        raise ValueError("Counts columns do not match source donor metadata")
    if not (meta.region == "MTG").all():
        raise ValueError("Cross-region donors cannot enter MTG discovery")
    mapping = {s: i for i, s in enumerate(columns)}
    donor_names, mi, oi = [], [], []
    for donor, group in meta.groupby("donor", sort=True):
        if len(group) != 2 or set(group.state_class) != {"M3", "Other"}:
            raise ValueError("Source MTG donor does not have exactly two state profiles")
        donor_names.append(str(donor))
        mi.append(mapping[str(group.loc[group.state_class == "M3", "sample_id"].iloc[0])])
        oi.append(mapping[str(group.loc[group.state_class == "Other", "sample_id"].iloc[0])])
    if len(donor_names) < 50:
        raise ValueError("Unexpectedly few real MTG paired donors")
    return donor_names, np.asarray(mi), np.asarray(oi)


def crossfit(counts: pd.DataFrame, meta: pd.DataFrame, folds: int = 5,
             seed: int = 20261029) -> tuple[pd.DataFrame, pd.DataFrame]:
    genes = counts.index.astype(str).to_numpy()
    if not counts.index.is_unique or (counts.to_numpy() < 0).any():
        raise ValueError("Original source gene identities/counts invalid")
    if not np.allclose(counts, np.rint(counts)):
        raise ValueError("Only unmodified original integer UMIs accepted")
    donors, mi, oi = donor_pair_indices(meta, counts.columns)
    values = counts.to_numpy(dtype=float)
    sizes = values.sum(axis=0)
    if (sizes <= 0).any():
        raise ValueError("Zero-depth source library")
    logcpm = np.log2(values / sizes[None, :] * 1e6 + .5)
    differences = (logcpm[:, mi] - logcpm[:, oi]).T
    rows, folds_out = [], []
    for fold, (training, heldout) in enumerate(KFold(n_splits=folds, shuffle=True,
                                                     random_state=seed).split(donors), start=1):
        up, down = fold_markers(differences[training], genes)
        # Reference mean/scale are learned only from TRAINING libraries.
        train_cols = np.r_[mi[training], oi[training]]
        mu = logcpm[:, train_cols].mean(axis=1)
        sd = logcpm[:, train_cols].std(axis=1, ddof=1)
        sd = np.where(sd > 1e-8, sd, 1)
        selected = np.r_[up, down]
        sign = np.r_[np.ones(len(up)) / len(up), -np.ones(len(down)) / len(down)]
        weighted = sign / sd[selected]
        for j in heldout:
            score_m3 = np.dot(weighted, logcpm[selected, mi[j]] - mu[selected])
            score_other = np.dot(weighted, logcpm[selected, oi[j]] - mu[selected])
            rows.append({"fold": fold, "donor": donors[j], "heldout_M3_score": score_m3,
                         "heldout_other_score": score_other,
                         "heldout_paired_delta": score_m3 - score_other,
                         "n_source_selected_up": len(up), "n_source_selected_down": len(down)})
        folds_out.append({"fold": fold, "n_training_donors": len(training),
                          "n_heldout_donors": len(heldout),
                          "n_training_selected_up": len(up),
                          "n_training_selected_down": len(down),
                          "heldout_mean_paired_delta": np.mean([r["heldout_paired_delta"]
                                     for r in rows if r["fold"] == fold])})
    out = pd.DataFrame(rows)
    if out.donor.nunique() != len(donors) or out.donor.duplicated().any():
        raise ValueError("Held-out scores must contain exactly one record per donor")
    return out, pd.DataFrame(folds_out)


def main() -> None:
    if not COUNTS.exists() or not DESIGN.exists():
        raise FileNotFoundError("Run make state to regenerate authentic SEA-AD MTG UMIs")
    counts = pd.read_csv(COUNTS, sep="\t", index_col=0)
    meta = pd.read_csv(DESIGN)
    output, folds = crossfit(counts, meta)
    RES.mkdir(exist_ok=True)
    output.to_csv(RES / "M3_heldout_donor_scores.csv", index=False)
    folds.to_csv(RES / "M3_heldout_fold_audit.csv", index=False)
    p = float(stats.wilcoxon(output.heldout_paired_delta).pvalue)
    summary = {"design": "5-fold original donor-held-out re-discovery (not external replication)",
               "n_original_independent_heldout_donors": len(output),
               "positive_heldout_fraction": float((output.heldout_paired_delta > 0).mean()),
               "mean_heldout_paired_delta": float(output.heldout_paired_delta.mean()),
               "p_wilcoxon_heldout": p,
               "leakage_guard": "gene selection and gene normalization computed only on training donors"}
    (RES / "M3_discovery_validation_audit.json").write_text(
        json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
