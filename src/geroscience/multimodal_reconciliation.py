"""Triangulate paired program scores, competitive CAMERA and self-contained fry.

These tests have distinct null hypotheses. A significant negative mean of
within-donor z-scores need not agree with competitive rank enrichment: CAMERA
tests whether a set is *more* regulated than background, not whether mean
program activity is above zero. A discrepancy is retained and audited.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from geroscience.analysis import ROOT, bh_adjust
from geroscience.state_crossfit import COUNTS, DESIGN, donor_pair_indices


RES = ROOT / "results"
PAIRED = RES / "M3_vs_other_paired_senescence_signatures.csv"
CAMERA = RES / "MTG_M3_edger_camera_gene_set_enrichment.csv"
FRY = RES / "MTG_M3_edger_fry_selfcontained.csv"

ALIAS = {"DAM19": "DAM_activation_candidate_19_genes",
         "Reactome_Cellular_Senescence": "Reactome_Cellular_Senescence",
         "Reactome_DNA_Damage_Senescence": "Reactome_DNA_Damage_Senescence",
         "Reactome_SASP": "Reactome_SASP",
         "SenMayo": "SenMayo"}


def mtg_only_restandardized(counts: pd.DataFrame, meta: pd.DataFrame,
                            signatures: dict[str, set[str]],
                            tested_genes: set[str]) -> pd.DataFrame:
    """Align original MTG UMI sample universe to edgeR, no multi-region scaling.

    This is a score sensitivity, NOT an alternative source count-based QLF.
    Every donor has exactly two matched source classes; no external leakage.
    """
    names, mi, oi = donor_pair_indices(meta, counts.columns)
    raw = counts.to_numpy(dtype=float)
    depth = raw.sum(axis=0)
    if (depth <= 0).any() or (raw < 0).any():
        raise ValueError("Invalid real original MTG RNA library counts")
    x = np.log2(raw / depth[None, :] * 1e6 + 1)
    genes = counts.index.to_numpy(dtype=str)
    score_rows = []
    for signature, expected in signatures.items():
        indices = np.flatnonzero(np.isin(genes, list(expected & tested_genes)))
        if len(indices) < 10:
            raise ValueError(f"Insufficient filtered original MTG program genes: {signature}")
        features = x[indices]
        std = features.std(axis=1, ddof=1)
        keep = std > 1e-8
        if keep.sum() < 10:
            raise ValueError("Only nonconstant source MTG genes count")
        z = (features[keep] - features[keep].mean(axis=1, keepdims=True)) / std[keep, None]
        program = z.mean(axis=0)
        diff = program[mi] - program[oi]
        effect = float(diff.mean())
        p = float(stats.ttest_1samp(diff, 0).pvalue)
        score_rows.append({"signature": signature, "mtg_only_paired_mean_zscore": effect,
                           "mtg_only_paired_p": p,
                           "mtg_only_n_QLF_filtered_set_genes": int(keep.sum()),
                           "mtg_only_n_original_paired_donors": len(names)})
    out = pd.DataFrame(score_rows)
    out["mtg_only_paired_FDR"] = bh_adjust(out.mtg_only_paired_p.to_numpy())
    return out


def reconcile(paired: pd.DataFrame, camera: pd.DataFrame,
              fry: pd.DataFrame | None = None) -> pd.DataFrame:
    for field in ("donor", "region", "signature", "m3_minus_other_zscore", "n_covered"):
        if field not in paired:
            raise ValueError(f"Missing original paired donor field: {field}")
    for field in ("signature", "Direction", "PValue", "FDR", "NGenes"):
        if field not in camera:
            raise ValueError(f"Missing original CAMERA field: {field}")
    if camera.signature.duplicated().any():
        raise ValueError("Original CAMERA gene-set table has duplicate signatures")
    original = paired.loc[paired.region.eq("MTG")]
    if original.duplicated(["donor", "signature"]).any():
        raise ValueError("Repeated source donor within MTG program")
    rows = []
    for alias, source in ALIAS.items():
        scores = original.loc[original.signature == source].copy()
        test = camera.loc[camera.signature == alias]
        if len(test) != 1:
            raise ValueError(f"Original CAMERA missing {alias}")
        values = scores.m3_minus_other_zscore.dropna().to_numpy(dtype=float)
        if len(values) < 35:
            raise ValueError("Insufficient independent source MTG donors")
        entry = test.iloc[0]
        effect = values.mean()
        sd = values.std(ddof=1)
        t = stats.ttest_1samp(values, 0)
        row = {
            "signature": alias, "score_source_name": source,
            "n_original_paired_donors": len(values),
            "mean_M3_minus_other_zscore": effect,
            "paired_zscore_95CI_low": effect - stats.t.ppf(.975, len(values)-1) * sd / np.sqrt(len(values)),
            "paired_zscore_95CI_high": effect + stats.t.ppf(.975, len(values)-1) * sd / np.sqrt(len(values)),
            "paired_score_p": float(t.pvalue),
            "n_source_score_genes_covered": int(scores.n_covered.median()),
            "camera_competitive_direction": str(entry.Direction),
            "camera_competitive_PValue": float(entry.PValue),
            "camera_competitive_FDR": float(entry.FDR),
            "n_camera_tested_genes": int(entry.NGenes),
            "discordance_direction": ("YES" if (effect > 0) != (str(entry.Direction).lower() == "up") else "NO"),
            "biological_interpretation": "DISTINCT_NULLS: paired standardized gene score versus competitive CAMERA relative to transcriptome background",
        }
        if fry is not None:
            sub = fry.loc[fry.signature == alias]
            if len(sub) != 1:
                raise ValueError(f"Self-contained fry missing gene set {alias}")
            row["fry_selfcontained_direction"] = str(sub.iloc[0].Direction)
            row["fry_selfcontained_PValue"] = float(sub.iloc[0].PValue)
            row["fry_selfcontained_FDR"] = float(sub.iloc[0].FDR)
        rows.append(row)
    result = pd.DataFrame(rows)
    result["paired_score_BH_FDR"] = bh_adjust(result.paired_score_p.to_numpy())
    return result


def main() -> None:
    if not CAMERA.is_file():
        raise FileNotFoundError("Missing edgeR/CAMERA source result. Execute 'make edger-paired' after original SEA-AD donor pseudobulk; no stand-in result is permitted.")
    paired = pd.read_csv(PAIRED)
    competitive = pd.read_csv(CAMERA)
    selfcontained = pd.read_csv(FRY) if FRY.is_file() else None
    out = reconcile(paired, competitive, selfcontained)
    qlf_path = RES / "MTG_M3_vs_other_donor_paired_edger_QLF.csv.gz"
    if qlf_path.is_file() and COUNTS.is_file() and DESIGN.is_file():
        from geroscience.source_signatures import programs
        qlf = pd.read_csv(qlf_path)
        genes = set(qlf.gene.astype(str))
        scores = mtg_only_restandardized(pd.read_csv(COUNTS, sep="\t", index_col=0),
                                         pd.read_csv(DESIGN), programs(), genes)
        out = out.merge(scores, on="signature", validate="one_to_one")
        out["source_MTG_restandardization_changes_sign"] = np.where(
            np.sign(out.mean_M3_minus_other_zscore) != np.sign(out.mtg_only_paired_mean_zscore),
            "YES", "NO")
    out.to_csv(RES / "MTG_score_CAMERA_fry_direction_reconciliation.csv", index=False)
    summary = {
        "claim": "Score/CAMERA opposing directions are not reconciled by choosing the favorable test; estimands differ",
        "n_tests": len(out),
        "n_direction_discordant": int(out.discordance_direction.eq("YES").sum()),
        "competing_inference": "Donor-paired mean standardized expression, competitive relative enrichment, self-contained differential-expression enrichment",
        "fry_available": selfcontained is not None,
        "MTG_only_restandardization_executed": "mtg_only_paired_FDR" in out,
        "source_scaling_note": "Original source-discovery analysis donor score was gene-zscored over pooled 10-region source M3+Other libraries, then restricted to MTG donors; edgeR/CAMERA use MTG-only pseudobulk and expression filtering. robustness analysis recomputes gene-zscores on original MTG-only tested UMI gene universe.",
        "limitations": "Unadjusted signatures are transcriptomic proxies, not p16/p21 or cessation of proliferation",
    }
    (RES / "senmayo_camera_discordance_audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
