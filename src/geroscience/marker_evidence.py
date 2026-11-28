"""Fixed biological-marker audit against genuine source MTG edgeR results.

SenMayo is an RNA program, not a cellular senescence diagnosis.  This audit
reports *all* listed interpretable markers regardless of effect direction,
including undetected genes and DAM-confounded markers.  It never retrains,
reselects, or changes the original QLF statistical test.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from geroscience.analysis import ROOT


RES = ROOT / "results"

# These are biological interpretation groups, not a new scored gene signature.
# All genes are reported.  In particular, GLB1 RNA is not SA-beta-gal activity.
MARKER_FAMILIES: dict[str, tuple[str, ...]] = {
    "cell_cycle_arrest_context": ("CDKN2A", "CDKN1A", "RB1", "TP53"),
    "lysosomal_and_nuclear_context": ("GLB1", "LMNB1", "LAMP1"),
    "inflammatory_SASP_nonspecific": ("IL1B", "IL6", "CXCL8", "SERPINE1"),
    "microglial_DAM_activation_context": ("GPNMB", "LPL", "APOE", "TREM2", "SPP1", "TYROBP"),
}


def make_marker_audit(qlf: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    required = {"gene", "logFC", "F", "PValue", "FDR"}
    if not required <= set(qlf):
        raise ValueError("Original source edgeR QLF gene statistics missing")
    if qlf.gene.isna().any() or qlf.gene.duplicated().any():
        raise ValueError("Original source edgeR QLF gene names missing or duplicated")
    if not np.isfinite(qlf.logFC.to_numpy(dtype=float)).all():
        raise ValueError("Invalid source edgeR log2 effects")
    if not qlf.FDR.between(0, 1).all() or not qlf.PValue.between(0, 1).all():
        raise ValueError("Invalid source-wide QLF probabilities")
    groups = [dict(family=family, gene=gene)
              for family, genes in MARKER_FAMILIES.items() for gene in genes]
    if len({item["gene"] for item in groups}) != len(groups):
        raise ValueError("Canonical-marker list has duplicated genes")
    ordered = pd.DataFrame(groups)
    source = qlf[["gene", "logFC", "F", "PValue", "FDR"]].copy()
    frame = ordered.merge(source, how="left", on="gene", validate="one_to_one")
    frame["gene_tested_by_original_QLF"] = frame.logFC.notna()
    frame["direction_M3_vs_other"] = np.select(
        [frame.logFC.gt(0), frame.logFC.lt(0)], ["up", "down"], default="not_tested_or_zero")
    frame["genome_wide_FDR_lt_0_05"] = frame.FDR.lt(.05).fillna(False)
    frame["measured_effect_log2FC"] = frame.pop("logFC")
    frame["original_QLF_F"] = frame.pop("F")
    frame["original_QLF_p"] = frame.pop("PValue")
    frame["original_transcriptome_BH_FDR"] = frame.pop("FDR")
    frame["interpretation"] = frame.family.map({
        "cell_cycle_arrest_context": "RNA expression alone cannot demonstrate irreversible cell-cycle arrest",
        "lysosomal_and_nuclear_context": "GLB1 mRNA is not a SA-beta-gal enzyme activity measurement",
        "inflammatory_SASP_nonspecific": "Inflammation is not a senescence-specific phenotype",
        "microglial_DAM_activation_context": "Disease-associated activation may explain this expression",
    })
    cdkn2a = frame.set_index("gene").loc["CDKN2A"]
    cdkn1a = frame.set_index("gene").loc["CDKN1A"]
    summary = {
        "source": "Original real SEA-AD MTG M3-versus-Other donor-paired edgeR QLF (full source gene universe)",
        "n_prespecified_markers": len(frame),
        "n_qlf_tested_markers": int(frame.gene_tested_by_original_QLF.sum()),
        "n_qlf_untested_markers": int((~frame.gene_tested_by_original_QLF).sum()),
        "n_qlf_significant_up": int((frame.genome_wide_FDR_lt_0_05 & frame.measured_effect_log2FC.gt(0)).sum()),
        "n_qlf_significant_down": int((frame.genome_wide_FDR_lt_0_05 & frame.measured_effect_log2FC.lt(0)).sum()),
        "CDKN2A": _status(cdkn2a),
        "CDKN1A": _status(cdkn1a),
        "inference": "CANONICAL_MARKERS_TRANSCRIPTOMIC_ONLY; no same-cell p16/p21 protein, SA-beta-gal activity, or durable growth arrest demonstration",
        "selection_rule": "Post hoc fixed interpretive panel, not preregistered confirmation; every listed marker retained irrespective of effect, p-value, or detectability",
    }
    return frame, summary


def _status(row: pd.Series) -> dict:
    if not bool(row.gene_tested_by_original_QLF):
        return {"tested": False, "log2FC": None, "genome_wide_FDR": None}
    return {"tested": True, "log2FC": float(row.measured_effect_log2FC),
            "genome_wide_FDR": float(row.original_transcriptome_BH_FDR)}


def main() -> None:
    path = RES / "MTG_M3_vs_other_donor_paired_edger_QLF.csv.gz"
    if not path.is_file():
        raise FileNotFoundError("Original source QLF absent. Run make edger-paired; no imputed marker effects")
    frame, summary = make_marker_audit(pd.read_csv(path))
    RES.mkdir(exist_ok=True)
    frame.to_csv(RES / "canonical_senescence_DAM_marker_audit.csv", index=False)
    (RES / "canonical_marker_provenance.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
