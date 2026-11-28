"""Caption-free publication panel for a fixed contextual marker list."""
from __future__ import annotations

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from geroscience.analysis import ROOT


def main() -> None:
    source = ROOT / "results/canonical_senescence_DAM_marker_audit.csv"
    if not source.is_file():
        raise FileNotFoundError("Original predeclared QLF marker audit missing; make marker-evidence")
    data = pd.read_csv(source)
    if data.gene.duplicated().any() or data.empty:
        raise ValueError("Invalid original gene identities in canonical marker table")
    fig, ax = plt.subplots(figsize=(10.2, 7.2))
    index = np.arange(len(data))
    measurable = data.gene_tested_by_original_QLF.astype(bool).to_numpy()
    significant = data.genome_wide_FDR_lt_0_05.astype(bool).to_numpy()
    effects = data.measured_effect_log2FC.to_numpy(dtype=float)
    ax.axvline(0, color="#888", lw=1, ls="--")
    for keep, color, label in ((measurable & significant & (effects > 0), "#c47b47", "BH FDR < 0.05, M3 up"),
                               (measurable & significant & (effects < 0), "#316a91", "BH FDR < 0.05, M3 down"),
                               (measurable & ~significant, "#929292", "Not significant")):
        ax.scatter(effects[keep], index[keep], s=54, color=color, label=label, zorder=3)
    untested = ~measurable
    if untested.any():
        ax.scatter(np.zeros(untested.sum()), index[untested], marker="x", s=55,
                   c="#333", label="Not tested by original QLF")
    ax.set_yticks(index, data.gene)
    ax.invert_yaxis()
    ax.set_xlabel("Original donor-paired M3 − Other edgeR QLF log2 fold change")
    ax.set_ylabel("Contextual markers (RNA; no protein/SA-β-gal assay)")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2,
              frameon=False, fontsize=9)
    ax.grid(axis="x", alpha=.13)
    ax.tick_params(axis="y", length=0)
    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim())
    ax2.set_yticks(index)
    ax2.set_yticklabels([f"q={q:.2g}" if np.isfinite(q) else "not tested"
                         for q in data.original_transcriptome_BH_FDR], fontsize=8)
    ax2.set_ylabel("Original transcriptome-wide QLF BH FDR")
    # Thin dividers indicate biological groups; whole interpretation resides
    # in an external figure legend rather than a manuscript-incompatible title.
    changes = np.flatnonzero(data.family.to_numpy()[1:] != data.family.to_numpy()[:-1])
    for at in changes:
        ax.axhline(at + .5, color="#d9d9d9", lw=.8)
    fig.tight_layout()
    output = ROOT / "figures"
    output.mkdir(exist_ok=True)
    for suffix, kwargs in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(output / f"Fig31_senescence_DAM_markers.{suffix}",
                    bbox_inches="tight", **kwargs)
    plt.close(fig)
    print(f"Saved authentic source QLF contextual marker panel ({len(data)} fixed genes)")


if __name__ == "__main__":
    main()
