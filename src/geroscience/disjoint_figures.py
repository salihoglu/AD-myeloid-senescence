"""Journal-style source donor effect forest; captions are separate from panels."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from geroscience.analysis import ROOT


def main() -> None:
    table = pd.read_csv(ROOT / "results/disjoint_donor_tests.csv")
    order = ["SenMayo_full", "SenMayo_unique", "DAM19_full", "DAM19_unique"]
    frame = table.set_index("signature").reindex(order)
    if frame[["mean_M3_minus_other", "ci95_low", "ci95_high"]].isna().any().any():
        raise ValueError("Source disjoint-program analysis donor statistics missing from figure; refuse incomplete panel")
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    y = np.arange(len(frame))[::-1]
    mean = frame.mean_M3_minus_other.to_numpy(dtype=float)
    lo, hi = frame.ci95_low.to_numpy(dtype=float), frame.ci95_high.to_numpy(dtype=float)
    for idx, (effect, lower, upper) in enumerate(zip(mean, lo, hi)):
        color = "#1b6778" if "DAM" in order[idx] else "#9b5c38"
        ax.errorbar(effect, y[idx], xerr=np.array([[effect-lower], [upper-effect]]),
                    fmt="o", capsize=4, color=color, markersize=6, lw=1.7)
    ax.axvline(0, color="#333333", ls="--", lw=1)
    ax.set_yticks(y, labels=["SenMayo (all)", "SenMayo (DAM-disjoint)",
                             "DAM19 (all)", "DAM19 (SenMayo-disjoint)"])
    ax.set_xlabel("Donor-paired M3 − Other (pooled logCPM gene-z units)")
    ax.grid(axis="x", alpha=.15)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    for fmt in ("pdf", "png", "tiff"):
        fig.savefig(out / f"Fig32_disjoint_SenMayo_DAM_donor_effects.{fmt}",
                    dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
