"""Publication figures from actually executed authentic donor-level results."""
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from geroscience.analysis import ROOT

RES, FIG = ROOT / "results", ROOT / "figures"

def save(fig, stem):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{stem}.png", dpi=230, bbox_inches="tight")
    plt.close(fig)

def protein():
    source = pd.read_csv(RES / "GSE264648_original_IMC_ROI_percentages.csv")
    cohort = pd.read_csv(RES / "GSE264648_original_IMC_donor_metadata.csv")
    by_donor = source.groupby("donor", as_index=False).mean(numeric_only=True).merge(cohort, on="donor")
    cols = ["IBA1_GLB1", "IBA1_p16", "IBA1_both"]
    labels = ["IBA1+ GLB1+", "IBA1+ p16+", "IBA1+ p16+GLB1+"]
    rng = np.random.default_rng(20261028)
    bootstrap = []
    fig, ax = plt.subplots(figsize=(8.2, 4.9))
    for i, (gene, label) in enumerate(zip(cols, labels)):
        for j, diagnosis in enumerate(("Control", "AD")):
            obs = by_donor.loc[by_donor.diagnosis == diagnosis, gene].to_numpy()
            x = i * 2.6 + j * .8
            ax.scatter(np.full(len(obs), x) + rng.uniform(-.13, .13, size=len(obs)),
                       obs, s=23, color=("#5e8fa7" if diagnosis == "Control" else "#c16a4a"),
                       alpha=.64, zorder=3,
                       label=f"{diagnosis} (n={len(obs)} independent donors)" if i == 0 else None)
            ax.plot([x-.22, x+.22], [obs.mean(), obs.mean()], color="black", lw=2.3)
        ad = by_donor.loc[by_donor.diagnosis == "AD", gene].to_numpy()
        ct = by_donor.loc[by_donor.diagnosis == "Control", gene].to_numpy()
        sample = rng.choice(ad, (5000, len(ad)), replace=True).mean(axis=1) - rng.choice(
            ct, (5000, len(ct)), replace=True).mean(axis=1)
        bootstrap.append({"original_source_marker": gene, "n_AD": len(ad), "n_Control": len(ct),
                          "AD_minus_Control_percentage_points": float(ad.mean() - ct.mean()),
                          "bootstrap_95CI_low": float(np.quantile(sample, .025)),
                          "bootstrap_95CI_high": float(np.quantile(sample, .975)),
                          "resampling_unit": "genuine independent donor; 5000 bootstrap resamples"})
    ax.set_xticks(np.arange(len(labels)) * 2.6 + .4, labels)
    ax.set_ylabel("Original imaging mass cytometry marker-positive (%)")
    ax.set_title("GSE264648 IMC protein: genuine independent donors, not SEA-AD M3")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=.19)
    fig.tight_layout()
    save(fig, "Fig21_Fancy_p16_GLB1_IMC_donor")
    pd.DataFrame(bootstrap).to_csv(RES / "GSE264648_IMC_donor_bootstrap95CI.csv", index=False)

def regional():
    scored = pd.read_csv(RES / "GSE160936_putative_microglia_signature_scores.csv")
    meta = pd.read_csv(RES / "GSE160936_original_GEO_12donor_24region_metadata.csv")
    joined = scored.merge(meta, left_on="library", right_on="gsm", validate="many_to_one")
    donors = joined.groupby(["donor", "signature"], as_index=False).agg(
        mean_score=("score", "mean"), mean_ptau=("ptau", "mean"))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, name, c in zip(axes, ("M3_up", "SenMayo"), ("#1c789e", "#a35a72")):
        sub = donors.loc[donors.signature == name]
        ax.scatter(sub.mean_ptau, sub.mean_score, color=c, alpha=.85, s=52)
        rho = sub[["mean_ptau", "mean_score"]].corr(method="spearman").iloc[0, 1]
        ax.set_title(f"{name}: 12 donors; rho={rho:.2f}")
        ax.set_xlabel("Mean source regional pTau positivity")
        ax.set_ylabel("Transported program z-score")
        ax.grid(alpha=.2)
    fig.suptitle("GSE160936: donor-level means across 2 regions; between-donor, not within-donor evidence")
    fig.tight_layout()
    save(fig, "Fig22_GSE160936_regional_tau_program")

def human_lineages():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    groups = ["nd apoe 33", "ad apoe 33", "ad apoe 44"]
    labels = ["Control APOE3/3", "AD APOE3/3", "AD APOE4/4"]
    rng = np.random.default_rng(261028)
    for ax, lineage in zip(axes, ("microglia", "astrocytes")):
        data = pd.read_csv(RES / f"GSE254205_human_{lineage}_patient_program_scores.csv")
        sub = data.loc[data.signature == "M3_up"]
        for x, group in enumerate(groups):
            values = sub.loc[sub.original_group == group, "score"].to_numpy()
            ax.scatter(np.full(len(values), x) + rng.uniform(-.13, .13, size=len(values)),
                       values, color=["#547a94", "#cc8957", "#a94f59"][x], s=44, alpha=.85)
            if len(values):
                ax.plot([x-.23, x+.23], [np.median(values)]*2, color="#333333", lw=2.0)
        ax.set_title(f"Putative {lineage}: {sub.library.nunique()} donors")
        ax.set_xticks(range(len(groups)), labels, rotation=14, ha="right")
        ax.grid(axis="y", alpha=.17)
    axes[0].set_ylabel("Transported frozen SEA-AD M3-up RNA program z-score")
    fig.suptitle("GSE254205: 26 original donors, M3 gene program NOT transferred subtype labels\n"
                 "All clinical contrasts are exploratory; see BH FDR in results CSV")
    fig.tight_layout()
    save(fig, "Fig23_GSE254205_human_M3_lineage_specificity")

def stimuli():
    data = pd.read_csv(RES / "GSE249315_donor_region_paired_stimuli.csv")
    signature = ["M3_up", "M3_down", "DAM19", "SenMayo", "Reactome_SASP"]
    stimulus = ["LPS", "IFNgamma", "R848", "DEX", "IL4", "ATP"]
    z = np.full((len(signature), len(stimulus)), np.nan)
    n = {}
    for i, sig in enumerate(signature):
        for j, stim in enumerate(stimulus):
            row = data.loc[(data.signature == sig) & (data.stimulus == stim)]
            if len(row) == 1:
                z[i,j] = row.mean_stim_minus_unstim.iloc[0]
                n[stim] = int(row.n_paired_donor_label_clusters.iloc[0])
    fig, ax = plt.subplots(figsize=(8.9, 4.6))
    im = ax.imshow(np.ma.masked_invalid(z), aspect="auto", cmap="PuOr_r", vmin=-.6, vmax=.6)
    ax.set_xticks(range(len(stimulus)), [f"{s}\n(n={n.get(s,0)})" for s in stimulus])
    ax.set_yticks(range(len(signature)), signature)
    ax.set_title("GSE249315: original paired stimulation; sample n = matched textual donor IDs")
    fig.colorbar(im, ax=ax, shrink=.8, label="Mean within-unit program-score change")
    for i in range(len(signature)):
        for j in range(len(stimulus)):
            if np.isfinite(z[i,j]):
                row = data.loc[(data.signature == signature[i]) & (data.stimulus == stimulus[j])]
                q = float(row.q_BH_all_stimuli_signatures.iloc[0])
                flag = "*" if q < .05 else ""
                ax.text(j, i, f"{z[i,j]:+.2f}{flag}\nq={q:.2g}", ha="center", va="center",
                        fontsize=9, color="#222222")
    ax.set_xlabel("* BH FDR < 0.05 (all stimulus × signature tests); original count estimates may be fractional")
    fig.tight_layout()
    save(fig, "Fig24_GSE249315_inflammation_response")

def main():
    protein()
    regional()
    human_lineages()
    stimuli()
    print("Real GEO and protein source evidence: external-evidence analysis figures 21–24 saved as PDF/PNG.")

if __name__ == "__main__":
    main()
