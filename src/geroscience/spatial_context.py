"""Real SEA-AD MTG MERFISH cell-state spatial and matched pathology analysis.

The original MTG 2024-12-11 spatial atlas has source-authenticated cell
coordinates and supertype annotations. Its stained pathology sections are
adjacent material: NO plaque/tau distance or single-cell colocalization is
claimed unless a registered plaque mask is actually present (it is not).
"""
from __future__ import annotations

import json

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from geroscience.analysis import ROOT, bh_adjust
from geroscience.sparse_h5ad import decode_h5ad_field
from geroscience.pathology_associations import pathology_table

SOURCE = ROOT / "data/external/SEAAD_MTG_MERFISH.2024-12-11.h5ad"
M3 = "Micro-PVM_3-SEAAD"
REF = "Micro-PVM_2"


def run() -> None:
    if not SOURCE.is_file():
        raise FileNotFoundError("Download 2024-12-11 SEA-AD public MTG spatial AnnData")
    with h5py.File(SOURCE, "r") as file:
        orig = file["obs"]
        donor = decode_h5ad_field(orig, "Donor ID")
        supertype = decode_h5ad_field(orig, "Supertype")
        section = decode_h5ad_field(orig, "Section")
        if len(donor) != 1_887_729 or len(set(donor)) != 27:
            raise ValueError("Original MTG SEA-AD spatial atlas unexpectedly changed")
        if "spatial" not in file["obsm"] or file["obsm/spatial"].shape != (len(donor), 2):
            raise ValueError("The original MERFISH spatial coordinate metadata is missing")
        if M3 not in set(supertype) or REF not in set(supertype):
            raise ValueError("Source spatial cell supertype mapping is incompatible with SEA-AD")
        # 1.9 million × 180 matrix is intentionally NOT loaded/densified.
        frame = pd.DataFrame({"donor": donor, "section": section, "supertype": supertype})
    spatial_micro = frame.loc[frame.supertype.str.startswith("Micro-PVM")].copy()
    counts = pd.crosstab([spatial_micro.donor, spatial_micro.section],
                         spatial_micro.supertype).reset_index()
    total = frame.groupby(["donor", "section"], observed=True).size().rename("all_cells").reset_index()
    counts = counts.merge(total, on=["donor", "section"], validate="one_to_one")
    micro_cols = [c for c in counts if c.startswith("Micro-PVM")]
    counts["all_micro"] = counts[micro_cols].sum(axis=1)
    counts["m3_fraction_within_micro"] = counts[M3] / counts.all_micro
    counts["m3_vs_m2_logratio"] = np.log((counts[M3] + .5) / (counts[REF] + .5))
    counts.to_csv(ROOT / "results/spatial_MTG_section_source_counts.csv", index=False)
    donor_counts = counts.groupby("donor", as_index=False)[micro_cols + ["all_cells", "all_micro"]].sum()
    donor_counts["spatial_m3_fraction"] = donor_counts[M3] / donor_counts.all_micro
    donor_counts["spatial_m3_m2_logratio"] = np.log((donor_counts[M3] + .5) /
                                               (donor_counts[REF] + .5))
    donor_counts["spatial_micro_fraction_among_cells"] = donor_counts.all_micro / donor_counts.all_cells
    qnp = pathology_table()
    qnp = qnp.loc[qnp.region == "MTG"].copy()
    # Observational donor-level tissue aggregate only; never treat sections as
    # distinct people or as pixel-aligned plaque measurements.
    matched = donor_counts.merge(qnp, on="donor", validate="one_to_one")
    clinical = pd.read_csv(ROOT / "results/seaad_micro_donor_region_metadata.csv")
    clinical = clinical.loc[clinical.region == "MTG", ["donor", "age", "sex", "apoe_e4_dosage"]]
    matched = matched.merge(clinical, on="donor", validate="one_to_one")
    if len(matched) != 27 or matched.donor.nunique() != 27:
        raise ValueError("MTG MERFISH/2026 QNP matched donor count was not verified")
    matched.to_csv(ROOT / "results/spatial_MTG_27_donors_vs_pathology.csv", index=False)
    models = []
    for response in ("spatial_m3_m2_logratio", "spatial_micro_fraction_among_cells"):
        for term, pathology in (("at8", "at8_percent"), ("abeta", "abeta_percent")):
            observations = matched.dropna(subset=[pathology, "age", "sex", "apoe_e4_dosage"]).copy()
            observations["log_path"] = np.log1p(observations[pathology].to_numpy(dtype=float))
            fit = smf.ols(f"{response} ~ log_path + age + C(sex) + apoe_e4_dosage",
                          data=observations).fit(cov_type="HC3")
            low, high = fit.conf_int().loc["log_path"]
            models.append({"response": response, "pathology": term,
                           "n_original_donors": int(fit.nobs), "beta": fit.params["log_path"],
                           "ci_low": low, "ci_high": high, "p_hc3": fit.pvalues["log_path"],
                           "scope": "MTG donor-level histology & MERFISH, no registered plaque masks"})
    tests = pd.DataFrame(models)
    tests["q_four_models"] = bh_adjust(tests.p_hc3.to_numpy())
    tests.to_csv(ROOT / "results/spatial_MTG_pathology_associations.csv", index=False)
    # Simultaneous tau/amyloid model avoids presenting two marginal
    # coefficients as mutually independent. With 27 donors, report LOO range.
    both = matched.dropna(subset=["at8_percent", "abeta_percent", "age",
                                  "sex", "apoe_e4_dosage"]).copy()
    both["log_tau"] = np.log1p(both.at8_percent)
    both["log_abeta"] = np.log1p(both.abeta_percent)
    full_form = "spatial_m3_m2_logratio ~ log_tau + log_abeta + age + C(sex) + apoe_e4_dosage"
    adjusted = smf.ols(full_form, data=both).fit(cov_type="HC3")
    sensitivity = []
    for term in ("log_tau", "log_abeta"):
        low, high = adjusted.conf_int().loc[term]
        loo = []
        for excluded in both.donor:
            subset = both.loc[both.donor != excluded]
            loo.append(float(smf.ols(full_form, data=subset).fit().params[term]))
        sensitivity.append({"predictor": term, "n_donors": int(adjusted.nobs),
                            "beta": adjusted.params[term], "ci_low": low, "ci_high": high,
                            "p_hc3": adjusted.pvalues[term],
                            "leave_one_donor_out_min_beta": float(min(loo)),
                            "leave_one_donor_out_max_beta": float(max(loo))})
    adjusted_table = pd.DataFrame(sensitivity)
    adjusted_table["q_two_joint_terms"] = bh_adjust(adjusted_table.p_hc3.to_numpy())
    adjusted_table.to_csv(ROOT / "results/spatial_MTG_joint_pathology_LOO.csv", index=False)
    rna = pd.read_csv(ROOT / "results/seaad_immune_captured_subtype_counts.csv")
    rna = rna.loc[rna.region == "MTG", ["donor", M3, REF]]
    rna["RNA_M3_M2_logratio"] = np.log((rna[M3] + .5) / (rna[REF] + .5))
    concordance = matched.merge(rna[["donor", "RNA_M3_M2_logratio"]],
                                on="donor", validate="one_to_one")
    rho, p = stats.spearmanr(concordance.spatial_m3_m2_logratio,
                             concordance.RNA_M3_M2_logratio)
    pd.DataFrame([{"n_donors_same_SEAAD_cohort": len(concordance), "spearman_rho": rho,
                   "p_unadjusted": p,
                   "independence": "same donors; cross-platform technical concordance, not independent replication"}]).to_csv(
                       ROOT / "results/spatial_MTG_RNA_MERFISH_concordance.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.3, 5.0))
    ax.scatter(concordance.RNA_M3_M2_logratio, concordance.spatial_m3_m2_logratio,
               color="#267881", alpha=.85)
    ax.set(xlabel="MTG snRNA (M3/M2) captured-nuclei log ratio",
           ylabel="MTG MERFISH (M3/M2) spatial-cell log ratio",
           title=f"SEA-AD matched RNA/MERFISH donors (n=27; ρ={rho:.2f})")
    fig.tight_layout()
    for extension in ("pdf", "png", "tiff"):
        fig.savefig(ROOT / "figures" / f"Fig17_SEAAD_MTG_MERFISH_concordance.{extension}",
                    dpi=250 if extension != "pdf" else None)
    plt.close(fig)
    audit = {"spatial_n_cells": int(len(frame)), "spatial_n_donors": 27,
             "spatial_n_sections": int(counts.section.nunique()),
             "n_spatial_source_M3": int((frame.supertype == M3).sum()),
             "n_spatial_source_micro_PVM": len(spatial_micro),
             "n_exact_matched_MTG_donors": int(len(matched)),
             "per_cell_spatial_coordinates_present": True,
             "plaque_or_AT8_pixel_registered_mask_present": False,
             "analysis_scope": "donor-level cross-modality concordance and matched regional morphology",
             "not_claimed": ["Cell-to-plaque nearest-neighbor distance",
                             "Direct spatial RNA IHC colocalization", "Independent donor cohort"]}
    (ROOT / "results/spatial_provenance.json").write_text(json.dumps(audit, indent=2) + "\n")
    (ROOT / "reports/MERFISH.md").write_text(
        "# Executed original SEA-AD MERFISH MTG cell-type atlas\n\n"
        f"This published AnnData contains {len(frame):,} spatially localized "
        f"cells, {len(spatial_micro):,} original Micro-PVM annotated cells, "
        f"and {int((frame.supertype == M3).sum()):,} Micro-PVM_3 cells from "
        "27 SEA-AD donors. Donor–MTG matching to June 2026 AT8 and 6E10 "
        "histology was exact. 2024 MERFISH and 2026 QNP summaries represent "
        "distinct assays and likely adjacent tissue, NOT aligned image pixel "
        "locations. We therefore report donor-level, adjusted ecological "
        "associations but never single-cell plaque distances. Identical donors "
        "in snRNA/MERFISH are cross-platform concordance, NOT external replication.\n")
    print(f"source-discovery analysis spatial: {len(frame):,} MERFISH cells, 27 donors; "
          f"RNA/MERFISH M3 rho={rho:.3f}, p={p:.4g}")


if __name__ == "__main__":
    run()
