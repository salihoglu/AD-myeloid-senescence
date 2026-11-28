"""GSE264648 original p16/GLB1 IBA1+ protein imaging source: donor-level audit.

Publisher Supplementary S1 contains genuine imaging mass cytometry (IMC)
region-of-interest percentages; four ROIs per donor are NOT four patients.
This is independent protein *context*, not per-cell identification of SEA-AD M3.
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from scipy import stats
from openpyxl import load_workbook

from geroscience.analysis import ROOT, bh_adjust
SUPPLEMENT = ROOT / "data/external/GSE264648_Fancy_2024_supplementary_data.xlsx"

RES = ROOT / "results"
REP = ROOT / "reports"


def read_publisher_s1(path=SUPPLEMENT):
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        values = list(book["S1"].iter_rows(values_only=True))
    finally:
        book.close()
    def original_block(row_start: int, row_end: int, cols: list[str]) -> pd.DataFrame:
        rows = []
        for row in values[row_start:row_end]:
            if isinstance(row[0], str) and row[0].startswith("BBN") and isinstance(row[1], (int, float)):
                rows.append(row[:len(cols)])
        return pd.DataFrame(rows, columns=cols)
    participants = pd.DataFrame([
        {"donor": row[0], "age": row[1], "sex": row[2], "braak": row[3], "diagnosis": row[4]}
        for row in values[2:22] if isinstance(row[0], str) and row[0].startswith("BBN")
    ])
    cell_cols = ["donor", "roi", "OLIG2_GLB1", "OLIG2_p16", "OLIG2_both",
                 "IBA1_GLB1", "IBA1_p16", "IBA1_both",
                 "GFAP_GLB1", "GFAP_p16", "GFAP_both"]
    imc = original_block(26, 106, cell_cols)
    dist_cols = ["donor", "roi", "distal_p16", "distal_GLB1", "distal_both",
                 "proximal_p16", "proximal_GLB1", "proximal_both"]
    plaque = original_block(124, 204, dist_cols)
    if (len(participants) != 20 or participants.donor.nunique() != 20 or
        set(participants.diagnosis) != {"Control", "AD"} or
        len(imc) != 80 or len(plaque) != 80):
        raise ValueError("Fancy source S1 expected 20 genuine donors, four IMC ROIs per donor")
    if imc.duplicated(["donor", "roi"]).any() or plaque.duplicated(["donor", "roi"]).any():
        raise ValueError("Imaging ROI identifiers duplicated")
    if not (set(imc.donor) <= set(participants.donor) and
            set(plaque.donor) <= set(participants.donor)):
        raise ValueError("Source imaging donors cannot join source clinical ID")
    for col in cell_cols[2:]:
        imc[col] = pd.to_numeric(imc[col], errors="raise")
        if not imc[col].between(0, 100).all():
            raise ValueError("IMC source percentages outside [0, 100]")
    for col in dist_cols[2:]:
        plaque[col] = pd.to_numeric(plaque[col], errors="raise")
        if not plaque[col].between(0, 1).all():
            raise ValueError("Plaque proximity original fractions outside [0, 1]")
    return participants, imc, plaque


def donor_tests(participants: pd.DataFrame, imc: pd.DataFrame,
                plaque: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_donor = imc.groupby("donor", as_index=False).mean(numeric_only=True)
    per_donor = per_donor.merge(participants, on="donor", validate="one_to_one")
    rows = []
    for marker in ("IBA1_GLB1", "IBA1_p16", "IBA1_both",
                   "OLIG2_both", "GFAP_both"):
        ad = per_donor.loc[per_donor.diagnosis == "AD", marker].to_numpy(dtype=float)
        ctrl = per_donor.loc[per_donor.diagnosis == "Control", marker].to_numpy(dtype=float)
        if len(ad) < 3 or len(ctrl) < 3:
            continue
        p = stats.mannwhitneyu(ad, ctrl, alternative="two-sided").pvalue
        rows.append({"comparison": "AD_minus_Control", "marker": marker,
                     "n_AD_donors": len(ad), "n_control_donors": len(ctrl),
                     "AD_mean_percent": ad.mean(), "control_mean_percent": ctrl.mean(),
                     "delta_percentage_points": ad.mean() - ctrl.mean(),
                     "p_mannwhitney": p})
    disease = pd.DataFrame(rows)
    disease["q_BH"] = bh_adjust(disease.p_mannwhitney.to_numpy())
    plaque_donor = plaque.groupby("donor", as_index=False).mean(numeric_only=True)
    plaque_donor = plaque_donor.merge(participants, on="donor", validate="one_to_one")
    proximal = []
    for marker in ("p16", "GLB1", "both"):
        sub = plaque_donor.loc[plaque_donor.diagnosis == "AD"]
        values = (sub[f"proximal_{marker}"] - sub[f"distal_{marker}"]).to_numpy()
        proximal.append({"comparison": "proximal_minus_distal_within_AD",
                         "marker": marker, "n_AD_donors": len(values),
                         "mean_difference_fraction": float(values.mean()),
                         "median_difference_fraction": float(np.median(values)),
                         "p_wilcoxon": stats.wilcoxon(values).pvalue
                         if np.any(values != 0) else 1.0})
    proximity = pd.DataFrame(proximal)
    proximity["q_BH"] = bh_adjust(proximity.p_wilcoxon.to_numpy())
    return disease, proximity


def main():
    RES.mkdir(exist_ok=True)
    REP.mkdir(exist_ok=True)
    source, imc, plaque = read_publisher_s1()
    disease, proximity = donor_tests(source, imc, plaque)
    source.to_csv(RES / "GSE264648_original_IMC_donor_metadata.csv", index=False)
    imc.to_csv(RES / "GSE264648_original_IMC_ROI_percentages.csv", index=False)
    plaque.to_csv(RES / "GSE264648_original_IMC_plaque_proximity_ROI.csv", index=False)
    disease.to_csv(RES / "GSE264648_donor_level_IMC_group_tests.csv", index=False)
    proximity.to_csv(RES / "GSE264648_AD_donor_paired_plaque_proximity.csv", index=False)
    audit = {
        "source": "Fancy et al. 2024, Acta Neuropathologica, supplementary Table S1, doi:10.1007/s00401-024-02727-9",
        "source_GEO": "GSE264648", "assay": "published imaging mass cytometry, p16/GLB1, IBA1",
        "n_donors": source.donor.nunique(), "n_AD": int((source.diagnosis == "AD").sum()),
        "n_Control": int((source.diagnosis == "Control").sum()),
        "n_IMC_ROIs": len(imc), "n_plaque_proximity_ROIs": len(plaque),
        "testing_unit": "original independent donor; ROIs averaged before inference",
        "limitation": "IBA1-positive microglia are NOT SEA-AD Micro-PVM_3; donor sets cannot be joined across studies; proximity is protein IMC not SEA-AD MERFISH"}
    (RES / "GSE264648_IMC_provenance.json").write_text(json.dumps(audit, indent=2) + "\n")
    (REP / "GSE264648_protein.md").write_text(
        "# Original microglial protein and plaque IMC evidence\n\n"
        "**Publisher Supplementary S1 is genuine protein imaging quantification**, "
        f"with {len(imc)} ROIs in **{source.donor.nunique()} independent donors "
        f"({audit['n_AD']} AD / {audit['n_Control']} controls)**. "
        "All disease tests use one mean per participant rather than ROI pseudoreplication. "
        "Within AD, plaque-proximal and -distal measurements are paired by donor. "
        "Benjamini–Hochberg FDR is reported within each separate prespecified family.\n\n"
        "Crucially **IBA1⁺, p16⁺, and GLB1⁺** are tissue protein phenotypes; "
        "these cannot be attributed specifically to SEA-AD Micro-PVM_3. "
        "Published proximity is measured in the same IMC source, not a validated "
        "molecular match to SEA-AD MERFISH or spatial RNA signal.\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
