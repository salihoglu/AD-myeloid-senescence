"""Source-audited SEA-AD cohort catalog; does NOT assert RNA was downloaded."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from geroscience.analysis import ROOT


def run() -> None:
    path = ROOT / "data" / "raw" / "SEAAD_cohort_donor_metadata_072524.xlsx"
    data = pd.read_excel(path, sheet_name="SEA-AD_Cohort_Metadata")
    important = ["Donor ID", "Age at Death", "Sex", "APOE Genotype", "Cognitive Status",
                 "Overall AD neuropathological Change", "Braak", "CERAD score", "PMI", "RIN"]
    if not set(important).issubset(data.columns) or len(data) != 84 or data["Donor ID"].duplicated().any():
        raise ValueError("SEA-AD original donor catalog schema has changed or lacks 84 unique donors")
    subset = data[important].rename(columns={"Donor ID": "donor_id", "Age at Death": "age_at_death",
                                              "APOE Genotype": "APOE_genotype", "Cognitive Status": "cognitive_status",
                                              "Overall AD neuropathological Change": "AD_neuropathology",
                                              "CERAD score": "CERAD_score", "Sex": "sex"})
    subset.to_csv(ROOT / "results" / "seaad_donor_metadata_catalog.csv", index=False)
    (ROOT / "reports" / "seaad_readiness.md").write_text(
        "# SEA-AD official donor metadata acquisition\n\n"
        "Source: https://brain-map.org/consortia/sea-ad/our-data\n\n"
        "- 84 original donors and demographic/pathology metadata verified.\n"
        "- Matched MTG/DLPFC raw or processed gene expression **NOT downloaded**.\n"
        "- No SEA-AD cell-type differential expression, multimodal validation,\n"
        "  or donor phenotype association is reported. No substituted data.\n"
        "- Public processed RNA/ATAC/MERFISH atlas requires verified version-pinned "
        "region files, realistic RAM/disk availability and donor ID alignment.\n"
        "- Controlled access to additional raw files must follow dataset provider terms.\n"
        "- Repository version control matters: publisher reports June 2026 file corrections.\n"
    )
    print("SEA-AD metadata only: 84 donor IDs verified; no SEA-AD gene expression claims")


if __name__ == "__main__":
    run()
