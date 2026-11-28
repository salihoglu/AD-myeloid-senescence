"""New, paper-verified public data suitability registry; no false executions."""
from __future__ import annotations

import json

import pandas as pd

from geroscience.analysis import ROOT


SOURCES = [
    {"dataset": "Lee2026_FreshMG", "accession_or_portal": "CELLxGENE 440da0a0-f321-4f40-9080-bb04031681e5",
     "paper": "https://doi.org/10.1038/s41588-026-02716-6",
     "source_url": "https://cellxgene.cziscience.com/collections/f6ea32cb-a10e-46ba-ba39-38d469c9cade",
     "reported_cells": 543012, "reported_donors": None, "reported_GEO_samples": None,
     "assay": "human primary ex vivo prefrontal myeloid scRNA-seq",
     "original_download_bytes": 5247323203, "availability": "PUBLIC_H5AD_METADATA_VERSION_PINNED",
     "appropriate_test": "Original author subtype vs gene-disjoint source M3 transcriptional programs",
     "blocking_suitability_check": "Retrieve H5AD and confirm original fine subtype, paired donor IDs, gene identifiers, raw-count layer, overlap, data-use terms"},
    {"dataset": "Lee2026_PsychAD", "accession_or_portal": "CELLxGENE 09642770-9a4c-4fe6-9f45-67e1249adc33",
     "paper": "https://doi.org/10.1038/s41588-026-02716-6",
     "source_url": "https://cellxgene.cziscience.com/collections/f6ea32cb-a10e-46ba-ba39-38d469c9cade",
     "reported_cells": 289279, "reported_donors": None, "reported_GEO_samples": None,
     "assay": "human prefrontal sorted myeloid snRNA-seq",
     "original_download_bytes": 3009424703, "availability": "PUBLIC_H5AD_METADATA_VERSION_PINNED",
     "appropriate_test": "Original author subtype vs source M3 signature, independent-donor program concordance",
     "blocking_suitability_check": "Retrieve H5AD and confirm original fine subtype, original donor IDs, gene identifiers, raw-count layer, pathology classes, overlap"},
    {"dataset": "Tuddenham2024", "accession_or_portal": "GSE204702",
     "paper": "https://doi.org/10.1038/s41593-024-01764-7",
     "source_url": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE204702",
     "reported_cells": None, "reported_donors": None, "reported_GEO_samples": 67,
     "assay": "cross-disease living primary human microglia scRNA-seq, H5 GEO RAW.tar",
     "original_download_bytes": None, "availability": "PUBLIC_GEO_RAW_TAR_AUTHOR_SUBTYPE_ANNOTATIONS_NOT_VERIFIED",
     "appropriate_test": "Donor-level, disease/brain-region-aware original author state program comparison",
     "blocking_suitability_check": "67 GSM are samples NOT automatically donors; author original state labels and GEO-to-cell-to-patient crosswalk not authenticated"},
    {"dataset": "CODEX_CNS_2026", "accession_or_portal": "Nature Neuroscience 2026 CODEX-CNS",
     "paper": "https://doi.org/10.1038/s41593-026-02267-3",
     "source_url": "https://github.com/BaharehAjami/CODEX-CNS",
     "reported_cells": 704706, "reported_donors": 16, "reported_GEO_samples": None,
     "assay": "human frontal cortex multiplex spatial proteomics, 8 AD + 8 controls",
     "original_download_bytes": None, "availability": "PUBLIC_PAPER_AND_CODE_PROCESSED_ASSET_NOT_AUDITED",
     "appropriate_test": "Contextual spatial myeloid subtypes; not automatic SEA-AD M3 plaque or p16/GLB1 validation",
     "blocking_suitability_check": "Inspect original antibody marker panel, donor IDs, plaque masks, cell coordinates and region sampling; avoid inferred M3 protein state"},
]


def main() -> None:
    frame = pd.DataFrame(SOURCES)
    frame["execution_status"] = "PROSPECTIVE_NOT_EXECUTED_IN_CORE_WORKFLOW"
    path = ROOT / "results"
    path.mkdir(exist_ok=True)
    frame.to_csv(path / "new_dataset_suitability_registry.csv", index=False)
    (path / "new_dataset_suitability_summary.json").write_text(json.dumps({
        "source_registry_count": len(SOURCES),
        "atlas_frozen_public_h5ad_bytes": 3009424703,
        "atlas_fresh_public_h5ad_bytes": 5247323203,
        "candidate_cohorts_promoted_to_executed_without_original_data": 0,
        "interpretation": "Published source suitability is a planning audit, not external biological validation; actual Lee atlas execution tracked in separate provenance reports",
    }, indent=2) + "\n")
    print(f"disjoint-program analysis paper-verified new data registry: {len(SOURCES)} candidates; no unexecuted cohort promoted")


if __name__ == "__main__":
    main()
