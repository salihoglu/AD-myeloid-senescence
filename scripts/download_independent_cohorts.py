"""Download/verify published SEA-AD June-2026 pathology and independent GEO.

These are PUBLIC source files; original compressed bytes remain outside release
archives. SHA256 fingerprints are pinned on first successful download and are
checked strictly on all subsequent runs. A pre-existing manifest is immutable
unless --refresh-manifest is explicitly requested.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from download_multiregion import fetch

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "data/external"
MANIFEST = ROOT / "data/independent_source_manifest.json"
FILES = {
    "sea-ad-quantitative-neuropathology-063026.xlsx": (
        "https://cdn.prod.website-files.com/689cfbd308fa7373b604d290/6a4579d1d67150b0e69ad044_sea-ad-quantitative-neuropathology-063026.xlsx",
        "SEA-AD June 2026 regional AT8, 6E10, IBA1 quantitative histopathology"),
    "sea-ad_global_and_local_cps_050126.xlsx": (
        "https://cdn.prod.website-files.com/689cfbd308fa7373b604d290/6a457afa3e9ab7e81cabccb1_sea-ad_global_and_local_cps_050126.xlsx",
        "SEA-AD May 2026 local and global pTau and amyloid pseudo-progression"),
    "GSE243292_Microglia_GEO.h5ad.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE243nnn/GSE243292/suppl/GSE243292_Microglia_GEO.h5ad.gz",
        "Independent GEO GSE243292 microglial raw integer UMI counts, 15 patients"),
    "GSE260461_RAW.tar": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE260nnn/GSE260461/suppl/GSE260461_RAW.tar",
        "Independent GEO GSE260461 FANS glia; 39 donors, sample-level 10x raw integer UMI matrices"),
    "GSE260461_family.soft.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE260nnn/GSE260461/soft/GSE260461_family.soft.gz",
        "Original GSE260461 clinical metadata; 18 AD and 21 controls"),
    "SEAAD_MTG_MERFISH.2024-12-11.h5ad": (
        "https://sea-ad-spatial-transcriptomics.s3.amazonaws.com/middle-temporal-gyrus/combined_anndata_object/SEAAD_MTG_MERFISH.2024-12-11.h5ad",
        "SEA-AD 2024 MTG MERFISH spatial cell-state atlas; 27 donors, same SEA-AD donor cohort"),
    "GSE214979_Anderson_TableS5_feature_links_mmc6.xlsx": (
        "https://ars.els-cdn.com/content/image/1-s2.0-S2666979X23000198-mmc6.xlsx",
        "Anderson et al. Cell Genomics 2023 publisher supplementary Table S5: original peak-gene feature links"),
    "GSE214979_Anderson_TableS6_TF_trios_mmc7.xlsx": (
        "https://ars.els-cdn.com/content/image/1-s2.0-S2666979X23000198-mmc7.xlsx",
        "Anderson et al. Cell Genomics 2023 publisher supplementary Table S6: original peak-gene-TF motif trios"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(verify_only: bool = False, refresh_manifest: bool = False) -> None:
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    old = {row["filename"]: row for row in json.loads(MANIFEST.read_text())} if MANIFEST.exists() else {}
    if verify_only and not old:
        raise FileNotFoundError("source-discovery analysis source manifest does not exist; run make download-independent first")
    verified = []
    for name, (url, description) in FILES.items():
        path = DIRECTORY / name
        if not path.is_file():
            if verify_only:
                raise FileNotFoundError(f"Missing source-discovery analysis authentic input: {path}")
            fetch(url, path)
        actual = sha256(path)
        expected = old.get(name, {}).get("sha256")
        if expected and actual != expected and not refresh_manifest:
            raise ValueError(f"Source SHA256 changed: {name}: {actual} != {expected}")
        row = {"filename": name, "url": url, "description": description,
               "sha256": actual, "size_bytes": path.stat().st_size,
               "license": "Consult source Allen Institute/NCBI terms"}
        verified.append(row)
        print(f"source-discovery analysis verified {name}: {row['size_bytes']:,} bytes SHA256 {actual[:12]}")
    if not verify_only:
        MANIFEST.write_text(json.dumps(verified, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--refresh-manifest", action="store_true")
    args = ap.parse_args()
    run(args.verify_only, args.refresh_manifest)
