"""Fetch and verify two independent, genuinely multilevel public AD datasets.

GSE214979 contains matched RNA/ATAC feature counts from the *same* nuclei.
SEA-AD is an Allen Institute processed immune-enriched multiregional RNA assay.
Large raw files live outside the GitHub/release ZIP; their original URLs,
lengths and SHA256 values are recorded without altering the data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "external"
SOURCES = {
    "GSE214979_cell_metadata.csv.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE214nnn/GSE214979/suppl/GSE214979_cell_metadata.csv.gz",
        "8ce4e0c78747cfa6fb2a556468893df0d378e3f53085e52955f3ecdcc944394b",
        "GEO; 105332 source nuclei; original donor and assay identifiers",
    ),
    "GSE214979_filtered_feature_bc_matrix.h5": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE214nnn/GSE214979/suppl/GSE214979_filtered_feature_bc_matrix.h5",
        "8f4315b59c252c8e907dbc7cd9a46b3acfe4878b7fff7e65309027d281581bb2",
        "GEO; paired 10x snRNA and ATAC peaks; 15 independent donors",
    ),
    "SEAAD_Immune_HIP_MEC_LEC_ITG_MTG_FI_STG_DFC_AnG_V1C_RNAseq_final-nuclei.2026-06-22.h5ad": (
        "https://sea-ad-single-cell-profiling.s3.amazonaws.com/Multiregion_2026/subclass_objects/SEAAD_Immune_HIP_MEC_LEC_ITG_MTG_FI_STG_DFC_AnG_V1C_RNAseq_final-nuclei.2026-06-22.h5ad",
        "2944d9f854d0a52985477cfb831e6fcecb647ad0f3698e32471631d5a9249b9f",
        "SEA-AD; published 2026-06-22; immune-enriched RNA; 84 original donors, 10 regions",
    ),
    "SenePy_Universal_human.txt": (
        "https://raw.githubusercontent.com/jaleesr/senepy/main/universal_signatures/Universal_human.txt",
        "5552978403944e51d97c71f9ca044c2931923cc0c2275f5a6a7fbac28b447d0e",
        "Sanborn et al. 2025; independently published universal human senescence marker list",
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str, destination: Path) -> None:
    part = destination.with_suffix(destination.suffix + ".part")
    if part.exists():
        # A deliberately incomplete file is only resumed when the server
        # explicitly honours Range; a 200 response must start from byte zero.
        start = part.stat().st_size
    else:
        start = 0
    headers = {"User-Agent": "GeroScienceResearch"}
    if start:
        headers["Range"] = f"bytes={start}-"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=180) as response:
        status = response.status
        if start and status != 206:
            raise RuntimeError(f"Server refused resumable range for {destination.name}; remove .part manually")
        with part.open("ab" if start else "wb") as sink:
            shutil.copyfileobj(response, sink, 8 * 1024 * 1024)
    part.replace(destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--source", choices=["all", "geo", "seaad", "senepy"], default="all")
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    def source_category(filename: str) -> str:
        return "geo" if filename.startswith("GSE") else ("senepy" if filename.startswith("SenePy") else "seaad")
    sources = {name: triple for name, triple in SOURCES.items()
               if args.source == "all" or source_category(name) == args.source}
    manifest = []
    for filename, (url, digest, description) in sources.items():
        if len(digest) != 64:
            raise ValueError(f"Unpinned source SHA256: {filename}")
        path = RAW / filename
        if not path.is_file():
            if args.verify_only:
                raise FileNotFoundError(f"Missing genuine public source: {filename}")
            fetch(url, path)
        actual = sha256(path)
        if actual != digest:
            raise ValueError(f"SHA256 mismatch for {filename}: expected {digest}, got {actual}")
        manifest.append({"filename": filename, "source_url": url, "sha256": actual,
                         "size_bytes": path.stat().st_size, "description": description})
        print(f"Verified {filename}: {path.stat().st_size / (1024**3):.2f} GiB")
    # Never silently overwrite an all-source manifest with a subset.
    if args.source == "all":
        (ROOT / "data" / "multiregion_source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
