"""Download authentic GSE264648 and SEA-AD donor data with pinned source hashes."""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE264nnn/GSE264648/suppl/"
SEA = "https://cdn.prod.website-files.com/689cfbd308fa7373b604d290/68debdfdd1b8e9f8fd64dab0_sea-ad_cohort_donor_metadata_072524.xlsx"
EXPECTED = {
    "GSE264648_counts_microglia.rds.gz": "9bec63a5d27a51c6e5bf8473745807f1833eccbfddb1f18963f4fe8b7ddbfb13",
    "GSE264648_counts_astrocytes.rds.gz": "5223cfbb3aa3ace5bc81936a7fe1e408bad8bda9dba2241f833a36bee20347ab",
    "GSE264648_counts_oligodendrocytes.rds.gz": "eb80b615a3a5eaec0d50af0abe6df8d5202405b644ee2e02121607380b3fb6e3",
    "GSE264648_metadata_microglia.rds.gz": "609c3b1b1c2def1537b5e3b69e769d1ec589d6024b424098d197f0afe14854ca",
    "GSE264648_metadata_astrocytes.rds.gz": "2ed881e32041d32eee4864a38b51613def225e81f72c544219561a38dcf46e3c",
    "GSE264648_metadata_oligodendrocytes.rds.gz": "8196936503240249bf2bf158125fe266a5b01d5668152a6d82552d2329dbd806",
    "GSE264648_metadata_all_celltype.rds.gz": "e72a4bf6fe8947fd68546ceecc275073a05c12dbe8c89c44d0cff9de23a9ce6b",
    "SEAAD_cohort_donor_metadata_072524.xlsx": "d18faa1c51f426bb2bf17ce431878cfacce673729c1ee185be84a51d31271146",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for data in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    raw = ROOT / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, digest in EXPECTED.items():
        url = SEA if name.startswith("SEAAD_") else GEO + name
        target = raw / name
        if not target.is_file() or not target.stat().st_size:
            if args.verify_only:
                raise FileNotFoundError(f"Required authentic public data unavailable: {target}")
            partial = raw / (name + ".part")
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "geroscience-ad-research"})
                with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as sink:
                    while data := response.read(1024 * 1024):
                        sink.write(data)
                if sha256(partial) != digest:
                    raise ValueError(f"Public source changed or truncated: {name}")
                partial.replace(target)
            finally:
                partial.unlink(missing_ok=True)
        if sha256(target) != digest:
            raise ValueError(f"Existing public source failed pinned SHA256: {name}")
        manifest.append({"filename": name, "source_url": url,
                         "sha256": digest, "size_bytes": target.stat().st_size,
                         "access": "public", "analytical_use": "donor-aware" if name.startswith("GSE") else "donor-metadata-only"})
    (ROOT / "data" / "seaad_source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Verified {len(manifest)} new authentic public sources and pinned SHA256 hashes")


if __name__ == "__main__":
    main()
