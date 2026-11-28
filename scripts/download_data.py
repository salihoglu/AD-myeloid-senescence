"""Fetch public source files; no authentication or controlled data involved."""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    # Second-wave cohorts: authentic molecular and neuropathology reanalyses.
    "GSE84422-GPL96_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE84nnn/GSE84422/matrix/GSE84422-GPL96_series_matrix.txt.gz",
    "GSE84422-GPL570_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE84nnn/GSE84422/matrix/GSE84422-GPL570_series_matrix.txt.gz",
    "GSE29378_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE29nnn/GSE29378/matrix/GSE29378_series_matrix.txt.gz",
    "GSE1297_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE1nnn/GSE1297/matrix/GSE1297_series_matrix.txt.gz",
    "GSE36980_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE36nnn/GSE36980/matrix/GSE36980_series_matrix.txt.gz",
    "GPL96.annot.gz": "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/GPL96/annot/GPL96.annot.gz",
    "GPL6947.annot.gz": "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL6nnn/GPL6947/annot/GPL6947.annot.gz",
    "GPL6244.annot.gz": "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL6nnn/GPL6244/annot/GPL6244.annot.gz",
    "GSE118553_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE118nnn/GSE118553/matrix/GSE118553_series_matrix.txt.gz",
    "GSE33000_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE33nnn/GSE33000/matrix/GSE33000_series_matrix.txt.gz",
    "GSE44770_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE44nnn/GSE44770/matrix/GSE44770_series_matrix.txt.gz",
    "GPL10558.annot.gz": "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL10nnn/GPL10558/annot/GPL10558.annot.gz",
    "GPL4372.annot.gz": "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL4nnn/GPL4372/annot/GPL4372.annot.gz",
    "GSE48350_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE48nnn/GSE48350/matrix/GSE48350_series_matrix.txt.gz",
    "GSE5281_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE5nnn/GSE5281/matrix/GSE5281_series_matrix.txt.gz",
    "GSE5281_sample_characteristics.xls": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE5nnn/GSE5281/suppl/GSE5281_sample_characteristics.xls",
    "GSE138852_counts.csv.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE138nnn/GSE138852/suppl/GSE138852_counts.csv.gz",
    "GSE138852_covariates.csv.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE138nnn/GSE138852/suppl/GSE138852_covariates.csv.gz",
    "GPL570.annot.gz": "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/GPL570/annot/GPL570.annot.gz",
    "Saul2022_MOESM4.xlsx": "https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41467-022-32552-1/MediaObjects/41467_2022_32552_MOESM4_ESM.xlsx",
    "Saul2022_MOESM5.xlsx": "https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41467-022-32552-1/MediaObjects/41467_2022_32552_MOESM5_ESM.xlsx",
    "ReactomePathways.gmt.zip": "https://reactome.org/download/current/ReactomePathways.gmt.zip",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    folder = ROOT / "data" / "raw"
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for name, url in FILES.items():
        output = folder / name
        if not output.is_file() or not output.stat().st_size:
            if args.verify_only:
                raise FileNotFoundError(f"Missing essential authentic public input: {output}")
            partial = folder / (name + ".part")
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "GeroScienceResearch (public academic data)"}), timeout=90) as response, partial.open("wb") as target:
                    while block := response.read(1048576):
                        target.write(block)
                partial.replace(output)
            except Exception:
                partial.unlink(missing_ok=True)
                raise
        records.append({"filename": name, "source_url": url, "size_bytes": output.stat().st_size,
                        "sha256": sha256(output), "access": "public", "downloaded": True})
    (ROOT / "data" / "manifest.json").write_text(json.dumps(records, indent=2) + "\n")
    print(f"Verified {len(records)} public source files; manifest=data/manifest.json")


if __name__ == "__main__":
    main()
