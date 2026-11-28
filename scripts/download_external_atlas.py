"""Pinned, opt-in 2026 human myeloid reference atlas acquisition.

Publisher source: Lee et al., Nature Genetics 2026, DOI
10.1038/s41588-026-02716-6. CELLxGENE published versions/byte counts
were checked against the public API on 29 Oct 2026. This is *not* evidence
of published M3 identity or independent donors until source labels are audited.

The published H5AD assets total ~8.3 GB, so downloads are opt-in. All source
bytes remain in data/ and are excluded from GitHub release archives.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
ATLAS = ROOT / "data/external/atlas"
COLLECTION = "f6ea32cb-a10e-46ba-ba39-38d469c9cade"
COLLECTION_VERSION = "abf2f876-fdb8-4cba-a541-17adc41cf8bc"
API = f"https://api.cellxgene.cziscience.com/curation/v1/collections/{COLLECTION}"
SOURCE = "https://www.nature.com/articles/s41588-026-02716-6"
EXPECTED = {
    "fresh": {"dataset_id": "440da0a0-f321-4f40-9080-bb04031681e5",
              "dataset_version_id": "21a0c6d5-658c-434e-a479-1e51504aec5c",
              "cell_count": 543_012, "bytes": 5_247_323_203,
              "title_fragment": "Fresh ex vivo myeloid"},
    "frozen": {"dataset_id": "09642770-9a4c-4fe6-9f45-67e1249adc33",
               "dataset_version_id": "44e42474-0297-463b-92b0-4b47decf699e",
               "cell_count": 289_279, "bytes": 3_009_424_703,
               "title_fragment": "Frozen in silico sorted myeloid"},
}


def _get_json(url: str) -> dict:
    with urlopen(Request(url, headers={"User-Agent": "geroscience-ad-research",
                                        "Accept": "application/json"}), timeout=90) as response:
        return json.load(response)


def audited_metadata(api_result: dict, selected: tuple[str, ...]) -> list[dict]:
    if api_result.get("collection_version_id") != COLLECTION_VERSION:
        raise ValueError("CELLxGENE collection version changed: inspect attribution and re-pin before reuse")
    by_id = {d["dataset_id"]: d for d in api_result.get("datasets", [])}
    if len(by_id) != 2:
        raise ValueError("Expected two original author myeloid datasets; collection changed")
    checked = []
    for label in selected:
        e = EXPECTED[label]
        row = by_id.get(e["dataset_id"])
        if (row is None or row.get("dataset_version_id") != e["dataset_version_id"]
                or row.get("cell_count") != e["cell_count"]
                or e["title_fragment"].lower() not in row.get("title", "").lower()):
            raise ValueError("Published atlas sample/version metadata mismatch: " + label)
        assets = [a for a in row.get("assets", []) if a.get("filetype") == "H5AD"]
        if len(assets) != 1:
            raise ValueError("Expected exactly one H5AD asset per published atlas dataset")
        asset = assets[0]
        fixed_url = "https://datasets.cellxgene.cziscience.com/" + e["dataset_version_id"] + ".h5ad"
        if asset.get("url") != fixed_url or asset.get("filesize") != e["bytes"]:
            raise ValueError("Source H5AD URL or byte length changed: " + label)
        checked.append({"label": label, "source_publication": SOURCE,
                        "collection_id": COLLECTION,
                        "collection_version_id": COLLECTION_VERSION,
                        "dataset_id": e["dataset_id"],
                        "dataset_version_id": e["dataset_version_id"],
                        "published_n_cells": e["cell_count"],
                        "expected_bytes": e["bytes"], "url": fixed_url,
                        "published_title": row["title"],
                        "data_access_notice": "Verify AD Knowledge Portal data-use and attribution requirements prior to manuscript use"})
    return checked


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as reader:
        for chunk in iter(lambda: reader.read(16*1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resumable_download(url: str, dest: Path, expected: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".partial")
    offset = part.stat().st_size if part.is_file() else 0
    if offset > expected:
        raise ValueError("Existing partial file exceeds expected published asset size")
    if dest.is_file():
        if dest.stat().st_size != expected:
            raise ValueError("Downloaded H5AD exists with incorrect byte count")
        return
    if offset == expected:
        os.replace(part, dest)
        return
    headers = {"User-Agent": "geroscience-ad-research"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with urlopen(Request(url, headers=headers), timeout=180) as response:
        status = response.status
        if offset and status != 206:
            raise ValueError("Remote server refused byte-range resume; partial left intact")
        if status not in (200, 206):
            raise IOError(f"Unexpected source download status: {status}")
        mode = "ab" if offset else "wb"
        with part.open(mode) as writer:
            for block in iter(lambda: response.read(16*1024*1024), b""):
                writer.write(block)
    if part.stat().st_size != expected:
        raise IOError("Incomplete published H5AD download; preserve partial for retry")
    os.replace(part, dest)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tier", choices=["frozen", "fresh", "both"], default="frozen")
    p.add_argument("--download", action="store_true", help="Explicitly transfer the 3.0 GB/5.2 GB H5AD data")
    p.add_argument("--verify-only", action="store_true", help="Check existing source files and immutable version; no download")
    args = p.parse_args()
    selected = ("fresh", "frozen") if args.tier == "both" else (args.tier,)
    audited = audited_metadata(_get_json(API), selected)
    ATLAS.mkdir(parents=True, exist_ok=True)
    records = []
    for record in audited:
        path = ATLAS / (record["label"] + "_" + record["dataset_version_id"] + ".h5ad")
        if args.download:
            print(f"Original CELLxGENE {record['label']} ({record['expected_bytes']/1e9:.2f} GB)", flush=True)
            resumable_download(record["url"], path, record["expected_bytes"])
        if args.verify_only and not path.is_file():
            raise FileNotFoundError("Published atlas asset not yet downloaded: " + str(path))
        record["local_relative_path"] = str(path.relative_to(ROOT))
        record["file_present"] = path.is_file()
        if record["file_present"]:
            if path.stat().st_size != record["expected_bytes"]:
                raise ValueError("Atlas local file differs from publisher byte count")
            record["sha256_local_original_bytes"] = sha256(path)
        else:
            record["sha256_local_original_bytes"] = None
        records.append(record)
    filename = "atlas_download_registry.json"
    (ATLAS / filename).write_text(json.dumps(records, indent=2) + "\n")
    print(json.dumps([{k: r[k] for k in ("label", "published_n_cells", "expected_bytes", "file_present")}
                      for r in records], indent=2))
    print("Reference labels, donor overlap and disease covariates remain NOT VALIDATED until h5ad audit.")


if __name__ == "__main__":
    main()
