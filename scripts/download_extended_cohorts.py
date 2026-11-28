"""Verified downloads of genuinely public external-evidence analysis evidence (no invented samples).

The fast tier contains microglial stimulation counts, iMG perturbation files
and the published GSE264648 protein supplementary workbook. The full tier
also includes larger independent GEO human brain assays. Raw data are never
included in the clean code release.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from download_multiregion import fetch

ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = ROOT / "data" / "external"
MANIFEST = ROOT / "data" / "extended_source_manifest.json"

# SOURCE FILES: actual public NCBI GEO / publisher releases; each accession
# and source platform must be independently checked before scientific pooling.
SOURCES = {
    "gencode.v46.annotation.gtf.gz": (
        "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_46/gencode.v46.annotation.gtf.gz", "fast",
        "GENCODE v46 GRCh38.p14 comprehensive human gene ID-symbol reference, version pinned"),
    "Saul2022_MOESM4.xlsx": (
        "https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41467-022-32552-1/MediaObjects/41467_2022_32552_MOESM4_ESM.xlsx", "fast",
        "Original Saul et al. human SenMayo gene set, 125 genes"),
    "ReactomePathways.gmt.zip": (
        "https://reactome.org/download/current/ReactomePathways.gmt.zip", "fast",
        "Authentic Reactome pathway sets, including senescence and innate immunity"),
    "GSE264648_metadata_microglia.rds.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE264nnn/GSE264648/suppl/GSE264648_metadata_microglia.rds.gz", "fast",
        "Original GSE264648 single-nucleus microglial metadata, not imaging mass-cytometry protein measurements"),
    "GSE264648_counts_microglia.rds.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE264nnn/GSE264648/suppl/GSE264648_counts_microglia.rds.gz", "full",
        "Original GSE264648 microglial gene counts for further donor-level pseudobulk, requires RDS parser"),
    "GSE160936_family.soft.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE160nnn/GSE160936/soft/GSE160936_family.soft.gz", "fast",
        "GSE160936 original GSM metadata, repeated donor regions"),
    "GSE249315_family.soft.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE249nnn/GSE249315/soft/GSE249315_family.soft.gz", "fast",
        "GSE249315 398 original donor-region-stimulus samples"),
    "GSE249315_Raw_Counts.txt.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE249nnn/GSE249315/suppl/GSE249315_Raw_Counts.txt.gz", "fast",
        "GSE249315 original estimated-count matrix (some fractional entries); paired microglial stimulus control"),
    "GSE254205_family.soft.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE254nnn/GSE254205/soft/GSE254205_family.soft.gz", "fast",
        "GSE254205 original per-GSM assay design"),
    "GSE254205_iMG_AB_GNE_treatment_RNA_Seq.tar.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE254nnn/GSE254205/suppl/GSE254205_iMG_AB_GNE_treatment_RNA_Seq.tar.gz", "fast",
        "A-beta and GNE-317 perturbation transcriptomes in human iPSC-derived microglia"),
    "GSE254205_iMG_LD_sort_RNA_seq.tar.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE254nnn/GSE254205/suppl/GSE254205_iMG_LD_sort_RNA_seq.tar.gz", "fast",
        "APOE genotype and lipid-droplet high/low sorted iMG RNA-seq"),
    "GSE254205_human_APOE3_IPSCmicroglia_ATAC.tar.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE254nnn/GSE254205/suppl/GSE254205_human_APOE3_IPSCmicroglia_ATAC.tar.gz", "fast",
        "Source-supplied iMG ATAC comparisons, non-SEAAD donors"),
    "GSE264648_Fancy_2024_supplementary_data.xlsx": (
        "https://static-content.springer.com/esm/art%3A10.1007%2Fs00401-024-02727-9/MediaObjects/401_2024_2727_MOESM15_ESM.xlsx", "fast",
        "Fancy et al. 2024 publisher-provided supplementary data, including imaging mass cytometry tables"),
    "GSE160936_RAW.tar": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE160nnn/GSE160936/suppl/GSE160936_RAW.tar", "full",
        "24 GEO libraries / approximately 12 original human donors, two brain regions"),
    "GSE254205_ad_raw.h5ad.gz": (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE254nnn/GSE254205/suppl/GSE254205_ad_raw.h5ad.gz", "full",
        "Source AD control and APOE donor-level snRNA assay, not iPSC samples"),
}

# Pinned against the genuine original files verified in the analysis source run;
# checks do not rely on a newly created local manifest or filename alone.
PINNED_SHA256 = {
    "gencode.v46.annotation.gtf.gz": "82b0e52bc4956486528152e3850660b3c41767ab103d87949e41d38f92ef8b38",
    "Saul2022_MOESM4.xlsx": "812770a73c8864fc6b45e1cc7b9deabbb2e50a0fbee564aa1b4a219debb90bcd",
    "ReactomePathways.gmt.zip": "6056fcd95dc8f09740c8bb64c2765bea1386ce91b9b19cd10bcd45d30451805c",
    "GSE264648_metadata_microglia.rds.gz": "609c3b1b1c2def1537b5e3b69e769d1ec589d6024b424098d197f0afe14854ca",
    "GSE264648_counts_microglia.rds.gz": "9bec63a5d27a51c6e5bf8473745807f1833eccbfddb1f18963f4fe8b7ddbfb13",
    "GSE160936_family.soft.gz": "950e0906feded815b5868324f4e83dfa87f552a5ddbb004ce4594d63a48f5cf6",
    "GSE249315_family.soft.gz": "ae2e1892eecca07c5d5ce8b4416bc55f8a5afc5f9b60baa10a85e8609a87b9c2",
    "GSE249315_Raw_Counts.txt.gz": "d71d6414facb7dd5aeca8283925aaa413861f1548acd1569cf5bb9f3cc272821",
    "GSE254205_family.soft.gz": "af565ae0fa8afd70c9b688490dc529f86ab5b5eb43184174c38f4939adad4f17",
    "GSE254205_iMG_AB_GNE_treatment_RNA_Seq.tar.gz": "ae3761514b5ac0bf37ae727ab956f6e6bee70c4dab52519ab2f20cc9a322d569",
    "GSE254205_iMG_LD_sort_RNA_seq.tar.gz": "b85a8d6630dd5805ef2d5de1ad11cd57d0d7293e3370dc3bc2574f8dfe0a40be",
    "GSE254205_human_APOE3_IPSCmicroglia_ATAC.tar.gz": "65046cbe82780307e31bed3744de0977ac93d23c6db89d4d9cf78dc95c6cb313",
    "GSE264648_Fancy_2024_supplementary_data.xlsx": "b0756a6bc3696057af3cc4a3a5abb811954fda7e022847e1319631c8d36ec635",
    "GSE160936_RAW.tar": "402fe877c6dccfaddc61690e1259007ec3162315b384d2435ff04f62a8600135",
    "GSE254205_ad_raw.h5ad.gz": "eb351dc74725b5aaa260234b3891cfa74f398512880af69d8d6bd6abac5dfa0e",
}


def checksum(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def run(tier: str, verify_only: bool = False) -> list[dict]:
    if tier not in {"fast", "full", "all"}:
        raise ValueError("tier must be fast, full, or all")
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    previous = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else []
    old = {r["filename"]: r for r in previous}
    selected = {n: value for n, value in SOURCES.items()
                if value[1] == "fast" or tier in {"full", "all"}}
    records = []
    for name, (url, category, description) in selected.items():
        if name not in PINNED_SHA256 or len(PINNED_SHA256[name]) != 64:
            raise ValueError(f"Missing independent pinned original source hash: {name}")
        path = EXTERNAL / name
        if not path.is_file():
            if verify_only:
                raise FileNotFoundError(f"Missing external-evidence analysis verified public source: {name}")
            print(f"Downloading authentic public source: {name}", flush=True)
            # Read-only public publisher/GEO servers occasionally return 503.
            # Retry the same immutable URL; never replace a checksum mismatch.
            for attempt in range(4):
                try:
                    fetch(url, path)
                    break
                except OSError:
                    if attempt == 3:
                        raise
                    time.sleep(min(2 ** attempt, 8))
        digest = checksum(path)
        if digest != PINNED_SHA256[name]:
            raise ValueError(f"Pinned original-source SHA256 mismatch for {name}: {digest}")
        expected = old.get(name, {}).get("sha256")
        if expected is not None and digest != expected:
            raise ValueError(f"external-evidence analysis source checksum changed for {name}: {digest} != {expected}")
        records.append({"filename": name, "source_url": url, "tier": category,
                        "description": description, "sha256": digest,
                        "size_bytes": path.stat().st_size})
        print(f"Verified {name}: {path.stat().st_size:,} bytes; SHA256={digest[:12]}", flush=True)
    if not verify_only:
        all_records = {**old, **{row["filename"]: row for row in records}}
        MANIFEST.write_text(json.dumps([all_records[n] for n in sorted(all_records)],
                                       indent=2) + "\n")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", choices=["fast", "full", "all"], default="fast")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    run(args.tier, args.verify_only)
