"""Genuine GSE249315 (stimulation) and GSE254205 (lipid/Aβ) specificity.

Analysis unit: donor-region for paired original human microglia; separate
biological/technical culture replicates for iPSC perturbations. Neither dataset
is misrepresented as a disease patient validation of SEA-AD Micro-PVM_3.
"""
from __future__ import annotations

import io
import gzip
import json
import re
import tarfile

import numpy as np
import pandas as pd
from scipy import stats

from geroscience.analysis import ROOT, bh_adjust
from geroscience.source_signatures import (source_gene_map, gencode_gene_map,
                                       gene_symbol_counts, programs, scores)

EXT = ROOT / "data/external"
RES = ROOT / "results"
REP = ROOT / "reports"


def geo_titles_and_accessions(soft_path, actual_libraries: pd.Index) -> pd.DataFrame:
    """Verify deposited quantification columns against independent GEO GSM titles.

    A GSM is a source library, **not** proof of a unique biological donor.
    The source 69-vs-67 donor-label discrepancy remains unresolved.
    """
    rows = []
    current = {}
    with gzip.open(soft_path, "rt", errors="replace") as source:
        for line in source:
            if line.startswith("^SAMPLE = "):
                if current:
                    rows.append(current)
                current = {"GSM": line.partition(" = ")[2].strip()}
            elif line.startswith("!Sample_title = "):
                current["library"] = line.partition(" = ")[2].strip()
            elif line.startswith("!Sample_geo_accession = "):
                accession = line.partition(" = ")[2].strip()
                if current.get("GSM") != accession:
                    raise ValueError("GEO sample accession disagrees with original SOFT sample block")
        if current:
            rows.append(current)
    data = pd.DataFrame(rows)
    if len(data) != len(actual_libraries) or data.GSM.duplicated().any() or data.library.duplicated().any():
        raise ValueError("GSE249315 GEO source GSM-to-title mapping incomplete or duplicated")
    # The deposited count matrix abbreviates IFN-gamma as "IFNy" while the
    # *independently deposited* GEO sample titles use "IFNgamma". Their exact
    # strings are not the sample identity: donor + region + biologically
    # canonicalized stimulus is. The genuine title difference is preserved.
    geo = pd.DataFrame([parse_stimulus_title(title) for title in data.library])
    geo["GSM"] = data.GSM
    geo = geo.rename(columns={"library": "original_GEO_title"})
    count = pd.DataFrame([parse_stimulus_title(str(title)) for title in actual_libraries])
    keys = ["donor", "region", "stimulus"]
    if geo.duplicated(keys).any() or count.duplicated(keys).any():
        raise ValueError("GSE249315 GEO sample condition not one-to-one; refuse ambiguous GSM mapping")
    merged = count.merge(geo[[*keys, "GSM", "original_GEO_title"]],
                         on=keys, validate="one_to_one", how="left")
    if merged.GSM.isna().any() or len(merged) != len(actual_libraries):
        missing = merged.loc[merged.GSM.isna(), "library"].tolist()
        raise ValueError(f"GSE249315 genuine GEO sample condition mismatch, e.g. {missing[:3]}")
    merged["raw_title_equals_GEO_title"] = merged.library.eq(merged.original_GEO_title)
    if merged.GSM.duplicated().any():
        raise ValueError("GSE249315 source GSM reused across quantification libraries")
    return merged.sort_values("library").reset_index(drop=True)


def parse_stimulus_title(title: str) -> dict:
    """Parse unmodified source library names without equating regions/donors."""
    m = re.fullmatch(r"([^-]+-[^-]+)-([^-]+)-(.+)", title)
    if m is None:
        raise ValueError(f"Unknown GSE249315 sample title {title}")
    donor, region, stimulus = m.groups()
    canonical = {"IFNy": "IFNgamma", "IFNgamma": "IFNgamma",
                 "unstim": "unstim"}
    return {"library": title, "donor": donor, "region": region,
            "donor_region": donor + "|" + region,
            "stimulus": canonical.get(stimulus, stimulus)}


def paired_delta(table: pd.DataFrame, unit: str = "donor_region",
                 reference: str = "unstim") -> pd.DataFrame:
    """One sample per source unit/condition; never count repeated cells as n."""
    if table.duplicated([unit, "stimulus", "signature"]).any():
        raise ValueError("Duplicated original unit/stimulus/signature")
    aligned = table.pivot(index=[unit, "signature"], columns="stimulus", values="score")
    if reference not in aligned:
        raise ValueError("No matched unstimulated source controls")
    rows = []
    for stim in sorted(set(table.stimulus) - {reference}):
        for signature in sorted(table.signature.unique()):
            try:
                pair = aligned.loc[(slice(None), signature), [reference, stim]].dropna()
            except KeyError:
                continue
            # Patient samples originate from several brain regions. Average
            # within-person, within-region differences by original textual
            # donor ID BEFORE inferential tests to avoid ROI/region pseudoreplication.
            regional_diff = pair[stim] - pair[reference]
            donor_names = [str(x).split("|")[0] for x in regional_diff.index.get_level_values(0)]
            collapsed = pd.Series(regional_diff.to_numpy(dtype=float), index=donor_names).groupby(level=0).mean()
            diff = collapsed.to_numpy(dtype=float)
            if len(diff) < 3:
                continue
            t = stats.ttest_1samp(diff, 0)
            ci = stats.t.interval(.95, len(diff) - 1, loc=diff.mean(),
                                  scale=stats.sem(diff))
            rows.append({"stimulus": stim, "signature": signature,
                         "n_paired_donor_regions": len(regional_diff),
                         "n_paired_donor_label_clusters": len(diff),
                         "mean_stim_minus_unstim": float(diff.mean()),
                         "sd_paired_change": float(diff.std(ddof=1)),
                         "ci_low": ci[0], "ci_high": ci[1], "p_paired": t.pvalue,
                         "unit": "source donor label after averaging matched donor-region changes"})
    result = pd.DataFrame(rows)
    if not result.empty:
        result["q_BH_all_stimuli_signatures"] = bh_adjust(result.p_paired.to_numpy())
    return result


def gse249315(mapping: dict[str, str], sets: dict[str, set]) -> dict:
    path = EXT / "GSE249315_Raw_Counts.txt.gz"
    original = pd.read_csv(path, sep=r"\s+", index_col=0)
    original.columns = original.columns.astype(str).str.strip('"')
    meta = pd.DataFrame([parse_stimulus_title(lib) for lib in original.columns])
    if len(meta) != 398 or len(original.columns) != 398:
        raise ValueError("GSE249315 expected 398 authentic original stimulus libraries")
    verified_accessions = geo_titles_and_accessions(
        EXT / "GSE249315_family.soft.gz", original.columns)
    verified_accessions.to_csv(RES / "GSE249315_independent_GSM_title_check.csv", index=False)
    # NOTE: the deposited 398-count matrix has 69 distinct textual donor
    # prefixes although the article states 67 people. No undocumented alias
    # correction or donor merging is allowed; test matched textual IDs only.
    if not (65 <= meta.donor.nunique() <= 75):
        raise ValueError("Unexpected GSE249315 original donor-ID count")
    # GEO explicitly names this table Raw_Counts, but ~12% of entries
    # are fractional (e.g., 75.98). This is *not* raw integer UMI data.
    # Valid for descriptive normalized program scoring, NEVER edgeR exact counts.
    sym, audit = gene_symbol_counts(original, mapping, require_integer=False,
                                    min_mapping_fraction=0.65)
    pts, coverage = scores(sym, sets)
    pts = pts.merge(meta, on="library", validate="many_to_one")
    contrasts = paired_delta(pts)
    meta.to_csv(RES / "GSE249315_GEO_source_libraries.csv", index=False)
    coverage.to_csv(RES / "GSE249315_signature_gene_coverage.csv", index=False)
    pts.to_csv(RES / "GSE249315_stimulus_signature_scores.csv", index=False)
    contrasts.to_csv(RES / "GSE249315_donor_region_paired_stimuli.csv", index=False)
    return {"source": "GSE249315", "original_donor_labels_in_raw_counts": int(meta.donor.nunique()),
            "original_publication_reports_donors": 67,
            "unresolved_alias_QC": "69 raw label prefixes versus 67 people reported; do not merge by guess",
            "original_GEO_GSM_titles_verified_against_count_columns": True,
            "original_raw_vs_GEO_abbreviation_mismatch_n": int((~verified_accessions.raw_title_equals_GEO_title).sum()),
            "n_GSM_accessions_verified": len(verified_accessions),
            "original_libraries": len(meta), "distinct_donor_regions": meta.donor_region.nunique(),
            "matched_stimulus_tests": len(contrasts), **audit,
            "interpretation": "human donor-region ex vivo stimulus response, NOT AD donor validation"}


def read_star_archive(path) -> tuple[pd.DataFrame, pd.DataFrame]:
    sample = {}
    is_lipid_sort = "LD_sort" in str(path)
    with tarfile.open(path, "r:gz") as source:
        for member in source.getmembers():
            if not member.isfile() or not member.name.endswith("ReadsPerGene.out.tab"):
                continue
            f = source.extractfile(member)
            if f is None:
                raise ValueError(f"Unreadable STAR file {member.name}")
            data = pd.read_csv(io.BytesIO(f.read()), sep="\t", index_col=0,
                               header=None if is_lipid_sort else "infer",
                               names=["Gene", "Counts"] if is_lipid_sort else None)
            if "Counts" not in data.columns:
                raise ValueError("STAR counts require original Gene / Counts headers")
            counts = data["Counts"]
            if counts.isna().any() or (counts < 0).any():
                raise ValueError("Invalid original iMG STAR read counts")
            sample[member.name.split("/")[-1].replace("ReadsPerGene.out.tab", "")] = counts
    if not sample:
        raise ValueError(f"Missing source STAR tables: {path}")
    frame = pd.DataFrame(sample).fillna(0)
    return frame, pd.DataFrame({"library": list(sample)})


def culture_comparisons(scores_table: pd.DataFrame, meta: pd.DataFrame,
                        comparisons: list[tuple[str, str, str, str]]) -> pd.DataFrame:
    """Descriptive iPSC replicate contrasts; NOT independent human donor inference."""
    merged = scores_table.merge(meta, on="library", validate="many_to_one")
    rows = []
    for genotype, a, b, title in comparisons:
        subset = merged.loc[merged.genotype == genotype]
        for signature in sorted(subset.signature.unique()):
            left = subset.loc[(subset.condition == a) & (subset.signature == signature), "score"]
            right = subset.loc[(subset.condition == b) & (subset.signature == signature), "score"]
            if len(left) < 2 or len(right) < 2:
                continue
            _, p = stats.ttest_ind(right, left, equal_var=False)
            rows.append({"contrast": title, "genotype": genotype,
                         "signature": signature, "n_condition_a": len(left),
                         "n_condition_b": len(right), "mean_b_minus_a": float(right.mean() - left.mean()),
                         "p_welch_exploratory": p,
                         "limitation": "iPSC culture replicates; no patient-level inference"})
    result = pd.DataFrame(rows)
    if not result.empty:
        result["q_BH_all_culture_exploratory"] = bh_adjust(result.p_welch_exploratory.to_numpy())
    return result


def gse254205(mapping: dict[str, str], sets: dict[str, set]) -> dict:
    results = []
    for label, file in [
        ("amyloid_ab", "GSE254205_iMG_AB_GNE_treatment_RNA_Seq.tar.gz"),
        ("lipid_ld", "GSE254205_iMG_LD_sort_RNA_seq.tar.gz")
    ]:
        counts, meta = read_star_archive(EXT / file)
        if label == "amyloid_ab":
            if set(meta.library) != {f"{s}_rep{i}" for s in ("AB", "AB_GNE", "NT") for i in range(1,4)}:
                raise ValueError("GSE254205 Aβ/GNE original 3-replicate design unexpected")
            meta["genotype"] = "APOE4/4"
            meta["condition"] = meta.library.str.replace(r"_rep[123]$", "", regex=True)
            meta["replicate"] = meta.library.str.extract(r"rep([123])$").astype(int)
            contrasts = [("APOE4/4", "NT", "AB", "Aβ_vs_NT"),
                         ("APOE4/4", "AB", "AB_GNE", "GNE_given_Aβ")]
        else:
            # Source labels '33'/'44' refer to isogenic APOE genotype,
            # not two independently sampled human participant cohorts.
            met = meta.library.str.extract(r"^(33|44)_LD_(pos|neg)_rep([12])$")
            if met.isna().any().any() or len(meta) != 8:
                raise ValueError("GSE254205 LD-high/low original samples unexpected")
            meta["genotype"] = met[0].map({"33": "APOE3/3", "44": "APOE4/4"})
            meta["condition"] = met[1]
            meta["replicate"] = met[2].astype(int)
            contrasts = [("APOE3/3", "neg", "pos", "LD_high_vs_low_APOE3"),
                         ("APOE4/4", "neg", "pos", "LD_high_vs_low_APOE4")]
        sym, audit = gene_symbol_counts(counts, mapping, already_symbols=(label == "lipid_ld"),
                                        min_mapping_fraction=0.65)
        pts, coverage = scores(sym, sets)
        comparisons = culture_comparisons(pts, meta, contrasts)
        prefix = "GSE254205_" + label
        meta.to_csv(RES / f"{prefix}_original_design.csv", index=False)
        coverage.to_csv(RES / f"{prefix}_gene_coverage.csv", index=False)
        pts.merge(meta, on="library", validate="many_to_one").to_csv(
            RES / f"{prefix}_signature_scores.csv", index=False)
        comparisons.to_csv(RES / f"{prefix}_exploratory_contrasts.csv", index=False)
        results.append({"assay": label, "n_culture_libraries": len(meta),
                        "n_exploratory_signature_tests": len(comparisons), **audit})
    return {"source": "GSE254205", "assays": results,
            "interpretation": "isogenic iPSC microglial perturbation and lipid stress, NOT independent Alzheimer donors"}


def main():
    RES.mkdir(exist_ok=True)
    REP.mkdir(exist_ok=True)
    mapping, provenance = gencode_gene_map()
    previous_mapping, previous_provenance = source_gene_map()
    common = set(mapping) & set(previous_mapping)
    provenance["legacy_partial_gene_map"] = previous_provenance
    provenance["legacy_overlap_n"] = len(common)
    provenance["legacy_symbol_disagreement_n"] = sum(
        mapping[k] != previous_mapping[k] for k in common)
    sets = programs()
    summaries = [gse249315(mapping, sets), gse254205(mapping, sets)]
    audit = {"analysis": "public genuine RNA count matrices", "gene_symbol_mapping": provenance,
             "program_source": "frozen original SEA-AD 60-up and 60-down M3 markers, plus SenMayo and DAM",
             "datasets": summaries,
             "limitations": "Source supplementary annotation gene universe is partial; sample-level clinical independence must not be implied."}
    (RES / "specificity_source_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    (REP / "specificity.md").write_text(
        "# Ex vivo inflammation and in-vitro lipid-stress specificity controls\n\n"
        f"GSE249315: **{summaries[0]['original_donor_labels_in_raw_counts']} raw donor labels** "
        f"(publication reports {summaries[0]['original_publication_reports_donors']} individuals; unresolved alias discrepancy), "
        f"**{summaries[0]['original_libraries']} libraries**, "
        f"**{summaries[0]['matched_stimulus_tests']} paired stimulation/signature tests**. "
        "First match within original donor-region, then average changes within textual donor "
        "to avoid multiple-region pseudoreplication. Report both sample and donor-cluster n.\n\n"
        "GSE254205: genuine original Aβ/GNE and APOE-isogenic LD-high/low "
        "iPSC microglia count contrasts. Do not treat replicate cultures as independent "
        "human brains. All tests exploratory and BH-corrected across their families.\n\n"
        "Transcriptome mapping uses pinned GENCODE v46 complete GRCh38 gene "
        "annotations. The partial Fancy 2024 S3 mapping is retained only "
        "for concordance audit. Coverage tables list measured fractions; "
        "unmapped fractions above the predefined gate cause failure.\n")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
