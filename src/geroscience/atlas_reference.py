"""External 2026 myeloid atlas: source-author subtype/program concordance.

No label transfer and no identity equivalence to SEA-AD M3 are claimed.
The CZI H5AD author labels must be explicitly inspected; biological donors,
never cells, are the units of paired descriptive comparisons.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse, stats

from geroscience.analysis import ROOT, bh_adjust
from geroscience.donor_pseudobulk import get_gene_sets
from geroscience.sparse_h5ad import decode_h5ad_field
from geroscience.microglia_state import DAM_PROXY
from geroscience.disjoint_programs import disjoint_sets
from geroscience.atlas_program_sensitivity import (
    audit_donor_diagnoses, diagnosis_stratified_reference, diagnosis_execution_status,
    marker_exclusion_sensitivity, marker_exclusion_sets,
)
from geroscience.atlas_composition import (
    source_donor_covariates, donor_state_composition, composition_association,
)
from geroscience.atlas_capture_sensitivity import capture_threshold_sensitivity
from geroscience.atlas_source_robustness import source_stratified_composition


ATLAS = ROOT / "data/external/atlas"
RESULTS = ROOT / "results"
LABEL_CANDIDATES = ("subtype", "subtype_label", "author_subtype", "cell_subtype",
                    "subtype_name", "author_cell_type", "cell_type_fine", "cell_type_level_2",
                    "fine_cell_type", "cluster_label", "cluster", "SubType")


def inspect_h5ad(path: Path) -> dict:
    with h5py.File(path, "r") as h5:
        if "obs" not in h5 or "var" not in h5:
            raise ValueError("H5AD observation or feature metadata absent")
        obs = h5["obs"]
        keys = sorted(obs.keys())
        shape = tuple(int(v) for v in h5["X"].attrs.get("shape", ())) if "X" in h5 else ()
        candidates = []
        for key in LABEL_CANDIDATES:
            if key not in obs:
                continue
            item = obs[key]
            if isinstance(item, h5py.Group) and "categories" in item:
                cat = item["categories"][:]
                candidates.append({"column": key, "n_categories": len(cat),
                                   "first_labels": [v.decode() if isinstance(v, bytes) else str(v)
                                                    for v in cat[:35]]})
        return {"path": str(path.relative_to(ROOT)), "source_cells_matrix": list(shape),
                "obs_columns": keys, "candidate_author_subtype_columns": candidates,
                "raw_X_available": "raw" in h5 and "X" in h5["raw"],
                "raw_counts_layer_available": "layers" in h5 and "counts" in h5["layers"],
                "scope": "source metadata inspection, not an inferential outcome"}


def _read_source_obs(group: h5py.Group, name: str) -> np.ndarray:
    if name not in group:
        raise ValueError("Original H5AD field not found; specify an existing author annotation: " + name)
    return decode_h5ad_field(group, name).astype(str)


def _original_counts(h5: h5py.File) -> tuple[h5py.Group, h5py.Group, str]:
    options = (("raw/X", "raw/var"), ("layers/counts", "var"), ("X", "var"))
    for matrix_key, features in options:
        if matrix_key not in h5 or features not in h5:
            continue
        mat = h5[matrix_key]
        if not isinstance(mat, h5py.Group) or mat.attrs.get("encoding-type") != "csr_matrix":
            continue
        if np.any(~np.isfinite(mat["data"][:min(30000, len(mat["data"]))])):
            raise ValueError("Source count matrix has nonfinite entries")
        check = mat["data"][:min(30000, len(mat["data"]))]
        if (check >= 0).all() and np.allclose(check, np.rint(check), atol=1e-7):
            return mat, h5[features], matrix_key
    raise ValueError("No proven integer-valued CSR original UMI layer: do not treat lognormalized X as counts")


def _source_gene_index(group: h5py.Group, requested: set[str]) -> tuple[dict[str, int], dict]:
    """Use only source features with a unique symbol and a unique feature ID.

    Gene-symbol duplicates can arise from distinct source identifiers and must
    not be resolved by choosing an arbitrary first/last column or adding UMI
    columns without a documented gene-level equivalence. Ambiguous features
    are omitted from scoring, with a complete source-data coverage audit.
    """
    if "feature_name" in group:
        symbol_field = "feature_name"
    elif "gene_symbols" in group:
        symbol_field = "gene_symbols"
    else:
        symbol_field = "_index" if "_index" in group else "index"
    symbols = _read_source_obs(group, symbol_field)
    symbols = np.char.strip(symbols.astype(str))
    if len(symbols) == 0:
        raise ValueError("Original atlas feature annotation is empty")
    if np.mean(np.char.startswith(symbols, "ENSG")) > .5:
        raise ValueError("Source feature identifiers are Ensembl IDs; supply verified feature_name mapping")
    id_field = "_index" if "_index" in group else "index" if "index" in group else None
    identifiers = (_read_source_obs(group, id_field).astype(str)
                   if id_field is not None else None)
    if identifiers is not None and len(identifiers) != len(symbols):
        raise ValueError("Original atlas feature IDs and gene symbols have different dimensions")
    symbol_counts = Counter(symbols.tolist())
    id_counts = Counter(identifiers.tolist()) if identifiers is not None else Counter()
    invalid = {"", "NA", "N/A", "nan", "NaN", "None", "null", "unknown"}
    index: dict[str, int] = {}
    ambiguous_symbols: set[str] = set()
    invalid_symbols: set[str] = set()
    for col, symbol in enumerate(symbols):
        if symbol in invalid or symbol.startswith("ENSG"):
            invalid_symbols.add(symbol)
            continue
        if symbol_counts[symbol] != 1:
            ambiguous_symbols.add(symbol)
            continue
        if identifiers is not None and (identifiers[col] in invalid or id_counts[identifiers[col]] != 1):
            ambiguous_symbols.add(symbol)
            continue
        index[symbol] = col
    excluded_requested = requested & (ambiguous_symbols | invalid_symbols)
    audit = {
        "source_symbol_field": symbol_field,
        "source_feature_identifier_field": id_field,
        "n_source_feature_rows": len(symbols),
        "n_source_unique_unambiguous_symbols": len(index),
        "n_source_duplicate_symbol_aliases": sum(n > 1 for n in symbol_counts.values()),
        "n_source_duplicate_feature_identifiers": sum(n > 1 for n in id_counts.values()),
        "n_requested_unique_gene_symbols": len(requested),
        "n_requested_assayed_unambiguous_symbols": len(requested & index.keys()),
        "n_requested_ambiguous_or_invalid_symbols": len(excluded_requested),
        "requested_excluded_ambiguous_or_invalid_symbols": sorted(excluded_requested),
        "requested_not_in_source_symbols": sorted(requested - set(symbol_counts)),
        "mapping_rule": "unique gene symbol AND unique original feature identifier; all ambiguous rows excluded without merging",
    }
    return index, audit


def donor_subtype_means(path: Path, author_subtype: str, gene_sets: dict[str, set[str]]) -> tuple[pd.DataFrame, dict]:
    with h5py.File(path, "r") as h5:
        obs = h5["obs"]
        donor = _read_source_obs(obs, "donor_id")
        fine = _read_source_obs(obs, author_subtype)
        broad = _read_source_obs(obs, "cell_type")
        if len(donor) != len(fine) or len(donor) != len(broad):
            raise ValueError("Original atlas metadata column lengths differ")
        source_micro = np.char.lower(broad.astype(str)) == "microglial cell"
        if source_micro.sum() < 1000 or len(set(fine[source_micro])) < 4:
            raise ValueError("Requested column is not a valid multi-state source microglia label")
        if len(set(donor[source_micro])) < 25:
            raise ValueError("Too few verified original atlas microglial donors")
        if {"", "nan", "NA", "unknown"} & set(donor[source_micro]):
            raise ValueError("Missing original donor identifiers")
        diagnoses, diagnosis_audit = audit_donor_diagnoses(obs, donor, source_micro)
        mat, var, layer = _original_counts(h5)
        n, n_genes = map(int, mat.attrs["shape"])
        original = {s: set(g) for s, g in gene_sets.items()
                    if s != "SenMayo_DAM19_shared"}
        requested = set().union(*original.values())
        index, feature_audit = _source_gene_index(var, requested)
        if len(donor) != n or len(index) > n_genes or feature_audit["n_source_feature_rows"] != n_genes:
            raise ValueError("Original atlas count row/gene dimensions mismatch the metadata")
        selected_genes = sorted(requested & index.keys())
        measured = {s: sorted(g & set(selected_genes)) for s, g in original.items()}
        if any(len(g) < 3 for g in measured.values()):
            raise ValueError("Insufficient unambiguously mapped source genes in at least one independent signature; "
                             + json.dumps({k: {"mapped": len(v), "requested": len(original[k])}
                                           for k, v in measured.items()}, sort_keys=True))
        cols = [index[g] for g in selected_genes]
        col_in_subset = {g: i for i, g in enumerate(selected_genes)}
        key = pd.Series(donor[source_micro] + "|" + fine[source_micro]).unique().tolist()
        if any("|" in x for x in donor[source_micro]) or any("|" in x for x in fine[source_micro]):
            raise ValueError("Author subtype or donor contains ambiguous key delimiter")
        keys = sorted(key)
        lookup = {x: i for i, x in enumerate(keys)}
        codes = np.full(n, -1, dtype=np.int32)
        codes[source_micro] = [lookup[x] for x in donor[source_micro] + "|" + fine[source_micro]]
        score_sums = np.zeros((len(keys), len(measured)), dtype=np.float64)
        sizes = np.zeros(len(keys), dtype=np.int64)
        indptr = mat["indptr"][:]
        if len(indptr) != n+1 or indptr[-1] != len(mat["data"]):
            raise ValueError("Original atlas CSR sparse pointers invalid")
        for left in range(0, n, 4096):
            right = min(n, left+4096)
            codes_here = codes[left:right]
            use = codes_here >= 0
            if not use.any():
                continue
            p0, p1 = int(indptr[left]), int(indptr[right])
            values = mat["data"][p0:p1]
            if (values < 0).any() or not np.isfinite(values).all() or not np.allclose(values, np.rint(values), atol=1e-7):
                raise ValueError("Assay contains noninteger/nonpositive values: not raw UMI counts")
            block = sparse.csr_matrix((values, mat["indices"][p0:p1],
                                       indptr[left:right+1]-p0), shape=(right-left, n_genes))
            depth = np.asarray(block[use].sum(axis=1)).ravel()
            if np.any(depth <= 0):
                raise ValueError("Source microglial cell has zero UMI depth")
            selected = block[use][:, cols].toarray().astype(np.float64)
            selected = np.log2(1.0 + 1e4 * selected/depth[:, None])
            groups = codes_here[use]
            for i, (_signature, selected_genes_in_set) in enumerate(measured.items()):
                cell_scores = selected[:, [col_in_subset[g] for g in selected_genes_in_set]].mean(axis=1)
                np.add.at(score_sums[:, i], groups, cell_scores)
            np.add.at(sizes, groups, 1)
        if (sizes <= 0).any() or sizes.sum() != source_micro.sum():
            raise ValueError("Incomplete source microglia cell-to-donor subtype aggregation")
    result = pd.DataFrame({"source_original_donor": [x.split("|")[0] for x in keys],
                           "source_author_subtype": [x.split("|", 1)[1] for x in keys],
                           "n_author_cells": sizes})
    result["source_disease_group"] = result.source_original_donor.map(diagnoses).fillna("UNRESOLVED")
    for i, signature in enumerate(measured):
        result["mean_logCP10k_" + signature] = score_sums[:, i] / sizes
    receipt = {"input": str(path.relative_to(ROOT)), "author_subtype_column": author_subtype,
               "n_assayed_cells": n, "n_source_microglial_cells": int(source_micro.sum()),
               "n_source_microglial_donors": int(len(set(donor[source_micro]))),
               "source_author_subtypes": sorted(set(fine[source_micro])),
               "source_expression_layer": layer,
               "measured_genes_in_signatures": {k: len(v) for k, v in measured.items()},
               "requested_genes_in_signatures": {k: len(v) for k, v in original.items()},
               "feature_identity_audit": feature_audit,
               "source_AD_Control_diagnosis_audit": diagnosis_audit,
               "inference": "original donor/subtype descriptive expression scores only, not transferred M3 labels"}
    return result, receipt


def gpnmb_matched_reference(data: pd.DataFrame) -> pd.DataFrame:
    """Only source-author GPNMB-named states; never relabel arbitrary M3."""
    names = sorted(set(data.source_author_subtype))
    matched = [name for name in names if "GPNMB" in name.upper()]
    if len(matched) != 1:
        return pd.DataFrame([{"status": "ABSTAINED_AUTHOR_GPNMB_SUBTYPE_UNIDENTIFIED",
                              "reason": f"Exactly one published GPNMB-labeled subtype required, got {len(matched)}"}])
    t = data.loc[data.n_author_cells >= 5].copy()
    ref = t.loc[t.source_author_subtype.eq(matched[0])].set_index("source_original_donor")
    others = t.loc[~t.source_author_subtype.eq(matched[0])].copy()
    # Equal weight per original author subtype before paired donor comparison;
    # no cell-level pseudo-replication or inappropriate pooled-cell tests.
    other_avg = others.groupby("source_original_donor", observed=True).mean(numeric_only=True)
    shared = ref.index.intersection(other_avg.index)
    if len(shared) < 15:
        return pd.DataFrame([{"status": "ABSTAINED_TOO_FEW_PAIRED_ORIGINAL_DONORS",
                              "n_paired_original_donors": len(shared)}])
    results = []
    for col in [c for c in t if c.startswith("mean_logCP10k_")]:
        delta = ref.loc[shared, col].to_numpy() - other_avg.loc[shared, col].to_numpy()
        p = float(stats.wilcoxon(delta).pvalue) if np.any(delta) else 1.0
        results.append({"status": "EXPLORATORY_AUTHOR_GPNMB_REFERENCE",
                        "signature": col.removeprefix("mean_logCP10k_"),
                        "n_paired_original_donors": len(shared),
                        "mean_GPNMB_subtype_minus_other_subtypes": float(delta.mean()),
                        "p_wilcoxon_donor_paired": p,
                        "biological_limit": "GPNMB name is source-labelled, not SEA-AD M3 identity"})
    frame = pd.DataFrame(results)
    frame["q_BH_reference_signatures"] = bh_adjust(frame.p_wilcoxon_donor_paired.to_numpy())
    return frame


def save_source_donor_analyses(path: Path, tier: str, scores: pd.DataFrame,
                              receipt: dict) -> None:
    """Regenerate donor-composition and capture-QC from authentic source obs.

    Source author subtype counts are reused; the original matrix is untouched.
    The complete original donor universe remains fixed across these analyses.
    """
    with h5py.File(path, "r") as h5:
        obs = h5["obs"]
        donor = _read_source_obs(obs, "donor_id")
        cell_type = _read_source_obs(obs, "cell_type")
        micro = np.char.lower(cell_type) == "microglial cell"
        if (int(micro.sum()) != receipt["n_source_microglial_cells"] or
                len(set(donor[micro])) != receipt["n_source_microglial_donors"]):
            raise ValueError("Source donor/cell counts changed before composition analysis")
        covariates, covariate_audit = source_donor_covariates(obs, donor, micro)
    composition = donor_state_composition(scores, covariates)
    association, adjusted_audit = composition_association(composition)
    source_robustness = source_stratified_composition(composition)
    eligibility, within, interaction = capture_threshold_sensitivity(scores)
    prefix = f"atlas_{tier}_"
    composition.to_csv(RESULTS / (prefix + "donor_composition.csv"), index=False)
    association.to_csv(RESULTS / (prefix + "composition_association.csv"), index=False)
    source_robustness.to_csv(RESULTS / (prefix + "source_stratified_composition.csv"), index=False)
    eligibility.to_csv(RESULTS / (prefix + "capture_threshold_eligibility.csv"), index=False)
    within.to_csv(RESULTS / (prefix + "capture_threshold_stratified.csv"), index=False)
    interaction.to_csv(RESULTS / (prefix + "capture_threshold_interaction.csv"), index=False)
    receipt["source_composition_covariate_audit"] = covariate_audit
    receipt["source_composition_association_audit"] = adjusted_audit
    receipt["source_composition_status"] = (
        "EXPLORATORY_DONOR_COMPOSITION_EXECUTED" if association.status.iloc[2].startswith("EXPLORATORY")
        else "DESCRIPTIVE_ONLY_ADJUSTED_MODEL_ABSTAINED")
    receipt["source_stratified_composition_status"] = (
        "EXPLORATORY_ORIGINAL_SOURCE_STRATIFIED" if source_robustness.status.eq(
            "EXPLORATORY_WITHIN_ORIGINAL_SOURCE").any() else "ABSTAINED_NO_TESTABLE_SHARED_SOURCE")
    receipt["source_cell_capture_threshold_sensitivity"] = "EXPLORATORY_THRESHOLDS_EXECUTED"


def refresh_atlas_diagnosis(path: Path, tier: str, registry_row: dict) -> dict:
    """Re-audit only original obs metadata; reuse already verified gene scores.

    This never rescans the multi-gigabyte original count CSR or refits any
    signatures. Receipt/version/donor/cell counts must reconcile beforehand.
    """
    scores_path = RESULTS / f"atlas_{tier}_original_donor_subtype_scores.csv"
    receipt_path = RESULTS / f"atlas_{tier}_provenance.json"
    if not scores_path.is_file() or not receipt_path.is_file():
        raise FileNotFoundError("Run the original atlas-analysis once before a diagnosis-only refresh")
    audit = json.loads(receipt_path.read_text())
    if (audit.get("input") != str(path.relative_to(ROOT)) or
            audit.get("frozen_published_version") != registry_row["dataset_version_id"] or
            audit.get("downloaded_source_sha256") != registry_row["sha256_local_original_bytes"]):
        raise ValueError("Original atlas source/path/version/sha receipt mismatch; refuse diagnosis-only refresh")
    frame = pd.read_csv(scores_path, dtype={"source_original_donor": str, "source_author_subtype": str})
    if frame.duplicated(["source_original_donor", "source_author_subtype"]).any():
        raise ValueError("Previously scored original donor/subtype identities are duplicated")
    with h5py.File(path, "r") as h5:
        obs = h5["obs"]
        donor = _read_source_obs(obs, "donor_id")
        broad = _read_source_obs(obs, "cell_type")
        micro = np.char.lower(broad.astype(str)) == "microglial cell"
        if (int(micro.sum()) != audit["n_source_microglial_cells"] or
                len(set(donor[micro])) != audit["n_source_microglial_donors"] or
                set(frame.source_original_donor) != set(donor[micro]) or
                int(frame.n_author_cells.sum()) != int(micro.sum())):
            raise ValueError("Original cell/donor records do not match the previously scored H5AD")
        diagnoses, disease_audit = audit_donor_diagnoses(obs, donor, micro)
    if not diagnoses:
        raise ValueError("Original disease/flag definitions could not be audited: " + disease_audit["explanation"])
    frame["source_disease_group"] = frame.source_original_donor.map(diagnoses).fillna("UNRESOLVED")
    strata, interaction = diagnosis_stratified_reference(frame)
    audit["source_AD_Control_diagnosis_audit"] = disease_audit
    audit["source_AD_Control_stratification_status"] = diagnosis_execution_status(strata, interaction)
    save_source_donor_analyses(path, tier, frame, audit)
    # Preserve all prior expression-score columns and external marker results.
    frame.to_csv(scores_path, index=False)
    strata.to_csv(RESULTS / f"atlas_{tier}_GPNMB_AD_Control_stratified.csv", index=False)
    interaction.to_csv(RESULTS / f"atlas_{tier}_GPNMB_AD_Control_interaction.csv", index=False)
    receipt_path.write_text(json.dumps(audit, indent=2) + "\n")
    return audit


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tier", choices=["fresh", "frozen"], default="frozen")
    p.add_argument("--subtype-column", default="", help="Verified author-defined fine subtype column")
    p.add_argument("--inspect-only", action="store_true")
    p.add_argument("--diagnosis-only", action="store_true",
                   help="Refresh original disease-stratified contrasts from verified donor scores without re-scanning UMI counts")
    args = p.parse_args()
    registry = ATLAS / "atlas_download_registry.json"
    if not registry.is_file():
        raise FileNotFoundError("Run python scripts/download_external_atlas.py --tier " + args.tier)
    records = json.loads(registry.read_text())
    row = next((r for r in records if r["label"] == args.tier), None)
    if row is None or not row.get("file_present"):
        raise FileNotFoundError("Run python scripts/download_external_atlas.py --tier " + args.tier + " --download")
    path = ROOT / row["local_relative_path"]
    if not path.is_file() or path.stat().st_size != row["expected_bytes"]:
        raise ValueError("Local atlas asset absent, truncated or wrong version")
    inspected = inspect_h5ad(path)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"atlas_{args.tier}_metadata_inspection.json").write_text(
        json.dumps(inspected, indent=2) + "\n")
    print(json.dumps(inspected, indent=2), flush=True)
    if args.inspect_only:
        return
    if args.diagnosis_only:
        audit = refresh_atlas_diagnosis(path, args.tier, row)
        print(json.dumps({"source_AD_Control_diagnosis_audit": audit["source_AD_Control_diagnosis_audit"],
                          "source_AD_Control_stratification_status": audit["source_AD_Control_stratification_status"]},
                         indent=2), flush=True)
        return
    if not args.subtype_column:
        raise ValueError("Author subtype column must be confirmed from inspection and explicitly specified; no guesses")
    original_sets = disjoint_sets(get_gene_sets()["SenMayo"], DAM_PROXY)
    all_sets = dict(original_sets)
    all_sets.update(marker_exclusion_sets(original_sets))
    frame, audit = donor_subtype_means(path, args.subtype_column, all_sets)
    # Preserve the original 4-program reference contrasts and BH family.
    original_names = ["SenMayo_full", "DAM19_full", "SenMayo_unique", "DAM19_unique"]
    original_columns = ["mean_logCP10k_" + name for name in original_names]
    reference_input = frame[["source_original_donor", "source_author_subtype",
                             "n_author_cells", *original_columns]]
    contrast = gpnmb_matched_reference(reference_input)
    marker = marker_exclusion_sensitivity(frame, audit["measured_genes_in_signatures"])
    ad_control, interaction = diagnosis_stratified_reference(frame)
    frame.to_csv(RESULTS / f"atlas_{args.tier}_original_donor_subtype_scores.csv", index=False)
    contrast.to_csv(RESULTS / f"atlas_{args.tier}_GPNMB_reference_contrast.csv", index=False)
    marker.to_csv(RESULTS / f"atlas_{args.tier}_GPNMB_marker_exclusion.csv", index=False)
    ad_control.to_csv(RESULTS / f"atlas_{args.tier}_GPNMB_AD_Control_stratified.csv", index=False)
    interaction.to_csv(RESULTS / f"atlas_{args.tier}_GPNMB_AD_Control_interaction.csv", index=False)
    audit["reference_status"] = contrast.status.iloc[0]
    audit["GPNMB_marker_exclusion_status"] = marker.status.iloc[0]
    audit["source_AD_Control_stratification_status"] = diagnosis_execution_status(ad_control, interaction)
    save_source_donor_analyses(path, args.tier, frame, audit)
    audit["frozen_published_version"] = row["dataset_version_id"]
    audit["downloaded_source_sha256"] = row["sha256_local_original_bytes"]
    audit["cross_cohort_donor_overlap"] = "CANNOT_EXCLUDE_BY_PSEUDONYM_DIFFERENCES"
    (RESULTS / f"atlas_{args.tier}_provenance.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
