"""Donor-held-out source-supervised M3-state remapping into external brain.

No external author-supplied M3 labels exist in GSE254205. Predictions are
therefore explicitly *putative* and can abstain on failed source validation.
No sample/nucleus is ever treated as an independent human donor.
"""
from __future__ import annotations

import json
import argparse
from pathlib import Path
from geroscience.frozen_transfer import save_model, load_model
from collections import Counter

import h5py
import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from geroscience.analysis import ROOT
from geroscience.seaad_multiregion import FILE, source_obs
from geroscience.sparse_h5ad import decode_h5ad_field
from geroscience.state_crossfit import COUNTS, DESIGN, donor_pair_indices, fold_markers
from geroscience.gse254205_brain import EXTRACTED, ensure_uncompressed, decode
from geroscience.geo39_validation import gate_cells

RES = ROOT / "results"


def normalized_features(matrix: sparse.csr_matrix, features: np.ndarray) -> np.ndarray:
    depth = np.asarray(matrix.sum(axis=1)).ravel()
    return np.log1p(matrix[:, features].toarray() / np.maximum(depth[:, None], 1) * 1e4)


def csr_blocks(group, chunk: int = 768):
    if group.attrs.get("encoding-type") != "csr_matrix":
        raise ValueError("Original sparse source must be CSR encoded")
    n, genes = map(int, group.attrs["shape"])
    ptr = group["indptr"][:]
    if len(ptr) != n + 1 or ptr[0] != 0 or ptr[-1] != len(group["data"]):
        raise ValueError("Original source sparse pointers corrupted")
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        left, right = int(ptr[start]), int(ptr[end])
        raw = group["data"][left:right]
        if (raw < 0).any() or not np.allclose(raw, np.rint(raw)):
            raise ValueError("Source original nucleus counts not integer UMIs")
        block = sparse.csr_matrix((raw, group["indices"][left:right],
                                   ptr[start:end+1]-left), shape=(end-start, genes))
        yield start, end, block


def common_gene_mask(source_symbols: pd.Index, external_symbols: set[str],
                     min_shared_fraction: float = .65) -> np.ndarray:
    """Define the cross-platform *measurable* gene universe without labels.

    Source marker discovery must be performed inside this universe, rather
    than selecting genes first and silently deleting missing model columns.
    Only public assay feature names are used; no external disease labels or
    expression values influence discovery or source held-out evaluation.
    """
    if source_symbols.has_duplicates:
        raise ValueError("Duplicated source feature symbols require explicit resolution")
    if len(external_symbols) < 15000:
        raise ValueError("Insufficient actual original external feature annotations")
    chosen = source_symbols.isin(external_symbols)
    if chosen.mean() < min_shared_fraction or chosen.sum() < 15000:
        raise ValueError("Original source/external gene universes incompatible; refuse cross-platform model")
    return np.asarray(chosen, dtype=bool)


def external_original_gene_symbols() -> set[str]:
    ensure_uncompressed()
    with h5py.File(EXTRACTED, "r") as f:
        names = [x.decode() if isinstance(x, bytes) else str(x) for x in f["var/_index"][:]]
        if len(names) != 33538 or len(names) != len(set(names)):
            raise ValueError("Authentic GSE254205 external gene identities changed or duplicated")
    return set(names)


def source_training_features(external_genes: set[str]) -> tuple[list[str], set[str], set[str], dict]:
    counts = pd.read_csv(COUNTS, sep="\t", index_col=0)
    meta = pd.read_csv(DESIGN)
    donors, mi, oi = donor_pair_indices(meta, counts.columns)
    grp = GroupShuffleSplit(n_splits=1, test_size=.23, random_state=20261029)
    tr, ho = next(grp.split(donors, groups=donors))
    original_symbols = pd.Index(counts.index.astype(str))
    shared = common_gene_mask(original_symbols, external_genes)
    values = counts.to_numpy(dtype=float)
    depth = values.sum(axis=0)
    logcpm = np.log2(values / depth[None, :] * 1e6 + .5)
    differences = (logcpm[:, mi] - logcpm[:, oi]).T
    # Eligibility is fixed using public source/external *feature names* before
    # training-donor DE selection. Donors remain strictly split for markers.
    candidate = original_symbols.to_numpy()[shared]
    up, down = fold_markers(differences[tr][:, shared], candidate)
    genes = list(dict.fromkeys(candidate[np.r_[up, down]].astype(str)))
    return genes, set(np.asarray(donors)[tr]), set(np.asarray(donors)[ho]), {
        "gene_selection": "Original SEA-AD MTG donor-paired expression; training donors ONLY, within prior source/external measured gene-name intersection",
        "external_feature_universe_determined_without_outcome_labels": True,
        "n_original_source_expression_features": len(original_symbols),
        "n_shared_source_external_features": int(shared.sum()),
        "fraction_original_source_features_shared": float(shared.mean()),
        "n_original_train_donors": len(tr), "n_original_heldout_donors": len(ho),
        "n_training_selected_up": len(up), "n_training_selected_down": len(down),
        "source_random_seed": 20261029,
        "training_donor_ids": sorted(map(str, np.asarray(donors)[tr])),
        "heldout_donor_ids": sorted(map(str, np.asarray(donors)[ho])),
    }


def train_source_model() -> tuple[StandardScaler, LogisticRegression, float, list[str], dict]:
    if not FILE.exists():
        raise FileNotFoundError("Original SEA-AD h5ad absent: make download-multiregion; make state")
    # The original external *gene index* is an assay-availability constraint,
    # not an external patient label or signal-driven feature-selection step.
    external_genes = external_original_gene_symbols()
    genes, train_donors, heldout_donors, audit = source_training_features(external_genes)
    with h5py.File(FILE, "r") as f:
        obs = source_obs(f["obs"])
        original_genes = decode_h5ad_field(f["var"], "index").astype(str)
        mapping = {g: i for i, g in enumerate(original_genes)}
        missing = set(genes) - set(mapping)
        if missing:
            raise ValueError(f"Source gene identities unexpectedly absent: {sorted(missing)[:5]}")
        choose = np.asarray([mapping[g] for g in genes], dtype=int)
        cell_ids = obs.region.eq("MTG") & obs.supertype.str.startswith("Micro-PVM") & (
            obs.donor.isin(train_donors | heldout_donors))
        is_m3 = obs.supertype.eq("Micro-PVM_3-SEAAD").to_numpy()
        source_donor = obs.donor.astype(str).to_numpy()
        training_data, labels, group_names, holdout_data, holdout_labels = [], [], [], [], []
        for left, right, block in csr_blocks(f["layers/UMIs"]):
            keep = cell_ids.iloc[left:right].to_numpy()
            if not keep.any():
                continue
            sub = normalized_features(block[keep], choose)
            names = source_donor[left:right][keep]
            target = is_m3[left:right][keep].astype(int)
            istrain = np.isin(names, list(train_donors))
            if istrain.any():
                training_data.append(sub[istrain])
                labels.append(target[istrain])
                group_names.extend(names[istrain])
            if (~istrain).any():
                holdout_data.append(sub[~istrain])
                holdout_labels.append(target[~istrain])
    xtrain = np.vstack(training_data)
    ytrain = np.concatenate(labels)
    xhold = np.vstack(holdout_data)
    yhold = np.concatenate(holdout_labels)
    if set(np.unique(ytrain)) != {0, 1} or set(np.unique(yhold)) != {0, 1}:
        raise ValueError("Original donor-held-out source labels lack both cell states")
    # Each (donor, class) gets identical total weight irrespective of nuclei n.
    group_names = np.asarray(group_names)
    counts = Counter(zip(group_names, ytrain))
    weights = np.asarray([1 / counts[(name, int(target))] for name, target in
                          zip(group_names, ytrain)])
    weights *= len(weights) / weights.sum()
    scaler = StandardScaler().fit(xtrain)
    classifier = LogisticRegression(C=0.2, max_iter=1200, random_state=20261029)
    classifier.fit(scaler.transform(xtrain), ytrain, sample_weight=weights)
    # IMPORTANT: threshold selection must NOT touch held-out donors, otherwise
    # the apparent FPR/accuracy below would be optimistic data leakage.
    train_posterior = classifier.predict_proba(scaler.transform(xtrain))[:, 1]
    threshold = float(max(.5, np.quantile(train_posterior[ytrain == 0], .95)))
    posterior = classifier.predict_proba(scaler.transform(xhold))[:, 1]
    sensitivity = float(np.mean(posterior[yhold == 1] >= threshold))
    fpr = float(np.mean(posterior[yhold == 0] >= threshold))
    auc = float(roc_auc_score(yhold, posterior))
    bacc = float(balanced_accuracy_score(yhold, posterior >= threshold))
    passed = auc >= .7 and bacc >= .60 and sensitivity >= .2 and fpr <= .1
    audit.update({"n_original_train_nuclei": len(xtrain),
                  "n_original_heldout_nuclei": len(xhold),
                  "heldout_auc": auc, "heldout_balanced_accuracy": bacc,
                  "heldout_sensitivity_at_training_FPR5pct_calibration": sensitivity,
                  "heldout_false_positive_fraction": fpr,
                  "heldout_specificity": 1.0 - fpr,
                  "performance_unit": "nuclei from held-out donors",
                  "source_training_calibrated_probability_threshold": threshold,
                  "source_state_gate_passed": bool(passed),
                  "leakage_guard": "Gene discovery, fitting and threshold calibration all exclude original held-out donors; held-out donors share no IDs with training"})
    return scaler, classifier, threshold, genes, audit


def transfer_external(model: StandardScaler, clf: LogisticRegression,
                      threshold: float, features: list[str], audit: dict) -> pd.DataFrame:
    ensure_uncompressed()
    with h5py.File(EXTRACTED, "r") as f:
        genes = [x.decode() if isinstance(x, bytes) else str(x) for x in f["var/_index"][:]]
        present = {name: j for j, name in enumerate(genes)}
        missing = set(features) - set(present)
        overlap = 1 - len(missing) / len(features)
        audit["external_feature_overlap_fraction"] = overlap
        audit["external_missing_original_source_markers"] = sorted(missing)
        # All features used during source held-out validation are now drawn
        # from the genuinely shared assay universe BEFORE selecting markers.
        # Any subsequent source/external difference is an identity violation.
        if missing:
            raise ValueError("Some original source training features are absent; model requires fixed feature set")
        columns = np.asarray([present[gene] for gene in features])
        original_samples, codes = decode(f["obs/sample"])
        strata, conditions = decode(f["obs/type"])
        counts = Counter()
        positives = Counter()
        detected_per_marker = np.zeros(len(features), dtype=np.int64)
        total_gated_microglia = 0
        distributions = {str(s): set() for s in original_samples}
        for left, right, block in csr_blocks(f["X"], chunk=512):
            candidate = gate_cells(block.T.tocsc(), genes, margin=0.0)
            if not candidate.any():
                continue
            measurable = block[candidate][:, columns]
            detected_per_marker += np.asarray(measurable.getnnz(axis=0)).ravel()
            total_gated_microglia += int(candidate.sum())
            x = normalized_features(block[candidate], columns)
            posterior = clf.predict_proba(model.transform(x))[:, 1]
            group = codes[left:right][candidate]
            source_group = conditions[left:right][candidate]
            for patient in np.unique(group):
                take = group == patient
                name = str(original_samples[patient])
                counts[name] += int(take.sum())
                positives[name] += int((posterior[take] >= threshold).sum())
                distributions[name].update(str(strata[s]) for s in np.unique(source_group[take]))
        if total_gated_microglia < 200:
            raise ValueError("Original external microglia gate captured too few nuclei for transfer")
        fraction_detected = detected_per_marker / total_gated_microglia
        detectable = float((fraction_detected >= .01).mean())
        audit["external_gated_microglia_nuclei"] = total_gated_microglia
        audit["external_fraction_model_features_detected_in_at_least_1pct_nuclei"] = detectable
        audit["external_1pct_detection_gate"] = "PASS" if detectable >= .60 else "ABSTAIN"
        if detectable < .60:
            raise ValueError("Externally aligned M3 markers insufficiently detected (less than 60% measurable at >=1% frequency); refuse unsupported subtype claims")
        rows = []
        for donor in map(str, original_samples):
            if len(distributions[donor]) != 1:
                raise ValueError("Original patient diagnosis/APOE inconsistent")
            n = counts[donor]
            rows.append({"donor": donor, "original_diagnosis_apoe": next(iter(distributions[donor])),
                         "n_original_gated_microglial_nuclei": n,
                         "n_model_predicted_putative_M3": positives[donor],
                         "fraction_putative_M3": positives[donor] / n if n >= 20 else np.nan,
                         "eligibility": "assessed" if n >= 20 else "insufficient_gated_nuclei"})
        return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, help="Apply an existing frozen JSON model without refitting")
    args = parser.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    audit_file = RES / "GSE254205_external_M3_transfer_audit.json"
    audit: dict = {}
    prediction_file = RES / "GSE254205_external_putative_M3_by_donor.csv"
    prediction_file.unlink(missing_ok=True)
    failed = False
    try:
        if args.model:
            scaler, classifier, threshold, features, audit = load_model(args.model)
        else:
            scaler, classifier, threshold, features, audit = train_source_model()
            model_path = ROOT / "models/M3_transfer_frozen.json"
            save_model(model_path, scaler, classifier, threshold, features, audit)
            scaler, classifier, threshold, features, audit = load_model(model_path)
        if not audit["source_state_gate_passed"]:
            audit["external_transfer_status"] = "ABSTAIN: source-held-out performance below frozen quality thresholds"
        else:
            external = transfer_external(scaler, classifier, threshold, features, audit)
            external.to_csv(RES / "GSE254205_external_putative_M3_by_donor.csv", index=False)
            audit["external_transfer_status"] = "EXPLORATORY_PUTATIVE_SUBTYPE: source-held-out gate passed, external labels unavailable"
            audit["n_external_donors"] = int(external.donor.nunique())
            audit["n_external_evaluable_donors"] = int(external.fraction_putative_M3.notna().sum())
            ad = external.loc[external.original_diagnosis_apoe.eq("ad apoe 33"), "fraction_putative_M3"].dropna()
            ct = external.loc[external.original_diagnosis_apoe.eq("nd apoe 33"), "fraction_putative_M3"].dropna()
            audit["independent_APOE3_AD_vs_control_n_AD"] = len(ad)
            audit["independent_APOE3_AD_vs_control_n_control"] = len(ct)
            audit["independent_APOE3_AD_vs_control_p_exploratory"] = (float(stats.mannwhitneyu(ad, ct).pvalue)
                                                                      if min(len(ad), len(ct)) >= 3 else None)
        audit["external_independent_from_SEAAD"] = True
        audit["limitation"] = "No source-author human M3 cell labels in GSE254205; lineage inferred by expression gates; no cross-platform supervised ground-truth subtype validation"
    except (FileNotFoundError, ValueError) as exc:
        failed = True
        audit.update({"external_transfer_status": "BLOCKED: authentic source unavailable or invariant violated",
                      "error": str(exc), "no_fabricated_external_M3_predictions": True,
                      "external_prediction_table_valid_for_current_run": False})
    audit_file.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
