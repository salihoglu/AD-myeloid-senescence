"""Memory-bounded, barcode-verified HDF5 count aggregation.

GSE214979 feature matrices are CSC (features × nuclei).
SEA-AD raw UMIs are CSR (nuclei × features). Both streams are read in
fixed-size chunks, never using a cell as an independent biological replicate.
"""
from __future__ import annotations

import h5py
import numpy as np
from scipy import sparse


def decode_h5ad_field(group: h5py.Group, name: str) -> np.ndarray:
    item = group[name]
    if isinstance(item, h5py.Dataset):
        raw = item[:]
        if raw.dtype.kind in {"S", "O"}:
            return np.asarray([v.decode("utf-8") if isinstance(v, bytes) else str(v)
                               for v in raw], dtype=str)
        return raw
    if item.attrs.get("encoding-type") != "categorical":
        raise ValueError(f"Unsupported or untrusted H5AD field layout: {name}")
    categories = item["categories"][:]
    if categories.dtype.kind in {"S", "O"}:
        categories = np.asarray([v.decode("utf-8") if isinstance(v, bytes) else str(v)
                                 for v in categories], dtype=str)
    codes = item["codes"][:]
    if (codes < 0).any():
        raise ValueError(f"Missing values in required original metadata: {name}")
    return categories[codes]


def pseudobulk_csr(group: h5py.Group, group_codes: np.ndarray,
                   n_groups: int, chunk: int = 1024) -> np.ndarray:
    """Sum authentic CSR rows by clinical biological group; -1 omits a nucleus."""
    if group.attrs.get("encoding-type") != "csr_matrix":
        raise ValueError("Expected original sparse CSR count encoding")
    n_rows, n_features = map(int, group.attrs["shape"])
    if len(group_codes) != n_rows or n_groups <= 0:
        raise ValueError("Group labels do not match original cell ordering")
    if group_codes.min() < -1 or group_codes.max() >= n_groups:
        raise ValueError("Invalid biological-unit group code")
    output = np.zeros((n_groups, n_features), dtype=np.float64)
    pointer = group["indptr"][:]
    if pointer[0] != 0 or pointer[-1] != len(group["data"]):
        raise ValueError("Original sparse pointers are inconsistent")
    for left in range(0, n_rows, chunk):
        right = min(left + chunk, n_rows)
        selection = group_codes[left:right]
        if np.all(selection == -1):
            continue
        p0, p1 = int(pointer[left]), int(pointer[right])
        block = sparse.csr_matrix((group["data"][p0:p1], group["indices"][p0:p1],
                                   pointer[left:right + 1] - p0), shape=(right-left, n_features))
        use = selection >= 0
        unique, back = np.unique(selection[use], return_inverse=True)
        aggregator = sparse.csr_matrix((np.ones(use.sum(), dtype=np.float64),
                                        (back, np.arange(use.sum()))),
                                       shape=(len(unique), int(use.sum())))
        output[unique] += (aggregator @ block[use]).toarray()
    return output


def pseudobulk_csc(group: h5py.Group, group_codes: np.ndarray,
                   n_groups: int, chunk: int = 512) -> np.ndarray:
    """Sum genuine CSC feature×nucleus matrices, retaining assay-specific rows."""
    n_features, n_cells = map(int, group["shape"][:])
    if len(group_codes) != n_cells:
        raise ValueError("Source nucleus barcode order differs from source metadata")
    if np.min(group_codes) < 0 or np.max(group_codes) >= n_groups:
        raise ValueError("Invalid clinical group code")
    output = np.zeros((n_features, n_groups), dtype=np.float64)
    pointer = group["indptr"][:]
    if pointer[0] != 0 or pointer[-1] != len(group["data"]):
        raise ValueError("Original CSC pointers inconsistent")
    for left in range(0, n_cells, chunk):
        right = min(left + chunk, n_cells)
        p0, p1 = int(pointer[left]), int(pointer[right])
        block = sparse.csc_matrix((group["data"][p0:p1], group["indices"][p0:p1],
                                   pointer[left:right + 1] - p0), shape=(n_features, right-left))
        unique, back = np.unique(group_codes[left:right], return_inverse=True)
        selector = sparse.csr_matrix((np.ones(right-left, dtype=np.float64),
                                      (np.arange(right-left), back)),
                                     shape=(right-left, len(unique)))
        output[:, unique] += (block @ selector).toarray()
    return output


def log_cpm(counts: np.ndarray) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.float64)
    if not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("Source count matrix is not nonnegative and finite")
    total = counts.sum(axis=1, keepdims=True)
    if np.any(total <= 0):
        raise ValueError("Zero-depth donor aggregate")
    return np.log2(1 + counts * (1e6 / total))
