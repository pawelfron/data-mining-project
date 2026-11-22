"""Project a fitted embedding with PCA before the classifier heads.

Sparse matrices are fit with IncrementalPCA in dense batches so the original
feature cache is only read. Projected matrices are written under a separate
cache directory.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy import sparse
from sklearn.decomposition import IncrementalPCA, PCA

from data_mining_project.utils.side_features import SPLIT_NAMES, FeatureSet

logger = logging.getLogger(__name__)

_BATCH_SIZE = 2048


def project_features(
    features: FeatureSet,
    *,
    n_components: int,
    cache_dir: Path,
    seed: int = 42,
) -> FeatureSet:
    """Fit PCA on the train split and replace every split with the projection."""
    if n_components < 1:
        raise SystemExit("n_components must be at least 1.")
    target = cache_dir / features.name
    fingerprint = {split: _fingerprint(features.matrices[split]) for split in SPLIT_NAMES}
    n_features = int(features.matrices["train"].shape[1])
    n_rows = int(features.matrices["train"].shape[0])
    n_comp = min(n_components, n_rows, n_features)
    meta = {
        "kind": features.name,
        "n_components": n_comp,
        "requested_components": n_components,
        "seed": seed,
        "splits": fingerprint,
    }
    if _meta_matches(target / "meta.json", meta):
        logger.info("Loading cached PCA features for %s from %s", features.name, target)
        matrices = {split: np.load(target / f"{split}.npy") for split in SPLIT_NAMES}
        artifact = joblib.load(target / "artifact.joblib")
        return FeatureSet(name=features.name, matrices=matrices, artifact=artifact)

    logger.info(
        "Fitting PCA for %s: %s -> %s components",
        features.name,
        f"{n_features:,}",
        n_comp,
    )
    pca = _fit_pca(features.matrices["train"], n_comp, seed)
    matrices = {split: _transform(pca, features.matrices[split]) for split in SPLIT_NAMES}
    ratios = [float(value) for value in pca.explained_variance_ratio_]
    artifact = {
        **features.artifact,
        "pca": pca,
        "pca_n_components": n_comp,
        "pca_explained_variance_ratio": ratios,
    }
    _save(target, meta, matrices, artifact, ratios)
    logger.info(
        "PCA %s keeps %.1f%% of train variance in %s components",
        features.name,
        100.0 * sum(ratios),
        n_comp,
    )
    return FeatureSet(name=features.name, matrices=matrices, artifact=artifact)


def _fit_pca(matrix: Any, n_components: int, seed: int) -> PCA | IncrementalPCA:
    if sparse.issparse(matrix):
        return _fit_incremental(matrix, n_components, seed)
    pca = PCA(n_components=n_components, random_state=seed)
    pca.fit(np.asarray(matrix, dtype=np.float64))
    return pca


def _fit_incremental(matrix: Any, n_components: int, seed: int) -> IncrementalPCA:
    batch_size = max(_BATCH_SIZE, n_components)
    pca = IncrementalPCA(n_components=n_components, batch_size=batch_size)
    n_rows = int(matrix.shape[0])
    start = 0
    while start < n_rows:
        end = min(start + batch_size, n_rows)
        # The final partial_fit needs at least n_components rows.
        if end < n_rows and n_rows - end < n_components:
            end = n_rows
        pca.partial_fit(_dense_batch(matrix, start, end))
        logger.info("PCA partial_fit %s / %s rows", f"{end:,}", f"{n_rows:,}")
        if end == n_rows:
            break
        start = end
    return pca


def _transform(pca: PCA | IncrementalPCA, matrix: Any) -> np.ndarray:
    if not sparse.issparse(matrix):
        return np.asarray(pca.transform(np.asarray(matrix, dtype=np.float64)), dtype=np.float32)
    chunks: list[np.ndarray] = []
    n_rows = int(matrix.shape[0])
    for start in range(0, n_rows, _BATCH_SIZE):
        end = min(start + _BATCH_SIZE, n_rows)
        chunks.append(pca.transform(_dense_batch(matrix, start, end)).astype(np.float32, copy=False))
    return np.vstack(chunks)


def _dense_batch(matrix: Any, start: int, end: int) -> np.ndarray:
    rows = matrix[start:end]
    if sparse.issparse(rows):
        rows = rows.toarray()
    return np.asarray(rows, dtype=np.float64)


def _save(
    target: Path,
    meta: dict[str, Any],
    matrices: dict[str, np.ndarray],
    artifact: dict[str, Any],
    ratios: list[float],
) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for split, matrix in matrices.items():
        np.save(target / f"{split}.npy", matrix)
    joblib.dump(artifact, target / "artifact.joblib")
    (target / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (target / "variance.json").write_text(
        json.dumps(
            {
                "n_components": meta["n_components"],
                "explained_variance_ratio_sum": sum(ratios),
                "explained_variance_ratio": ratios,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _meta_matches(path: Path, expected: dict[str, Any]) -> bool:
    if not path.exists():
        return False
    sibling_ok = all((path.parent / f"{split}.npy").exists() for split in SPLIT_NAMES)
    if not sibling_ok or not (path.parent / "artifact.joblib").exists():
        return False
    return json.loads(path.read_text(encoding="utf-8")) == expected


def _fingerprint(matrix: Any) -> dict[str, object]:
    if sparse.issparse(matrix):
        data = np.asarray(matrix.data[:8], dtype=np.float32) if matrix.nnz else np.empty(0, dtype=np.float32)
        nnz = int(matrix.nnz)
    else:
        flat = np.asarray(matrix, dtype=np.float32).ravel()
        data = flat[:8]
        nnz = int(flat.size)
    return {
        "n_rows": int(matrix.shape[0]),
        "n_cols": int(matrix.shape[1]),
        "nnz": nnz,
        "sample": data.tobytes().hex(),
    }
