"""Build side-classification features: BoW variants, Word2Vec, TF-IDF, HerBERT."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import MaxAbsScaler, StandardScaler

from data_mining_project.utils.herbert import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_MAX_LENGTH,
    DEFAULT_MODEL_NAME,
    encode_texts,
    load_herbert,
)
from data_mining_project.utils.sejm_text import SEJM_STOP_WORDS
from data_mining_project.utils.word2vec import (
    Word2VecConfig,
    embed_documents,
    fit_word2vec,
)

logger = logging.getLogger(__name__)

SPLIT_NAMES = ("train", "val", "test")
EMBEDDING_NAMES = ("binary_bow", "bow", "word2vec", "tfidf", "herbert")
SPARSE_EMBEDDINGS = ("binary_bow", "bow", "tfidf")

# Same tokenizer shape as word2vec unigrams; sklearn also adds bigrams.
TOKEN_PATTERN = r"(?u)\b[^\W\d_]{2,}\b"
MAX_FEATURES = 50_000

Vectorizer = CountVectorizer | TfidfVectorizer


@dataclass
class FeatureSet:
    """Scaled matrices plus the objects needed to featurize new speeches."""

    name: str
    matrices: dict[str, Any]
    artifact: dict[str, Any]


def prepare_features(
    name: str,
    splits: dict[str, pd.DataFrame],
    *,
    cache_dir: Path,
    herbert_cache_dir: Path,
    word2vec_config: Word2VecConfig | None = None,
    herbert_model_name: str = DEFAULT_MODEL_NAME,
    herbert_max_length: int = DEFAULT_MAX_LENGTH,
    herbert_batch_size: int = DEFAULT_BATCH_SIZE,
    recompute: bool = False,
) -> FeatureSet:
    if name not in EMBEDDING_NAMES:
        raise SystemExit(f"Unknown embedding {name!r}. Choose from {EMBEDDING_NAMES}.")
    _require_columns(splits)
    if name in SPARSE_EMBEDDINGS:
        return _prepare_sparse(name, splits, cache_dir=cache_dir, recompute=recompute)
    if name == "word2vec":
        return _prepare_word2vec(
            splits,
            cache_dir=cache_dir,
            config=word2vec_config or Word2VecConfig(),
            recompute=recompute,
        )
    return _prepare_herbert(
        splits,
        cache_dir=herbert_cache_dir,
        model_name=herbert_model_name,
        max_length=herbert_max_length,
        batch_size=herbert_batch_size,
        recompute=recompute,
    )


def _prepare_sparse(
    name: str,
    splits: dict[str, pd.DataFrame],
    *,
    cache_dir: Path,
    recompute: bool,
) -> FeatureSet:
    target = cache_dir / name
    meta = {
        "kind": name,
        "max_features": MAX_FEATURES,
        "ngram_range": [1, 2],
        "min_df": 3,
        "max_df": 0.9,
        "token_pattern": TOKEN_PATTERN,
        "splits": _fingerprints(splits),
    }
    if not recompute and _meta_matches(target / "meta.json", meta):
        logger.info("Loading cached %s features from %s", name, target)
        matrices = {split: sparse.load_npz(target / f"{split}.npz") for split in SPLIT_NAMES}
        artifact = joblib.load(target / "artifact.joblib")
        return FeatureSet(name=name, matrices=matrices, artifact=artifact)

    logger.info("Fitting %s vectorizer on %s speeches", name, f"{len(splits['train']):,}")
    vectorizer = _make_vectorizer(name)
    texts = {split: _texts(splits[split]) for split in SPLIT_NAMES}
    train = vectorizer.fit_transform(texts["train"])
    matrices_raw = {
        "train": train,
        "val": vectorizer.transform(texts["val"]),
        "test": vectorizer.transform(texts["test"]),
    }
    matrices, scaler = _scale(matrices_raw, sparse_input=True)
    artifact = {"kind": name, "vectorizer": vectorizer, "scaler": scaler}
    _save_sparse(target, meta, matrices, artifact)
    logger.info("%s vocab=%s", name, f"{len(vectorizer.vocabulary_):,}")
    return FeatureSet(name=name, matrices=matrices, artifact=artifact)


def _prepare_word2vec(
    splits: dict[str, pd.DataFrame],
    *,
    cache_dir: Path,
    config: Word2VecConfig,
    recompute: bool,
) -> FeatureSet:
    target = cache_dir / "word2vec"
    meta = {
        "kind": "word2vec",
        "config": asdict(config),
        "splits": _fingerprints(splits),
    }
    if not recompute and _meta_matches(target / "meta.json", meta):
        logger.info("Loading cached word2vec features from %s", target)
        vectors = np.load(target / "vectors.npy")
        word_to_index = json.loads((target / "vocab.json").read_text(encoding="utf-8"))
        raw = {split: np.load(target / f"{split}.npy") for split in SPLIT_NAMES}
    else:
        logger.info("Training word2vec on %s speeches", f"{len(splits['train']):,}")
        vectors, word_to_index = fit_word2vec(_texts(splits["train"]), config)
        raw = {
            split: embed_documents(_texts(splits[split]), vectors, word_to_index)
            for split in SPLIT_NAMES
        }
        target.mkdir(parents=True, exist_ok=True)
        np.save(target / "vectors.npy", vectors)
        (target / "vocab.json").write_text(
            json.dumps(word_to_index, ensure_ascii=False),
            encoding="utf-8",
        )
        for split, matrix in raw.items():
            np.save(target / f"{split}.npy", matrix)
        (target / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    matrices, scaler = _scale(raw, sparse_input=False)
    artifact = {
        "kind": "word2vec",
        "scaler": scaler,
        "word2vec": {"vectors": vectors, "word_to_index": word_to_index},
    }
    logger.info("word2vec dim=%s", matrices["train"].shape[1])
    return FeatureSet(name="word2vec", matrices=matrices, artifact=artifact)


def _prepare_herbert(
    splits: dict[str, pd.DataFrame],
    *,
    cache_dir: Path,
    model_name: str,
    max_length: int,
    batch_size: int,
    recompute: bool,
) -> FeatureSet:
    raw = _load_or_encode_herbert(
        splits,
        cache_dir=cache_dir,
        model_name=model_name,
        max_length=max_length,
        batch_size=batch_size,
        recompute=recompute,
    )
    matrices, scaler = _scale(raw, sparse_input=False)
    artifact = {
        "kind": "herbert",
        "scaler": scaler,
        "herbert": {
            "model_name": model_name,
            "max_length": max_length,
            "pooling": "mean",
            "frozen": True,
        },
    }
    logger.info("herbert dim=%s", matrices["train"].shape[1])
    return FeatureSet(name="herbert", matrices=matrices, artifact=artifact)


def _load_or_encode_herbert(
    splits: dict[str, pd.DataFrame],
    *,
    cache_dir: Path,
    model_name: str,
    max_length: int,
    batch_size: int,
    recompute: bool,
) -> dict[str, np.ndarray]:
    """Reuse the notebook cache when model, length, pooling, and row counts match."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "meta.json"
    expected_rows = {split: int(len(splits[split])) for split in SPLIT_NAMES}
    if not recompute and meta_path.exists() and all((cache_dir / f"{split}.npy").exists() for split in SPLIT_NAMES):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("model_name") == model_name
            and meta.get("max_length") == max_length
            and meta.get("pooling") == "mean"
            and meta.get("n_rows") == expected_rows
        ):
            logger.info("Loading cached HerBERT embeddings from %s", cache_dir)
            return {split: np.load(cache_dir / f"{split}.npy") for split in SPLIT_NAMES}

    logger.info("Encoding speeches with frozen %s", model_name)
    tokenizer, model, device = load_herbert(model_name)
    matrices: dict[str, np.ndarray] = {}
    for split in SPLIT_NAMES:
        texts = _texts(splits[split])
        logger.info("Encoding %s (%s texts) on %s", split, f"{len(texts):,}", device)
        matrices[split] = encode_texts(
            texts,
            tokenizer,
            model,
            device,
            batch_size=batch_size,
            max_length=max_length,
        )
        np.save(cache_dir / f"{split}.npy", matrices[split])
    meta = {
        "model_name": model_name,
        "max_length": max_length,
        "pooling": "mean",
        "n_rows": expected_rows,
        "embedding_dim": int(matrices["train"].shape[1]),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return matrices


def _make_vectorizer(name: str) -> Vectorizer:
    shared: dict[str, Any] = {
        "lowercase": True,
        "token_pattern": TOKEN_PATTERN,
        "ngram_range": (1, 2),
        "min_df": 3,
        "max_df": 0.9,
        "max_features": MAX_FEATURES,
        "stop_words": sorted(SEJM_STOP_WORDS),
        "dtype": np.float32,
    }
    if name == "binary_bow":
        return CountVectorizer(binary=True, **shared)
    if name == "bow":
        return CountVectorizer(**shared)
    if name == "tfidf":
        return TfidfVectorizer(sublinear_tf=True, **shared)
    raise SystemExit(f"Not a sparse embedding: {name}")


def _scale(
    matrices: dict[str, Any],
    *,
    sparse_input: bool,
) -> tuple[dict[str, Any], Any]:
    scaler: MaxAbsScaler | StandardScaler
    scaler = MaxAbsScaler() if sparse_input else StandardScaler()
    scaled = {"train": _cast(scaler.fit_transform(matrices["train"]))}
    for split in ("val", "test"):
        scaled[split] = _cast(scaler.transform(matrices[split]))
    return scaled, scaler


def _cast(matrix: Any) -> Any:
    if sparse.issparse(matrix):
        return matrix.tocsr().astype(np.float32)
    return np.asarray(matrix, dtype=np.float32)


def _save_sparse(
    target: Path,
    meta: dict[str, Any],
    matrices: dict[str, Any],
    artifact: dict[str, Any],
) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for split, matrix in matrices.items():
        sparse.save_npz(target / f"{split}.npz", matrix)
    joblib.dump(artifact, target / "artifact.joblib")
    (target / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _meta_matches(path: Path, expected: dict[str, Any]) -> bool:
    if not path.exists():
        return False
    stored = json.loads(path.read_text(encoding="utf-8"))
    return stored == expected


def _texts(frame: pd.DataFrame) -> list[str]:
    return frame["text"].fillna("").astype(str).tolist()


def _fingerprints(splits: dict[str, pd.DataFrame]) -> dict[str, dict[str, object]]:
    return {split: _fingerprint(splits[split]["text"]) for split in SPLIT_NAMES}


def _fingerprint(texts: pd.Series) -> dict[str, object]:
    values = texts.fillna("").astype(str)
    digest = hashlib.sha256()
    digest.update(str(len(values)).encode())
    digest.update(str(int(values.str.len().sum())).encode())
    digest.update(values.iloc[0][:128].encode())
    digest.update(values.iloc[-1][:128].encode())
    return {"n_rows": int(len(values)), "sha256": digest.hexdigest()[:16]}


def _require_columns(splits: dict[str, pd.DataFrame]) -> None:
    for split in SPLIT_NAMES:
        if split not in splits:
            raise SystemExit(f"Missing split: {split}")
        missing = {"text", "side"} - set(splits[split].columns)
        if missing:
            raise SystemExit(f"{split} is missing columns: {sorted(missing)}")
