"""Train classifiers for each embedding and head.

Embeddings:
  binary_bow  word/bigram presence
  bow         word/bigram counts
  word2vec    mean of skip-gram vectors trained on the train split
  tfidf       word/bigram TF-IDF
  herbert     frozen allegro/herbert-base-cased, mean-pooled

Heads:
  logreg      balanced one-vs-rest logistic regression
  mlp         3-layer MLP (Linear → ReLU → Linear → ReLU → Linear)
  svm         balanced linear SVM (LinearSVC, one-vs-rest)
  rf          balanced random forest

The same twenty embedding/head pairs train left/center/right (``target="side"``)
or parliamentary club (``target="club"``).

Examples:
  uv run train-side
  uv run train-side --embedding tfidf --head svm
  uv run train-club --embedding herbert word2vec --head rf
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC

from data_mining_project.scripts.labels import SIDE_LABELS, TERM9_CLUBS
from data_mining_project.utils.client import configure_logging
from data_mining_project.utils.herbert import DEFAULT_BATCH_SIZE, DEFAULT_MAX_LENGTH, DEFAULT_MODEL_NAME
from data_mining_project.utils.mlp_head import (
    ThreeLayerMLP,
    fit_mlp,
    load_state_dict_numpy,
    predict_mlp,
    state_dict_numpy,
)
from data_mining_project.utils.side_features import EMBEDDING_NAMES, FeatureSet, prepare_features
from data_mining_project.utils.word2vec import Word2VecConfig

logger = logging.getLogger(__name__)

HEAD_NAMES = ("logreg", "mlp", "svm", "rf")
TARGET_NAMES = ("side", "club")
SPLIT_NAMES = ("train", "val", "test")


def main(argv: list[str] | None = None, *, target: str = "side") -> None:
    configure_logging()
    args = _parser(target).parse_args(argv)
    splits = _load_splits(args.splits_dir)
    embeddings = _selected(args.embedding, EMBEDDING_NAMES)
    heads = _selected(args.head, HEAD_NAMES)
    run_training(
        splits,
        embeddings=embeddings,
        heads=heads,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        herbert_cache_dir=args.herbert_cache_dir,
        epochs=args.epochs,
        patience=args.patience,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        batch_size=args.batch_size,
        seed=args.seed,
        recompute_features=args.recompute_features,
        word2vec_config=Word2VecConfig(
            vector_size=args.w2v_dim,
            window=args.w2v_window,
            min_count=args.w2v_min_count,
            epochs=args.w2v_epochs,
            seed=args.seed,
        ),
        herbert_model_name=args.herbert_model,
        herbert_max_length=args.herbert_max_length,
        herbert_batch_size=args.herbert_batch_size,
        target=target,
    )


def run_training(
    splits: dict[str, pd.DataFrame],
    *,
    embeddings: tuple[str, ...] | list[str] = EMBEDDING_NAMES,
    heads: tuple[str, ...] | list[str] = HEAD_NAMES,
    output_dir: Path = Path("models/side"),
    cache_dir: Path | None = None,
    herbert_cache_dir: Path | None = None,
    epochs: int = 25,
    patience: int = 4,
    hidden_dim: int = 256,
    dropout: float = 0.2,
    batch_size: int | None = None,
    seed: int = 42,
    recompute_features: bool = False,
    word2vec_config: Word2VecConfig | None = None,
    herbert_model_name: str = DEFAULT_MODEL_NAME,
    herbert_max_length: int = DEFAULT_MAX_LENGTH,
    herbert_batch_size: int = DEFAULT_BATCH_SIZE,
    transform: Callable[[FeatureSet], FeatureSet] | None = None,
    target: str = "side",
    classes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Fit the requested embedding/head pairs and merge scores into metrics.json.

    ``target`` is ``side`` (left/center/right) or ``club``. ``transform`` runs
    after the embedding is loaded and before any head is fit. It must return a
    new feature set; the source cache is left unchanged.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    if cache_dir is None:
        cache_dir = Path("data/term9/features")
    if herbert_cache_dir is None:
        herbert_cache_dir = Path("data/term9/embeddings")

    metrics_path = output_dir / "metrics.json"
    metrics: dict[str, Any] = {}
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    if target not in TARGET_NAMES:
        raise SystemExit(f"Unknown target {target!r}. Choose from {TARGET_NAMES}.")
    if target == "club":
        _validate_term9_clubs(splits)
    label_names = tuple(classes) if classes is not None else _label_names(splits, target)
    _check_labels(splits, target, label_names)
    observed = {
        split: splits[split][target].astype(str).to_numpy() for split in ("val", "test")
    }
    train_y = splits["train"][target].astype(str).tolist()
    model_classes = tuple(label for label in label_names if label in set(train_y))

    for embedding in embeddings:
        logger.info("Preparing %s features", embedding)
        features = prepare_features(
            embedding,
            splits,
            cache_dir=cache_dir,
            herbert_cache_dir=herbert_cache_dir,
            word2vec_config=word2vec_config,
            herbert_model_name=herbert_model_name,
            herbert_max_length=herbert_max_length,
            herbert_batch_size=herbert_batch_size,
            recompute=recompute_features,
        )
        if transform is not None:
            features = transform(features)
        metrics.setdefault(embedding, {})
        for head in heads:
            logger.info("Training %s / %s on %s speeches", embedding, head, f"{len(train_y):,}")
            predictor, extra = _fit_head(
                head,
                features,
                train_y,
                observed["val"],
                classes=model_classes,
                hidden_dim=hidden_dim,
                dropout=dropout,
                epochs=epochs,
                patience=patience,
                batch_size=batch_size,
                seed=seed,
            )
            head_metrics: dict[str, Any] = {}
            for split in ("val", "test"):
                y_pred = predictor(features.matrices[split])
                scored = _labels_in_split(observed[split], label_names)
                text = classification_report(
                    observed[split],
                    y_pred,
                    labels=list(scored),
                    digits=3,
                    zero_division=0,
                )
                scores = _scores(observed[split], y_pred, scored)
                logger.info(
                    "%s %s %s accuracy=%.3f macro_f1=%.3f\n%s",
                    embedding,
                    head,
                    split,
                    scores["accuracy"],
                    scores["macro_f1"],
                    text,
                )
                head_metrics[split] = scores
            _save_bundle(
                output_dir / f"{embedding}_{head}.joblib",
                embedding,
                head,
                features,
                extra,
                classes=model_classes,
            )
            metrics[embedding][head] = head_metrics
            _write_metrics(metrics_path, metrics)

    _log_summary(metrics, embeddings, heads)
    return metrics


def _fit_head(
    head: str,
    features: FeatureSet,
    train_y: list[str],
    val_y: np.ndarray,
    *,
    classes: Sequence[str],
    hidden_dim: int,
    dropout: float,
    epochs: int,
    patience: int,
    batch_size: int | None,
    seed: int,
) -> tuple[Any, dict[str, Any]]:
    """Return a label predictor and the extra fields stored in the joblib bundle."""
    if head == "logreg":
        return _fit_sklearn(
            OneVsRestClassifier(
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    solver="liblinear",
                    random_state=seed,
                )
            ),
            features.matrices["train"],
            train_y,
        )

    if head == "svm":
        return _fit_sklearn(
            LinearSVC(
                class_weight="balanced",
                dual="auto",
                max_iter=5000,
                random_state=seed,
            ),
            features.matrices["train"],
            train_y,
        )

    if head == "rf":
        return _fit_sklearn(
            RandomForestClassifier(
                n_estimators=100,
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            ),
            features.matrices["train"],
            train_y,
        )

    if head == "mlp":
        model, classes = fit_mlp(
            features.matrices["train"],
            train_y,
            features.matrices["val"],
            val_y.tolist(),
            classes=classes,
            hidden_dim=hidden_dim,
            dropout=dropout,
            epochs=epochs,
            patience=patience,
            batch_size=batch_size,
            seed=seed,
        )
        resolved_batch = batch_size or 256

        def predict(matrix: Any, _model=model, _classes=classes, _batch=resolved_batch) -> np.ndarray:
            return predict_mlp(_model, matrix, _classes, batch_size=_batch)

        return predict, {
            "mlp": {
                "hidden_dim": hidden_dim,
                "dropout": dropout,
                "input_dim": int(features.matrices["train"].shape[1]),
                "state_dict": state_dict_numpy(model),
            }
        }

    raise SystemExit(f"Unknown head {head!r}. Choose from {HEAD_NAMES}.")


def _fit_sklearn(classifier: Any, matrix: Any, train_y: list[str]) -> tuple[Any, dict[str, Any]]:
    classifier.fit(matrix, train_y)

    def predict(features: Any, _classifier: Any = classifier) -> np.ndarray:
        return np.asarray(_classifier.predict(features))

    return predict, {"classifier": classifier}


def _save_bundle(
    path: Path,
    embedding: str,
    head: str,
    features: FeatureSet,
    extra: dict[str, Any],
    *,
    classes: Sequence[str],
) -> None:
    bundle = {
        "embedding": embedding,
        "head": head,
        "classes": list(classes),
        "artifact": features.artifact,
        **extra,
    }
    joblib.dump(bundle, path)
    logger.info("Saved %s", path)


def predict_saved(path: Path, features: Any, *, batch_size: int = 256) -> np.ndarray:
    """Predict labels from a joblib bundle written by ``run_training``."""
    bundle = joblib.load(path)
    classes = list(bundle["classes"])
    if bundle["head"] != "mlp":
        return np.asarray(bundle["classifier"].predict(features))
    spec = bundle["mlp"]
    model = ThreeLayerMLP(
        int(spec["input_dim"]),
        len(classes),
        int(spec["hidden_dim"]),
        float(spec["dropout"]),
    )
    load_state_dict_numpy(model, spec["state_dict"])
    model.eval()
    return predict_mlp(model, features, classes, batch_size=batch_size)


def _scores(y_true: np.ndarray, y_pred: np.ndarray, classes: Sequence[str]) -> dict[str, Any]:
    label_names = list(classes)
    report = classification_report(
        y_true,
        y_pred,
        labels=label_names,
        digits=3,
        zero_division=0,
        output_dict=True,
    )
    macro_f1 = float(f1_score(y_true, y_pred, labels=label_names, average="macro", zero_division=0))
    return {
        "accuracy": round(float((y_pred == y_true).mean()), 4),
        "macro_f1": round(macro_f1, 4),
        "labels": label_names,
        "per_class_f1": {
            label: round(float(report[label]["f1-score"]), 4) for label in label_names
        },
        "report": _json_ready(report),
    }


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def _write_metrics(path: Path, metrics: dict[str, Any]) -> None:
    path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Wrote metrics to %s", path)


def _log_summary(metrics: dict[str, Any], embeddings: list[str] | tuple[str, ...], heads: list[str] | tuple[str, ...]) -> None:
    logger.info("Test macro-F1")
    for embedding in embeddings:
        for head in heads:
            scores = metrics.get(embedding, {}).get(head, {}).get("test")
            if not scores:
                continue
            logger.info("  %-12s %-8s %.3f", embedding, head, scores["macro_f1"])


def _load_splits(splits_dir: Path) -> dict[str, pd.DataFrame]:
    splits: dict[str, pd.DataFrame] = {}
    for name in SPLIT_NAMES:
        path = splits_dir / f"{name}.csv"
        if not path.exists():
            raise SystemExit(f"Missing split file: {path}")
        splits[name] = pd.read_csv(path)
    return splits


def _label_names(splits: dict[str, pd.DataFrame], target: str) -> tuple[str, ...]:
    if target == "side":
        return SIDE_LABELS
    found: set[str] = set()
    for frame in splits.values():
        found.update(frame["club"].dropna().astype(str))
    names = tuple(label for label in TERM9_CLUBS if label in found)
    if len(names) < 2:
        raise SystemExit(f"Need at least two club labels, found {list(names)}.")
    return names


def _labels_in_split(y_true: np.ndarray, classes: Sequence[str]) -> tuple[str, ...]:
    """Keep term-9 clubs that have at least one speech in this split."""
    present = set(np.asarray(y_true).astype(str))
    names = tuple(label for label in classes if label in present)
    if not names:
        raise SystemExit("Split has none of the term 9 club labels.")
    return names


def _validate_term9_clubs(splits: dict[str, pd.DataFrame]) -> None:
    """Require every club row to be a term 9 speech with a term 9 club."""
    allowed = set(TERM9_CLUBS)
    for name, frame in splits.items():
        if "club" not in frame.columns:
            raise SystemExit(f"{name} is missing column 'club'")
        if "term" not in frame.columns:
            raise SystemExit(f"{name} is missing column 'term'; club training uses term 9 only")
        terms = sorted({int(value) for value in frame["term"].dropna().unique()})
        if terms != [9]:
            raise SystemExit(f"{name} terms={terms}; club training uses term 9 only")
        found = set(frame["club"].astype(str))
        unexpected = sorted(found - allowed)
        if unexpected:
            raise SystemExit(
                f"{name} has clubs outside term 9: {unexpected}. Allowed: {list(TERM9_CLUBS)}"
            )
        absent = [label for label in TERM9_CLUBS if label not in found]
        logger.info(
            "%s validated term=9 clubs=%s absent_from_split=%s",
            name,
            ", ".join(label for label in TERM9_CLUBS if label in found),
            absent or "[]",
        )


def _check_labels(splits: dict[str, pd.DataFrame], target: str, classes: Sequence[str]) -> None:
    allowed = set(classes)
    for name, frame in splits.items():
        if target not in frame.columns:
            raise SystemExit(f"{name} is missing column {target!r}")
        found = set(frame[target].astype(str))
        missing = [label for label in classes if label not in found] if target == "side" else []
        extra = sorted(found - allowed)
        if missing or extra:
            raise SystemExit(f"{name} labels missing={missing or '[]'} unexpected={extra or '[]'}")


def _selected(requested: list[str], allowed: tuple[str, ...]) -> list[str]:
    if "all" in requested:
        return list(allowed)
    unknown = [name for name in requested if name not in allowed]
    if unknown:
        raise SystemExit(f"Unknown selection {unknown}. Choose from {allowed} or all.")
    # Preserve canonical order so logs stay stable.
    return [name for name in allowed if name in requested]


def _parser(target: str) -> argparse.ArgumentParser:
    if target == "club":
        description = "Train the twenty embedding/head club classifiers."
        default_output = Path("models/club")
    else:
        description = "Train the twenty embedding/head left/center/right classifiers."
        default_output = Path("models/side")
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=Path("data/term9/splits"),
        help="Directory with train.csv / val.csv / test.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_output,
        help="Where to save models and metrics.json",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/term9/features"),
        help="Cache for BoW, TF-IDF, and word2vec features",
    )
    parser.add_argument(
        "--herbert-cache-dir",
        type=Path,
        default=Path("data/term9/embeddings"),
        help="Cache of mean-pooled HerBERT embeddings (.npy + meta.json)",
    )
    parser.add_argument(
        "--embedding",
        nargs="+",
        choices=[*EMBEDDING_NAMES, "all"],
        default=["all"],
        help="binary_bow, bow, word2vec, tfidf, herbert, or all",
    )
    parser.add_argument(
        "--head",
        nargs="+",
        choices=[*HEAD_NAMES, "all"],
        default=["all"],
        help="logreg, mlp, svm, rf, or all",
    )
    parser.add_argument("--epochs", type=int, default=25, help="Max MLP epochs")
    parser.add_argument("--patience", type=int, default=4, help="MLP early-stopping patience")
    parser.add_argument("--hidden-dim", type=int, default=256, help="Width of each MLP hidden layer")
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=None, help="MLP batch size (auto if omitted)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--recompute-features", action="store_true")
    parser.add_argument("--w2v-dim", type=int, default=100)
    parser.add_argument("--w2v-window", type=int, default=5)
    parser.add_argument("--w2v-min-count", type=int, default=5)
    parser.add_argument("--w2v-epochs", type=int, default=5)
    parser.add_argument("--herbert-model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--herbert-max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--herbert-batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    return parser


if __name__ == "__main__":
    main()
