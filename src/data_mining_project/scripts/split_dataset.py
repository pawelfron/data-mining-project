"""Split labeled speeches into train/val/test by speaker (member per term).

Kukiz15, LD, and PS are omitted. Speakers are stratified by club so each
remaining club, including Konfederacja, contributes speeches to the test split.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from data_mining_project.utils.client import configure_logging

logger = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")
# Too few speakers to appear in every split.
OMITTED_CLUBS = ("Kukiz15", "LD", "PS")


def main(argv: list[str] | None = None) -> None:
    configure_logging()
    args = _parser().parse_args(argv)
    if not args.input.exists():
        raise SystemExit(f"Missing input file: {args.input}")

    df = pd.read_csv(args.input)
    required = {"member_id", "club", "side", "text"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Input is missing columns: {', '.join(sorted(missing))}")

    df = _omit_small_clubs(df)
    if "speaker_key" not in df.columns:
        if "term" in df.columns:
            df["speaker_key"] = df["term"].astype(str) + "_" + df["member_id"].astype(str)
        else:
            df["speaker_key"] = df["member_id"].astype(str)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    assignments = _assign_speakers(
        df,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    df["split"] = df["speaker_key"].map(assignments)
    _require_konfederacja_in_test(df)

    for name in SPLITS:
        part = df.loc[df["split"] == name].drop(columns=["split"])
        path = args.output_dir / f"{name}.csv"
        part.to_csv(path, index=False)
        logger.info(
            "%s: %s speeches, %s speakers -> %s",
            name,
            f"{len(part):,}",
            part["speaker_key"].nunique(),
            path,
        )

    _log_distribution(df)


def _assign_speakers(
    df: pd.DataFrame,
    *,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> dict[str, str]:
    if train_ratio <= 0 or val_ratio < 0 or train_ratio + val_ratio >= 1:
        raise SystemExit("Need train_ratio > 0, val_ratio >= 0, and train+val < 1")

    rng = np.random.default_rng(seed)
    speakers = (
        df.groupby("speaker_key", as_index=False)
        .agg(club=("club", _majority_label), side=("side", _majority_label))
        .sort_values("speaker_key")
    )

    assignments: dict[str, str] = {}
    # Stratify by club so Konfederacja and the other remaining clubs each
    # place speakers in train, val, and test.
    for _, group in speakers.groupby("club", sort=True):
        ids = group["speaker_key"].to_numpy(copy=True)
        rng.shuffle(ids)
        n = len(ids)
        n_train = max(1, int(round(n * train_ratio))) if n > 2 else max(1, n - 1)
        n_val = int(round(n * val_ratio)) if n > 2 else 0
        if n_train + n_val >= n:
            n_val = max(0, n - n_train - 1)
        train_ids = ids[:n_train]
        val_ids = ids[n_train : n_train + n_val]
        test_ids = ids[n_train + n_val :]
        for speaker_key in train_ids:
            assignments[str(speaker_key)] = "train"
        for speaker_key in val_ids:
            assignments[str(speaker_key)] = "val"
        for speaker_key in test_ids:
            assignments[str(speaker_key)] = "test"
    return assignments


def _omit_small_clubs(df: pd.DataFrame) -> pd.DataFrame:
    clubs = df["club"].astype(str)
    dropped = clubs.isin(OMITTED_CLUBS)
    if not dropped.any():
        return df
    counts = clubs.loc[dropped].value_counts()
    summary = ", ".join(f"{club}={int(count)}" for club, count in counts.items())
    logger.info("Omitting %s speeches from %s", f"{int(dropped.sum()):,}", summary)
    return df.loc[~dropped].reset_index(drop=True)


def _require_konfederacja_in_test(df: pd.DataFrame) -> None:
    clubs = set(df["club"].astype(str))
    if "Konfederacja" not in clubs:
        return
    test = df.loc[df["split"] == "test"]
    speeches = int((test["club"].astype(str) == "Konfederacja").sum())
    if speeches == 0:
        raise SystemExit("Konfederacja has no speeches in the test split.")
    speakers = test.loc[test["club"].astype(str) == "Konfederacja", "speaker_key"].nunique()
    logger.info("Konfederacja test speeches: %s (%s speakers)", f"{speeches:,}", speakers)


def _majority_label(series: pd.Series) -> str:
    return str(series.value_counts().index[0])


def _log_distribution(df: pd.DataFrame) -> None:
    for name in SPLITS:
        part = df.loc[df["split"] == name]
        side_counts = part["side"].value_counts().to_dict()
        club_counts = part["club"].value_counts().to_dict()
        logger.info(
            "%s side distribution: %s",
            name,
            ", ".join(f"{key}={value}" for key, value in side_counts.items()),
        )
        logger.info(
            "%s clubs: %s",
            name,
            ", ".join(f"{key}={value}" for key, value in club_counts.items()),
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create speaker-wise train/val/test splits. "
            "Omits Kukiz15, LD, and PS, and keeps Konfederacja in the test split."
        ),
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/combined/dataset_labeled.csv"),
        help="Labeled speeches CSV",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/combined/splits"),
        help="Directory for train.csv / val.csv / test.csv",
    )
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser


if __name__ == "__main__":
    main()
