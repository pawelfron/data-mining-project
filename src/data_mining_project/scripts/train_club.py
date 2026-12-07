"""Train parliamentary-club classifiers on the same embeddings and heads as side.

Five encodings (binary bag of words, bag of words, word2vec, TF-IDF, frozen
HerBERT) and four heads (logistic regression, 3-layer MLP, linear SVM, random
forest) — twenty models.

Examples:
  uv run train-club
  uv run train-club --embedding tfidf --head svm rf
"""

from __future__ import annotations

from data_mining_project.scripts.train_side import main as train_main


def main(argv: list[str] | None = None) -> None:
    train_main(argv, target="club")


if __name__ == "__main__":
    main()
