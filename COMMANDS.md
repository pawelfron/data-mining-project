# Commands — second term + party (club) classification

Use the project venv (`uv run ...`). Fetching term 10 can take a long time.

## 1. Setup

```bash
uv sync
```

## 2. Download term 10 (run yourself)

```bash
uv run fetch-representatives --term 10
uv run fetch-speeches --term 10 --workers 16
```

Optional smoke test (only first 3 sitting days):

```bash
uv run fetch-speeches --term 10 --workers 8 --max-days 3
```

Or via Make:

```bash
make fetch10 WORKERS=16
```

## 3. Prepare each term

```bash
# Term 10
uv run merge-speeches --term 10
uv run clean-speeches --input data/term10/dataset.csv --output data/term10/dataset_clean.csv
uv run label-sides --input data/term10/dataset_clean.csv --output data/term10/dataset_labeled.csv

# Term 9 (refresh labels / cleaning if needed)
uv run merge-speeches --term 9
uv run clean-speeches --input data/term9/dataset.csv --output data/term9/dataset_clean.csv
uv run label-sides --input data/term9/dataset_clean.csv --output data/term9/dataset_labeled.csv
```

Or:

```bash
make prepare-term SEJM_TERM=10
make prepare-term SEJM_TERM=9
```

## 4. Combine terms + split

```bash
uv run combine-datasets --terms 9,10 --output data/combined/dataset_labeled.csv
uv run split-dataset --input data/combined/dataset_labeled.csv --output-dir data/combined/splits
```

Or:

```bash
make prepare-combined
```

## 5. Train side + club (TF-IDF)

```bash
uv run train-baseline --splits-dir data/combined/splits --output-dir models
```

Produces:

- `models/side_tfidf.joblib`
- `models/club_tfidf.joblib`
- `models/baseline_metrics.json`

## 5b. Train left / center / right (five embeddings × four heads)

Embeddings: binary bag of words, bag of words, word2vec, TF-IDF, frozen HerBERT.
Heads: balanced logistic regression, a 3-layer MLP (`Linear → ReLU → Linear → ReLU → Linear`), a balanced linear SVM (`LinearSVC`), and a balanced random forest. That is 20 models.

```bash
uv run train-side --splits-dir data/term9/splits --output-dir models/side
```

One cell of the grid:

```bash
uv run train-side --embedding tfidf herbert --head logreg svm
uv run train-side --embedding word2vec --head mlp rf
```

Notebook (same training functions): `src/data_mining_project/notebooks/train_side.ipynb`

PCA before logistic regression and the MLP only, written to a separate directory so `models/side/` stays as-is: `src/data_mining_project/notebooks/train_side_pca.ipynb` (`models/side_pca/`).

Produces `models/side/<embedding>_<head>.joblib` and `models/side/metrics.json`.
Feature caches land in `data/term9/features/`. HerBERT reuses `data/term9/embeddings/` when `meta.json` matches.

## 5c. Train parliamentary club (the same 20 models)

Same embeddings, heads, and feature caches as the side grid. Labels are the `club` column.

```bash
uv run train-club --splits-dir data/term9/splits --output-dir models/club
```

Notebook: `src/data_mining_project/notebooks/train_club.ipynb`

Produces `models/club/<embedding>_<head>.joblib` and `models/club/metrics.json`.

## 6. Predict

```bash
uv run predict-side "Musimy podnieść płacę minimalną i chronić prawa pracownicze."
uv run predict-club "Musimy podnieść płacę minimalną i chronić prawa pracownicze."
```

## 7. Presentation notebook

```bash
uv run jupyter notebook src/data_mining_project/notebooks/presentation.ipynb
```

Select kernel **Python (data-mining-project)** / `.venv`.
