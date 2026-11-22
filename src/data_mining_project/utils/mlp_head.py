"""3-layer MLP classifier trained on frozen embeddings."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import torch
from scipy import sparse
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch import nn

from data_mining_project.utils.herbert import resolve_device

logger = logging.getLogger(__name__)

Matrix = np.ndarray | sparse.spmatrix


class ThreeLayerMLP(nn.Module):
    """Input -> hidden -> hidden -> class logits. Three linear layers."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def fit_mlp(
    train_x: Matrix,
    train_y: Sequence[str],
    val_x: Matrix,
    val_y: Sequence[str],
    *,
    classes: Sequence[str],
    hidden_dim: int = 256,
    dropout: float = 0.2,
    epochs: int = 25,
    patience: int = 4,
    batch_size: int | None = None,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
) -> tuple[ThreeLayerMLP, list[str]]:
    """Train with balanced class weights and early stopping on val macro-F1."""
    class_list = list(classes)
    y_train = _encode(train_y, class_list)
    y_val = np.asarray(list(val_y))
    input_dim = int(train_x.shape[1])
    if batch_size is None:
        batch_size = _default_batch_size(input_dim)

    weights = compute_class_weight(
        "balanced",
        classes=np.asarray(class_list),
        y=np.asarray(list(train_y)),
    )
    device = resolve_device()
    torch.manual_seed(seed)
    model = ThreeLayerMLP(input_dim, len(class_list), hidden_dim, dropout).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    rng = np.random.default_rng(seed)

    best_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    waits = patience
    logger.info(
        "MLP input_dim=%s hidden=%s batch=%s device=%s",
        input_dim,
        hidden_dim,
        batch_size,
        device,
    )

    for epoch in range(epochs):
        model.train()
        loss_sum = 0.0
        seen = 0
        order = rng.permutation(train_x.shape[0])
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            features = torch.from_numpy(_dense_rows(train_x, idx)).to(device)
            targets = torch.from_numpy(y_train[idx]).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            batch_n = int(len(idx))
            loss_sum += float(loss.detach().cpu()) * batch_n
            seen += batch_n

        predictions = predict_mlp(model, val_x, class_list, batch_size=batch_size, device=device)
        macro_f1 = _macro_f1(y_val, predictions, class_list)
        logger.info(
            "MLP epoch %s/%s loss=%.4f val_macro_f1=%.4f",
            epoch + 1,
            epochs,
            loss_sum / max(seen, 1),
            macro_f1,
        )
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            waits = patience
        else:
            waits -= 1
            if waits == 0:
                logger.info("MLP early stop at epoch %s (best val macro-F1=%.4f)", epoch + 1, best_f1)
                break

    if best_state is None:
        raise SystemExit("MLP training did not produce a checkpoint.")
    model.load_state_dict(best_state)
    model.to(torch.device("cpu"))
    model.eval()
    return model, class_list


@torch.inference_mode()
def predict_mlp(
    model: ThreeLayerMLP,
    features: Matrix,
    classes: Sequence[str],
    *,
    batch_size: int = 256,
    device: torch.device | None = None,
) -> np.ndarray:
    resolved = device or next(model.parameters()).device
    model.eval()
    chunks: list[np.ndarray] = []
    n_rows = int(features.shape[0])
    for start in range(0, n_rows, batch_size):
        idx = np.arange(start, min(start + batch_size, n_rows))
        batch = torch.from_numpy(_dense_rows(features, idx)).to(resolved)
        chunks.append(model(batch).argmax(dim=1).cpu().numpy())
    indexes = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int64)
    labels = np.asarray(list(classes))
    return labels[indexes]


def state_dict_numpy(model: ThreeLayerMLP) -> dict[str, np.ndarray]:
    return {key: value.detach().cpu().numpy() for key, value in model.state_dict().items()}


def load_state_dict_numpy(model: ThreeLayerMLP, state: dict[str, np.ndarray]) -> None:
    model.load_state_dict({key: torch.from_numpy(value) for key, value in state.items()})


def _encode(labels: Sequence[str], classes: Sequence[str]) -> np.ndarray:
    index = {label: i for i, label in enumerate(classes)}
    missing = sorted({label for label in labels if label not in index})
    if missing:
        raise SystemExit(f"Labels not in {list(classes)}: {missing}")
    return np.fromiter((index[label] for label in labels), dtype=np.int64, count=len(labels))


def _dense_rows(features: Matrix, idx: np.ndarray) -> np.ndarray:
    rows = features[idx]
    if sparse.issparse(rows):
        rows = rows.toarray()
    return np.asarray(rows, dtype=np.float32)


def _default_batch_size(input_dim: int) -> int:
    if input_dim > 20_000:
        return 128
    if input_dim > 5_000:
        return 256
    return 512


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, classes: Sequence[str]) -> float:
    return float(f1_score(y_true, y_pred, labels=list(classes), average="macro", zero_division=0))
