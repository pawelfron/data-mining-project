"""Skip-gram Word2Vec with negative sampling, trained on speech text.

Document vectors are the mean of in-vocabulary word vectors. gensim does not
publish a wheel for this interpreter, so training uses PyTorch.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data_mining_project.utils.herbert import resolve_device
from data_mining_project.utils.sejm_text import SEJM_STOP_WORDS

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[^\W\d_]{2,}", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Lowercase letter tokens with procedural Sejm stop-words removed."""
    return [token for token in _TOKEN_RE.findall(text.lower()) if token not in SEJM_STOP_WORDS]


@dataclass(frozen=True)
class Word2VecConfig:
    vector_size: int = 100
    window: int = 5
    min_count: int = 5
    negative: int = 5
    epochs: int = 5
    subsample: float = 1e-3
    lr: float = 2e-3
    batch_size: int = 1024
    pair_buffer: int = 100_000
    seed: int = 42


def fit_word2vec(
    texts: Sequence[str],
    config: Word2VecConfig | None = None,
) -> tuple[np.ndarray, dict[str, int]]:
    """Train skip-gram embeddings. Returns (vectors [V, D], word_to_index)."""
    config = config or Word2VecConfig()
    tokenized = [tokenize(text) for text in texts]
    counts = Counter(token for sentence in tokenized for token in sentence)
    vocab = [word for word, count in counts.most_common() if count >= config.min_count]
    if len(vocab) < 2:
        raise SystemExit("Word2Vec vocabulary is too small. Add text or lower min_count.")

    word_to_index = {word: index for index, word in enumerate(vocab)}
    count_arr = np.array([counts[word] for word in vocab], dtype=np.float64)
    freq = count_arr / count_arr.sum()
    keep_prob = np.minimum(1.0, np.sqrt(config.subsample / freq) + config.subsample / freq)
    noise = count_arr**0.75
    noise /= noise.sum()

    rng = np.random.default_rng(config.seed)
    sentences: list[np.ndarray] = []
    for sentence in tokenized:
        ids = [word_to_index[token] for token in sentence if token in word_to_index]
        if len(ids) < 2:
            continue
        ids_arr = np.asarray(ids, dtype=np.int64)
        kept = ids_arr[rng.random(len(ids_arr)) < keep_prob[ids_arr]]
        if len(kept) >= 2:
            sentences.append(kept)
    del tokenized

    if not sentences:
        raise SystemExit("Word2Vec has no sentences left after subsampling.")

    pairs_per_epoch = _count_pairs(sentences, config.window)
    logger.info(
        "Word2Vec vocab=%s sentences=%s pairs/epoch=%s dim=%s",
        f"{len(vocab):,}",
        f"{len(sentences):,}",
        f"{pairs_per_epoch:,}",
        config.vector_size,
    )

    device = resolve_device()
    torch.manual_seed(config.seed)
    in_embed = nn.Embedding(len(vocab), config.vector_size).to(device)
    out_embed = nn.Embedding(len(vocab), config.vector_size).to(device)
    # Adam, so both embedding matrices move within a few epochs.
    limit = 0.5 / config.vector_size
    nn.init.uniform_(in_embed.weight, -limit, limit)
    nn.init.uniform_(out_embed.weight, -limit, limit)
    optimizer = torch.optim.Adam((in_embed.weight, out_embed.weight), lr=config.lr)
    noise_t = torch.tensor(noise, dtype=torch.float32, device=device)

    total_pairs = max(pairs_per_epoch * config.epochs, 1)
    seen = 0
    for epoch in range(config.epochs):
        order = rng.permutation(len(sentences))
        loss_sum = 0.0
        loss_n = 0
        buffer_centers: list[np.ndarray] = []
        buffer_contexts: list[np.ndarray] = []
        buffered = 0

        def flush() -> None:
            nonlocal buffered, seen, loss_sum, loss_n
            if buffered == 0:
                return
            centers = np.concatenate(buffer_centers)
            contexts = np.concatenate(buffer_contexts)
            buffer_centers.clear()
            buffer_contexts.clear()
            buffered = 0
            permutation = rng.permutation(len(centers))
            for start in range(0, len(centers), config.batch_size):
                batch_idx = permutation[start : start + config.batch_size]
                batch_loss, batch_n = _skipgram_step(
                    in_embed,
                    out_embed,
                    optimizer,
                    noise_t,
                    centers[batch_idx],
                    contexts[batch_idx],
                    config.negative,
                    device,
                )
                loss_sum += batch_loss * batch_n
                loss_n += batch_n
                seen += batch_n
                progress = seen / total_pairs
                lr = config.lr * max(1e-4, 1.0 - progress)
                for group in optimizer.param_groups:
                    group["lr"] = lr

        for sentence_index in order:
            centers, contexts = _context_pairs(sentences[int(sentence_index)], config.window)
            if len(centers) == 0:
                continue
            buffer_centers.append(centers)
            buffer_contexts.append(contexts)
            buffered += len(centers)
            if buffered >= config.pair_buffer:
                flush()
        flush()
        mean_loss = loss_sum / max(loss_n, 1)
        logger.info(
            "Word2Vec epoch %s/%s loss=%.4f",
            epoch + 1,
            config.epochs,
            mean_loss,
        )

    vectors = in_embed.weight.detach().cpu().numpy().astype(np.float32, copy=False)
    if not np.isfinite(vectors).all():
        raise SystemExit("Word2Vec training produced non-finite vectors.")
    return vectors, word_to_index


def embed_documents(
    texts: Sequence[str],
    vectors: np.ndarray,
    word_to_index: dict[str, int],
) -> np.ndarray:
    """Mean of word vectors. Speeches with no in-vocab tokens become zeros."""
    dim = int(vectors.shape[1])
    embedded = np.zeros((len(texts), dim), dtype=np.float32)
    for row, text in enumerate(texts):
        indexes = [word_to_index[token] for token in tokenize(text) if token in word_to_index]
        if indexes:
            embedded[row] = vectors[indexes].mean(axis=0, dtype=np.float32)
    return embedded


def _context_pairs(token_ids: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    length = len(token_ids)
    if length < 2:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    centers: list[np.ndarray] = []
    contexts: list[np.ndarray] = []
    for offset in range(1, window + 1):
        if length <= offset:
            break
        centers.append(token_ids[:-offset])
        contexts.append(token_ids[offset:])
        centers.append(token_ids[offset:])
        contexts.append(token_ids[:-offset])
    return np.concatenate(centers), np.concatenate(contexts)


def _count_pairs(sentences: list[np.ndarray], window: int) -> int:
    total = 0
    for sentence in sentences:
        length = len(sentence)
        for offset in range(1, window + 1):
            total += 2 * max(0, length - offset)
    return total


def _skipgram_step(
    in_embed: nn.Embedding,
    out_embed: nn.Embedding,
    optimizer: torch.optim.Optimizer,
    noise: torch.Tensor,
    centers: np.ndarray,
    contexts: np.ndarray,
    negative: int,
    device: torch.device,
) -> tuple[float, int]:
    batch_n = int(len(centers))
    center_t = torch.from_numpy(centers).to(device)
    context_t = torch.from_numpy(contexts).to(device)
    negative_t = torch.multinomial(noise, batch_n * negative, replacement=True).view(batch_n, negative)

    optimizer.zero_grad(set_to_none=True)
    center_v = in_embed(center_t)
    pos_score = (center_v * out_embed(context_t)).sum(dim=1)
    neg_score = torch.bmm(out_embed(negative_t), center_v.unsqueeze(2)).squeeze(2)
    loss = -F.logsigmoid(pos_score).mean() - F.logsigmoid(-neg_score).sum(dim=1).mean()
    loss.backward()
    nn.utils.clip_grad_norm_((in_embed.weight, out_embed.weight), 5.0)
    optimizer.step()
    return float(loss.detach().cpu()), batch_n
