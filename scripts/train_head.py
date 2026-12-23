"""The projection head: one small layer trained on top of frozen DINOv2 embeddings.

    python -m cardsight.train_head --baseline        # no training, plain DINOv2
    python -m cardsight.train_head --lr 1e-3         # train a head
    python -m cardsight.train_head --shuffle-labels  # deliberately broken, to test the gate
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from cardsight.data import EmbeddingSet
from cardsight.search import topk_accuracy


class Head(nn.Module):
    """output = normalise(x + W x). W starts at zero, so an untrained head is exactly DINOv2."""

    def __init__(self, dim: int = 384):
        super().__init__()
        self.W = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.W.weight)

    def forward(self, x):
        return F.normalize(x + self.W(x), dim=-1)

    @torch.inference_mode()
    def apply_np(self, x: np.ndarray) -> np.ndarray:
        return self(torch.from_numpy(np.asarray(x, dtype=np.float32))).numpy()


def evaluate(head: Head, data: EmbeddingSet, split: str) -> dict:
    """Search every distorted copy in this split against ALL cards."""
    rows = data.rows(split)
    copies = data.queries.shape[1]
    q = head.apply_np(data.queries[rows].reshape(-1, data.queries.shape[-1]))
    return topk_accuracy(q, np.repeat(rows, copies), head.apply_np(data.clean),
                         [c["name"] for c in data.cards])


def summary(result: dict) -> dict:
    return {k: float(result[k].mean()) for k in ("top1", "top5", "name_top1")}


def train(data: EmbeddingSet, lr: float = 1e-3, temperature: float = 0.07, epochs: int = 40,
          batch_size: int = 128, weight_decay: float = 1e-2, seed: int = 0,
          extra: list[tuple[np.ndarray, int]] = (), shuffle_labels: bool = False,
          on_epoch=None) -> tuple[Head, dict]:
    """extra: corrected uploads, as (embedding, card row). Returns the best epoch's head."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rows = data.rows("train")

    # every training card has a list of query vectors: distorted copies plus any corrections
    pool = {int(r): list(data.queries[r]) for r in rows}
    for vec, row in extra:
        if row not in pool:
            raise ValueError("A correction points at a validation or test card")
        pool[row].append(vec)

    target = dict(zip(rows, rng.permutation(rows) if shuffle_labels else rows))
    head = Head(data.clean.shape[1])
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    clean = torch.from_numpy(data.clean)
    best = {"key": (-1.0, 0.0)}

    for epoch in range(1, epochs + 1):
        order, losses = rng.permutation(rows), []
        for i in range(0, len(order), batch_size):
            batch = order[i:i + batch_size]
            if len(batch) < 2:
                continue
            q = torch.from_numpy(np.stack([pool[r][rng.integers(len(pool[r]))] for r in batch]))
            c = clean[torch.as_tensor([int(target[r]) for r in batch])]
            # InfoNCE loss: each photo should match its own card better than any other in the batch
            logits = head(q) @ head(c).T / temperature
            labels = torch.arange(len(batch))
            loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())

        val = summary(evaluate(head, data, "val"))
        if on_epoch:
            on_epoch(epoch, float(np.mean(losses)), val)
        key = (val["top1"], val["top5"])
        if key > best["key"] or shuffle_labels:     # the broken model keeps its last epoch, not its best
            best = {"key": key, "epoch": epoch, "val": val,
                    "state": {k: v.clone() for k, v in head.state_dict().items()}}

    head.load_state_dict(best["state"])
    return head, {"best_epoch": best["epoch"], **{f"val_{k}": v for k, v in best["val"].items()}}


def main():
    from cardsight.registry import log_candidate, tracked_run

    p = argparse.ArgumentParser()
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--shuffle-labels", action="store_true")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    data = EmbeddingSet()
    kind = "baseline" if a.baseline else "broken" if a.shuffle_labels else "head"
    params = {} if a.baseline else dict(lr=a.lr, temperature=a.temperature, epochs=a.epochs,
                                        seed=a.seed, shuffle_labels=a.shuffle_labels)
    with tracked_run(kind, params, data.manifest["data_version"]) as log_epoch:
        if a.baseline:
            head = Head(data.clean.shape[1])
            metrics = {f"val_{k}": v for k, v in summary(evaluate(head, data, "val")).items()}
        else:
            head, metrics = train(data, on_epoch=log_epoch, **params)
        version = log_candidate(head, kind, metrics, data)
    print(f"registered version {version} ({kind}):", {k: round(v, 4) for k, v in metrics.items()})
    print(f"next: python -m scripts.promote --version {version}")


if __name__ == "__main__":
    main()
