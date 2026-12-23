import numpy as np


class CardIndex:
    """Finds the closest cards. Vectors must have length 1, so a dot product is cosine similarity."""

    def __init__(self, vecs: np.ndarray, cards: list[dict]):
        self.vecs = vecs        # (n, d)
        self.cards = cards      # n dicts with id, name, set, image_url

    def query(self, vec: np.ndarray, k: int = 5) -> list[dict]:
        scores = self.vecs @ vec
        best = np.argsort(-scores)[:k]
        return [{**self.cards[i], "score": float(scores[i])} for i in best]


def topk_accuracy(query_vecs: np.ndarray, true_rows: np.ndarray,
                  index_vecs: np.ndarray, names: list[str] | None = None) -> dict:
    """Per-query hits, as arrays of 0/1, plus the best score for each query."""
    scores = query_vecs @ index_vecs.T                    # (queries, cards)
    top5 = np.argsort(-scores, axis=1)[:, :5]
    out = {
        "top1": (top5[:, 0] == true_rows).astype(float),
        "top5": (top5 == true_rows[:, None]).any(axis=1).astype(float),
        "score": scores[np.arange(len(scores)), top5[:, 0]],
    }
    if names is not None:                                 # right name, any printing
        names = np.array(names)
        out["name_top1"] = (names[top5[:, 0]] == names[true_rows]).astype(float)
    return out
