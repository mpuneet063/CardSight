"""Where files live, and how the card list and embeddings are loaded."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANIFEST = ROOT / "data" / "manifest.json"
EMBEDDINGS = ROOT / "data" / "embeddings"
PRODUCTION = ROOT / "models" / "production"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def data_version(cards: list[dict]) -> str:
    """One short code for the whole dataset. Changing any image or split changes it."""
    lines = sorted(f'{c["id"]},{c["split"]},{c["sha256"]}' for c in cards)
    return sha256("\n".join(lines).encode())[:12]


def load_manifest(path: Path = MANIFEST) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def unit(x: np.ndarray) -> np.ndarray:
    """Scale each vector to length 1."""
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


class EmbeddingSet:
    """clean: (n, d), one row per card.  queries: (n, copies, d), distorted copies.
    n = number of cards, d = 384 numbers per embedding. Rows follow the manifest order."""

    def __init__(self, folder: Path = EMBEDDINGS, manifest: dict | None = None):
        self.manifest = manifest or load_manifest()
        self.cards = self.manifest["cards"]
        f = np.load(Path(folder) / "embeddings.npz")
        if str(f["data_version"]) != self.manifest["data_version"]:
            raise ValueError("Embeddings were built from a different data version. "
                             "Run: python -m scripts.build_index")
        self.clean = unit(f["clean"])
        self.queries = unit(f["queries"])

    def rows(self, split: str) -> np.ndarray:
        return np.array([i for i, c in enumerate(self.cards) if c["split"] == split])
