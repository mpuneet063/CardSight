import numpy as np
import pytest

from cardsight.data import EmbeddingSet, data_version, unit


@pytest.fixture
def data(tmp_path):
    """90 made-up cards. A fixed 'photo effect' is added to every query, which a head can learn to undo."""
    rng = np.random.default_rng(0)
    n, d = 90, 384
    clean = unit(rng.normal(size=(n, d)) + 3 * rng.normal(size=d))
    effect = rng.normal(size=(6, d)) / np.sqrt(d)
    queries = unit(clean[:, None] + rng.normal(size=(n, 4, 6)) @ effect * 0.6 + rng.normal(size=(n, 4, d)) * 0.012)
    cards = [{"id": f"c{i}", "name": f"Card {i // 2}", "set": "Test", "image_url": "", "sha256": str(i),
              "split": "train" if i < 60 else "val" if i < 75 else "test"} for i in range(n)]
    manifest = {"data_version": data_version(cards), "cards": cards}
    np.savez(tmp_path / "embeddings.npz", data_version=manifest["data_version"], clean=clean, queries=queries)
    return EmbeddingSet(tmp_path, manifest)
