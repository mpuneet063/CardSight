"""Embed every card and its distorted copies once, so training takes seconds.

    python -m scripts.build_index
"""
import argparse
import time

import cv2
import numpy as np

from cardsight.data import EMBEDDINGS, RAW, load_manifest, sha256
from cardsight.distort import phone_photo
from cardsight.embed import Embedder


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--copies", type=int, default=4, help="distorted copies per card")
    a = p.parse_args()

    manifest = load_manifest()
    cards, embedder = manifest["cards"], Embedder()
    clean, queries, start = [], [], time.time()
    for i, c in enumerate(cards):
        path = RAW / c["file"]
        if sha256(path.read_bytes()) != c["sha256"]:
            raise SystemExit(f"{path} has changed since the manifest was written")
        img = cv2.imread(str(path))
        copies = [phone_photo(img, np.random.default_rng([i, j])) for j in range(a.copies)]
        vecs = embedder.embed([img] + copies)
        clean.append(vecs[0])
        queries.append(vecs[1:])
        if (i + 1) % 25 == 0:
            left = (time.time() - start) / (i + 1) * (len(cards) - i - 1)
            print(f"{i + 1}/{len(cards)} cards, about {left / 60:.0f} min left", flush=True)

    EMBEDDINGS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(EMBEDDINGS / "embeddings.npz", data_version=manifest["data_version"],
                        clean=np.stack(clean).astype(np.float16),
                        queries=np.stack(queries).astype(np.float16))
    print("saved", EMBEDDINGS / "embeddings.npz")


if __name__ == "__main__":
    main()
