"""Show that the drift check works, using normal and very poor SIMULATED photos.

    python -m scripts.simulate_drift
"""
import json

import cv2
import numpy as np

from cardsight.data import RAW, ROOT, EmbeddingSet
from cardsight.distort import phone_photo
from cardsight.drift import check_drift
from cardsight.embed import Embedder
from cardsight.registry import PRODUCTION, load_model


def main():
    data, embedder = EmbeddingSet(), Embedder()
    head, _ = load_model()
    index = head.apply_np(data.clean)
    reference = json.loads((PRODUCTION / "reference_scores.json").read_text())
    rows = np.resize(data.rows("val"), 60)          # repeats cards if there are fewer than 60
    imgs = [cv2.imread(str(RAW / data.cards[r]["file"])) for r in rows]

    out = {}
    for name, strength in (("normal photos", 1.0), ("very poor photos", 3.0)):
        photos = [phone_photo(im, np.random.default_rng([99, i]), strength) for i, im in enumerate(imgs)]
        scores = (head.apply_np(embedder.embed(photos)) @ index.T).max(axis=1)
        out[name] = {"scores": [round(float(s), 4) for s in scores], **check_drift(list(scores), reference)}
        print(f"{name}: {out[name]['status']} (p = {out[name]['p_value']:.2g})")
    (ROOT / "data" / "drift_demo.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
