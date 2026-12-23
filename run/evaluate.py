"""Final test-set results: plain DINOv2 against the production model. Run this ONCE, at the end.

    python -m scripts.evaluate
"""
import json

import numpy as np

from cardsight.data import ROOT, EmbeddingSet
from cardsight.registry import load_model
from cardsight.train_head import Head, evaluate


def main():
    data = EmbeddingSet()
    head, card = load_model()
    copies = data.queries.shape[1]
    models = {"Plain DINOv2": Head(data.clean.shape[1]), f'Production v{card["version"]} ({card["kind"]})': head}
    hits = {name: evaluate(h, data, "test") for name, h in models.items()}

    lines = ["| Model | Top-1 (exact card) | Top-5 | Top-1 (right name) |", "|---|---|---|---|"]
    for name, h in hits.items():
        lines.append(f"| {name} | " + " | ".join(f"{h[k].mean():.1%}" for k in ("top1", "top5", "name_top1")) + " |")

    # 95% interval for the gain. Resamples cards, not photos, as copies of one card are related.
    base, new = (h["top1"].reshape(-1, copies).mean(axis=1) for h in hits.values())
    gain = new - base
    rng = np.random.default_rng(0)
    boot = gain[rng.integers(len(gain), size=(5000, len(gain)))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    lines += ["", f"Top-1 gain: {100 * gain.mean():+.1f} points (95% interval {100 * lo:+.1f} to {100 * hi:+.1f}), "
                  f"on {len(gain)} test cards with {copies} distorted copies each."]
    text = "\n".join(lines)
    print(text)
    (ROOT / "results.md").write_text(text + "\n", encoding="utf-8")

    worst = [data.cards[r] for r, s in zip(data.rows("test"), new) if s < 1]
    (ROOT / "failures.json").write_text(json.dumps(
        [{k: c[k] for k in ("id", "name", "set")} for c in worst], indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n{len(worst)} test cards missed at least once, listed in failures.json")


if __name__ == "__main__":
    main()
