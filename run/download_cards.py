"""Download the card list and images, split them, and write data/manifest.json.

    python -m scripts.download_cards            # 1,500 cards, about 7 minutes
    python -m scripts.download_cards --n 60     # quick trial

Safe to stop and run again: images already on disk are not fetched twice.
"""
import argparse
import json
import re
import time

import cv2
import numpy as np
import pandas as pd
import requests

from cardsight.data import MANIFEST, RAW, data_version, sha256

CSV = "https://huggingface.co/datasets/TheFusion21/PokemonCards/resolve/main/train.csv"
DELAY = 0.25        # seconds between downloads, to go easy on the image host


def fetch(session, url: str) -> bytes | None:
    for wait in (1, 3, 8):
        try:
            r = session.get(url, timeout=20)
            if r.status_code == 200:
                return r.content
            if r.status_code in (403, 404):
                return None
        except requests.RequestException:
            pass
        time.sleep(wait)
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=1500)
    p.add_argument("--csv", default=CSV)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.csv).drop_duplicates("id").sample(frac=1, random_state=a.seed)
    session = requests.Session()
    session.headers["User-Agent"] = "CardSight/0.1 (non-commercial student project)"

    cards, misses = [], 0
    for row in df[["id", "name", "set_name", "image_url"]].itertuples(index=False):
        if len(cards) == a.n:
            break
        url = row.image_url.replace("_hires", "")       # small image: DINOv2 only sees 224 x 308
        path = RAW / (re.sub(r"[^\w.-]", "_", row.id) + ".png")
        if path.exists():
            blob = path.read_bytes()
        else:
            blob = fetch(session, url)
            time.sleep(DELAY)
        if not blob or cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR) is None:
            misses += 1
            if misses >= 25 and not cards:
                raise SystemExit("The first 25 images all failed. The image host may be down or blocked.")
            continue
        path.write_bytes(blob)
        cards.append({"id": row.id, "name": row.name, "set": row.set_name, "image_url": url,
                      "file": path.name, "sha256": sha256(blob)})
        if len(cards) % 50 == 0:
            print(f"{len(cards)}/{a.n} cards ({misses} skipped)", flush=True)

    # split by card: two thirds train, 2/15 validation, 1/5 test (1,000 / 200 / 300 of 1,500)
    n = len(cards)
    n_train, n_val = round(n * 2 / 3), round(n * 2 / 15)
    for i, c in enumerate(cards):
        c["split"] = "train" if i < n_train else "val" if i < n_train + n_val else "test"

    manifest = {"data_version": data_version(cards), "source": a.csv, "seed": a.seed, "cards": cards}
    MANIFEST.write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"done: {n} cards, {misses} skipped, data version {manifest['data_version']}")


if __name__ == "__main__":
    main()
