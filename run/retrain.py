"""Train a new candidate that includes human corrections, then run the gate.

Read through corrections.json first and delete anything wrong: a bad correction teaches a bad lesson.

    python -m scripts.retrain corrections.json
"""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from cardsight.data import PRODUCTION, EmbeddingSet, unit
from cardsight.gate import report, run_gate
from cardsight.registry import fetch_version, log_candidate, tracked_run
from cardsight.train_head import train


def usable(corrections: list[dict], data: EmbeddingSet) -> list[tuple[np.ndarray, int]]:
    """Keep corrections for training cards only, so validation and test cards stay unseen."""
    row = {c["id"]: i for i, c in enumerate(data.cards) if c["split"] == "train"}
    return [(unit(c["embedding"]), row[c["final_id"]]) for c in corrections if c["final_id"] in row]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("corrections")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--temperature", type=float, default=0.07)
    a = p.parse_args()

    data = EmbeddingSet()
    corrections = json.loads(Path(a.corrections).read_text(encoding="utf-8"))
    extra = usable(corrections, data)
    print(f"{len(corrections)} corrections, {len(extra)} usable (the rest are validation or test cards)")
    if not extra:
        raise SystemExit("Nothing to retrain on.")

    params = dict(lr=a.lr, temperature=a.temperature)
    with tracked_run("retrain", {**params, "corrections": len(extra)}, data.manifest["data_version"]) as log_epoch:
        head, metrics = train(data, extra=extra, on_epoch=log_epoch, **params)
        version = log_candidate(head, "retrain", metrics, data)

    with tempfile.TemporaryDirectory() as tmp:
        fetch_version(version, Path(tmp))
        result = run_gate(Path(tmp), PRODUCTION, data)
    print(report(result))
    if result["passed"]:
        print(f"To make it live: python -m scripts.promote --version {version}")


if __name__ == "__main__":
    main()
