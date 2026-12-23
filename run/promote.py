"""Run the gate on a registered version. If it passes, it becomes the production model.

    python -m scripts.promote --version 2
"""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

from cardsight.data import PRODUCTION, EmbeddingSet
from cardsight.gate import report, run_gate
from cardsight.registry import fetch_version, load_model, mark_production
from cardsight.train_head import evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--version", type=int, required=True)
    a = p.parse_args()

    data = EmbeddingSet()
    with tempfile.TemporaryDirectory() as tmp:
        fetch_version(a.version, Path(tmp))
        result = run_gate(Path(tmp), PRODUCTION, data)
        print(report(result))
        if not result["passed"]:
            sys.exit(1)
        PRODUCTION.mkdir(parents=True, exist_ok=True)
        for f in ("head.pt", "model_card.json"):
            shutil.copy(Path(tmp) / f, PRODUCTION / f)

    # the drift check compares live scores with these
    head, _ = load_model(PRODUCTION)
    scores = evaluate(head, data, "val")["score"]
    (PRODUCTION / "reference_scores.json").write_text(json.dumps([round(float(s), 4) for s in scores]))
    mark_production(a.version)
    print(f"version {a.version} is now in models/production/. Commit that folder to deploy it.")


if __name__ == "__main__":
    main()
