"""The quality gate. Blocks a model that is worse than the one in production.

    python -m cardsight.gate --candidate models/production --production path/to/old/model
"""
import argparse
import sys
from pathlib import Path

from cardsight.data import EmbeddingSet
from cardsight.registry import load_model
from cardsight.train_head import Head, evaluate, summary

MAX_DROP = 0.01     # allowed fall in validation top-1 accuracy: 1 percentage point


def decide(candidate_top1: float, production_top1: float, max_drop: float = MAX_DROP) -> bool:
    return candidate_top1 >= production_top1 - max_drop - 1e-9


def run_gate(candidate: Path, production: Path, data: EmbeddingSet) -> dict:
    """Scores both models again here. It never trusts the numbers written in a model card."""
    head, card = load_model(candidate)
    if (Path(production) / "head.pt").exists():
        prod_head, prod_card = load_model(production)
        prod_name = f'v{prod_card.get("version", "?")}'
    else:
        prod_head, prod_name = Head(data.clean.shape[1]), "plain DINOv2"

    cand, prod = (summary(evaluate(h, data, "val")) for h in (head, prod_head))
    reasons = []
    if card["data_version"] != data.manifest["data_version"]:
        reasons.append("the model was trained on a different data version")
    if not decide(cand["top1"], prod["top1"]):
        reasons.append(f"top-1 fell by {100 * (prod['top1'] - cand['top1']):.1f} points "
                       f"(limit {100 * MAX_DROP:.0f})")
    return {"passed": not reasons, "reasons": reasons, "candidate": cand, "production": prod,
            "candidate_name": f'v{card.get("version", "?")} ({card["kind"]})',
            "production_name": prod_name}


def report(r: dict) -> str:
    lines = [f'{"model":<24}{"top-1":>8}{"top-5":>8}']
    for who in ("production", "candidate"):
        m = r[who]
        lines.append(f'{r[who + "_name"]:<24}{m["top1"]:>8.1%}{m["top5"]:>8.1%}')
    lines.append("GATE PASSED" if r["passed"] else "GATE BLOCKED: " + "; ".join(r["reasons"]))
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--candidate", required=True)
    p.add_argument("--production", required=True)
    a = p.parse_args()
    result = run_gate(Path(a.candidate), Path(a.production), EmbeddingSet())
    print(report(result))
    sys.exit(0 if result["passed"] else 1)
