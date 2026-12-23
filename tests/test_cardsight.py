import json

import numpy as np
import pytest

from app import storage
from scripts.data import data_version
from scripts.distort import phone_photo
from scripts.drift import check_drift
from scripts.gate import decide, run_gate
from scripts.registry import save_model
from scripts.search import CardIndex
from scripts.train_head import Head, evaluate, summary, train
from run.retrain import usable


def model(folder, head, data, kind="head"):
    save_model(folder, head, {"kind": kind, "data_version": data.manifest["data_version"]})
    return folder


def test_distort_is_repeatable_and_keeps_shape():
    img = np.random.default_rng(0).integers(0, 256, (342, 245, 3), dtype=np.uint8)
    a, b, c = (phone_photo(img, np.random.default_rng(s)) for s in (1, 1, 2))
    assert a.shape == img.shape and a.dtype == np.uint8
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_data_version_changes_when_one_image_changes(data):
    cards = [dict(c) for c in data.cards]
    before = data_version(cards)
    cards[3]["sha256"] = "different"
    assert data_version(cards) != before


def test_search_finds_the_card_itself(data):
    hits = CardIndex(data.clean, data.cards).query(data.clean[7], k=5)
    assert hits[0]["id"] == "c7" and hits[0]["score"] == pytest.approx(1, abs=1e-5)
    assert [h["score"] for h in hits] == sorted((h["score"] for h in hits), reverse=True)


def test_untrained_head_is_exactly_dinov2(data):
    assert np.allclose(Head().apply_np(data.clean), data.clean, atol=1e-6)


def test_training_improves_validation(data):
    base = summary(evaluate(Head(), data, "val"))["top1"]
    _, metrics = train(data, epochs=20)
    assert metrics["val_top1"] > base


def test_gate_threshold():
    assert decide(0.90, 0.91) and not decide(0.899, 0.91)


def test_gate_blocks_a_broken_model_and_passes_a_good_one(data, tmp_path):
    good, _ = train(data, epochs=20)
    broken, _ = train(data, epochs=20, shuffle_labels=True)
    prod = model(tmp_path / "prod", good, data)
    assert run_gate(prod, prod, data)["passed"]
    assert not run_gate(model(tmp_path / "bad", broken, data), prod, data)["passed"]


def test_gate_blocks_the_wrong_data_version(data, tmp_path):
    save_model(tmp_path / "m", Head(), {"kind": "head", "data_version": "old"})
    assert not run_gate(tmp_path / "m", tmp_path / "none", data)["passed"]


def test_drift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0.8, 0.05, 800)
    assert check_drift(list(ref[:10]), ref)["status"] == "waiting"
    assert check_drift(list(rng.normal(0.8, 0.05, 60)), ref)["status"] == "ok"
    assert check_drift(list(rng.normal(0.6, 0.05, 60)), ref)["status"] == "drift"
    assert check_drift(list(rng.normal(0.95, 0.02, 60)), ref)["status"] == "ok"     # better is not drift


def test_decisions_and_export(data, tmp_path, monkeypatch):
    monkeypatch.setenv("CARDSIGHT_DB", str(tmp_path / "t.db"))
    ids = [storage.log_prediction("hash", data.queries[0, 0], "c1", 0.5, 12, 1) for _ in range(4)]
    storage.log_decision(ids[0], "c1", True)        # accepted: not a correction
    storage.log_decision(ids[1], "c0", False)       # training card: usable
    storage.log_decision(ids[2], "c80", False)      # test card: must be kept out of training
    storage.log_decision(ids[3], None, False)       # not in the index
    assert [r["accepted"] for r in storage.history()] == [1, 0, 0, 0]
    out = json.loads(storage.export_corrections())
    assert [c["final_id"] for c in out] == ["c0", "c80"]
    extra = usable(out, data)
    assert [row for _, row in extra] == [0]
    assert np.allclose(extra[0][0], data.queries[0, 0], atol=1e-4)


def test_training_refuses_validation_and_test_cards(data):
    with pytest.raises(ValueError):
        train(data, epochs=1, extra=[(data.queries[80, 0], 80)])
