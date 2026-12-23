"""MLflow tracking and registry, plus the plain files the app loads."""
import json
import os
import subprocess
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import torch

from cardsight.data import PRODUCTION, ROOT

MODEL_NAME = "cardsight-head"


def _mlflow():
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    import mlflow                       # imported here so the app does not need MLflow
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name("cardsight") is None:
        mlflow.create_experiment("cardsight", artifact_location=(ROOT / "mlartifacts").as_uri())
    mlflow.set_experiment("cardsight")
    return mlflow


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "no-git"


@contextmanager
def tracked_run(kind: str, params: dict, data_version: str):
    mlflow = _mlflow()
    with mlflow.start_run(run_name=kind):
        mlflow.log_params({"kind": kind, "data_version": data_version, **params})
        mlflow.set_tag("code_commit", git_commit())

        def log_epoch(epoch, loss, val):
            mlflow.log_metrics({"train_loss": loss, "val_top1_epoch": val["top1"]}, step=epoch)
        yield log_epoch


def save_model(folder: Path, head, card: dict):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(head.state_dict(), folder / "head.pt")
    (folder / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")


def load_model(folder: Path = PRODUCTION):
    from cardsight.train_head import Head
    folder = Path(folder)
    card = json.loads((folder / "model_card.json").read_text(encoding="utf-8"))
    state = torch.load(folder / "head.pt", weights_only=True)
    head = Head(state["W.weight"].shape[0])
    head.load_state_dict(state)
    return head.eval(), card


def log_candidate(head, kind: str, metrics: dict, data) -> int:
    """Store the model in the current run and register it. Returns its version number."""
    mlflow = _mlflow()
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    run = mlflow.active_run()
    mlflow.log_metrics({k: v for k, v in metrics.items()})
    card = {"kind": kind, "run_id": run.info.run_id, "data_version": data.manifest["data_version"],
            "code_commit": git_commit(), "metrics": metrics,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with tempfile.TemporaryDirectory() as tmp:
        save_model(Path(tmp), head, card)
        mlflow.log_artifacts(tmp, "model")

    client = MlflowClient()
    try:
        client.create_registered_model(MODEL_NAME)
    except MlflowException:
        pass                            # already exists
    mv = client.create_model_version(MODEL_NAME, f"{run.info.artifact_uri}/model", run.info.run_id)
    return int(mv.version)


def fetch_version(version: int, folder: Path):
    """Copy a registered version out of MLflow into a folder."""
    mlflow = _mlflow()
    from mlflow import MlflowClient
    mv = MlflowClient().get_model_version(MODEL_NAME, str(version))
    src = mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path="model")
    head, card = load_model(src)
    card["version"] = int(version)
    save_model(folder, head, card)


def mark_production(version: int):
    _mlflow()
    from mlflow import MlflowClient
    MlflowClient().set_registered_model_alias(MODEL_NAME, "production", str(version))
