import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from app import storage, theme
from scripts.data import PRODUCTION, ROOT
from scripts.drift import check_drift

st.set_page_config(page_title="CardSight monitoring", page_icon="🃏", layout="wide")
theme.apply()

card = json.loads((PRODUCTION / "model_card.json").read_text(encoding="utf-8"))
reference = json.loads((PRODUCTION / "reference_scores.json").read_text())
theme.title("Monitoring", "How the live model is doing",
            f'Production model v{card["version"]} ({card["kind"]}) · data {card["data_version"]} · '
            f'code {card["code_commit"]} · trained {card["created"]}')


def show_drift(result: dict):
    if result["status"] == "waiting":
        st.info(f'Drift check needs {result["needed"]} predictions. There are {result["n"]} so far.')
        return
    text = (f'Median score {result["recent_median"]:.2f}, against {result["reference_median"]:.2f} '
            f'in validation (p = {result["p_value"]:.2g}, {result["n"]} images).')
    st.error("Drift alert. " + text) if result["status"] == "drift" else st.success("No drift. " + text)


df = pd.DataFrame(storage.history())
if df.empty:
    st.info("No predictions yet.")
else:
    # scores from different models are not comparable, so only use the current one
    df = df[df.model_version == str(card["version"])]
    decided = df.dropna(subset=["accepted"])
    a, b, c, d = st.columns(4)
    a.metric("Predictions", len(df))
    b.metric("Decisions", len(decided))
    c.metric("Override rate", f"{1 - decided.accepted.mean():.0%}" if len(decided) else "n/a")
    d.metric("Median response", f"{df.latency_ms.median():.0f} ms" if len(df) else "n/a")
    st.subheader("Match score per prediction")
    st.line_chart(df.reset_index(drop=True).score, color="#F0CB6B")

st.subheader("Drift check on the last 100 predictions")
show_drift(check_drift([] if df.empty else df.score.tail(100).tolist(), reference))

demo = ROOT / "data" / "drift_demo.json"
if demo.exists():
    with st.expander("Simulated example: what an alert looks like"):
        st.caption("These images were made by distorting card scans. They are not real uploads.")
        for name, result in json.loads(demo.read_text()).items():
            st.write(f"**{name.capitalize()}**")
            show_drift(result)

st.subheader("Corrections for retraining")
st.download_button("Export corrections.json", storage.export_corrections(), "corrections.json", "application/json")
st.caption("Check these by hand, then run: python -m run.retrain corrections.json. "
           "This log resets when the app is redeployed, so export first.")
