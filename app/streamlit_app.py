import sys
import time
from pathlib import Path

import cv2
import numpy as np
import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import storage
from cardsight.data import EmbeddingSet, sha256
from cardsight.distort import phone_photo
from cardsight.embed import Embedder
from cardsight.registry import load_model
from cardsight.search import CardIndex

st.set_page_config(page_title="CardSight", page_icon="🃏", layout="wide")


@st.cache_resource(show_spinner="Loading the model (first visit only)...")
def load():
    head, card = load_model()
    data = EmbeddingSet()
    return Embedder(), head, card, CardIndex(head.apply_np(data.clean), data.cards), data


embedder, head, model_card, index, data = load()

st.title("CardSight")
st.write("Suggests which Pokémon card is in an image. **You make the final call**, and every decision is logged.")
st.caption(f'Model v{model_card["version"]} ({model_card["kind"]}) · searches {len(index.cards):,} cards · '
           "images are not stored, only a hash and an embedding")

left, right = st.columns([1, 2], gap="large")

with left:
    upload = st.file_uploader("Upload a cropped, roughly straight card image", type=["png", "jpg", "jpeg", "webp"])
    if st.button("Try a sample card"):
        rng = np.random.default_rng()
        card = data.cards[rng.choice(data.rows("test"))]
        try:
            r = requests.get(card["image_url"], timeout=15)
            r.raise_for_status()
            img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
            _, buf = cv2.imencode(".png", phone_photo(img, rng))
            st.session_state.update(photo=buf.tobytes(), source="sample")
        except (requests.RequestException, cv2.error):
            st.error("The sample could not be downloaded. Please upload an image instead.")
    if upload is not None and st.session_state.get("upload_id") != upload.file_id:
        st.session_state.update(photo=upload.getvalue(), source="upload", upload_id=upload.file_id)

photo = st.session_state.get("photo")
if photo is None:
    right.info("Upload a card or try a sample to start.")
    st.stop()

if st.session_state.get("photo_hash") != sha256(photo):         # a new image: predict once and log it
    img = cv2.imdecode(np.frombuffer(photo, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        st.error("That file could not be read as an image.")
        st.stop()
    start = time.perf_counter()
    vec = embedder.embed([img])[0]
    matches = index.query(head.apply_np(vec), k=5)
    latency = 1000 * (time.perf_counter() - start)
    pid = storage.log_prediction(sha256(photo), vec, matches[0]["id"], matches[0]["score"],
                                 latency, model_card["version"])
    st.session_state.update(photo_hash=sha256(photo), matches=matches, latency=latency, pid=pid, done=None)

matches, pid = st.session_state.matches, st.session_state.pid
left.image(photo, caption="Simulated photo of a sample card" if st.session_state.source == "sample" else "Your image")

with right:
    st.subheader(f'Suggestion: {matches[0]["name"]}, {matches[0]["set"]}')
    st.caption(f'Similarity {matches[0]["score"]:.2f} (1 is identical; this is not a probability) · '
               f"{st.session_state.latency:.0f} ms")
    for col, m in zip(st.columns(5), matches):
        col.image(m["image_url"])
        col.caption(f'{m["name"]}  \n{m["set"]}  \n{m["score"]:.2f}')

    if st.session_state.done:
        st.success(st.session_state.done)
    else:
        if st.button("Accept suggestion", type="primary"):
            storage.log_decision(pid, matches[0]["id"], accepted=True)
            st.session_state.done = "Accepted and logged."
            st.rerun()
        labels = {c["id"]: f'{c["name"]}, {c["set"]} ({c["id"]})' for c in matches[1:] + index.cards}
        labels.pop(matches[0]["id"], None)
        choice = st.selectbox("Or choose the right card", ["Not in the list", *labels],
                              format_func=lambda i: labels.get(i, i), index=None,
                              placeholder="Type a name to search")
        if st.button("Submit correction", disabled=choice is None):
            storage.log_decision(pid, None if choice == "Not in the list" else choice, accepted=False)
            st.session_state.done = "Correction logged."
            st.rerun()

st.divider()
st.caption("Card data: PokemonCards dataset by TheFusion21 on Hugging Face (CC BY-NC 4.0). Images from pokemontcg.io. "
           "Card artwork belongs to its owners. Non-commercial demo, not affiliated with The Pokémon Company.")
