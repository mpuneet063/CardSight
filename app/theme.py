"""Card-table look for the app: colours, fonts and the dealt hand. No app logic here."""
from html import escape

import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Limelight&family=Barlow:wght@400;500;600;700&display=swap');

.stApp {
  background:
    repeating-linear-gradient(45deg, rgba(255,255,255,.012) 0 2px, transparent 2px 5px),
    radial-gradient(ellipse 90% 70% at 50% 25%, #14543F 0%, #0B3327 48%, #061A14 100%);
  background-attachment: fixed;
}
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1180px; padding-top: 3.2rem; }
.stApp p, .stApp label, .stApp button, .stApp input { font-family: 'Barlow', sans-serif; }

.cs-title { text-align: center; margin-bottom: 1.6rem; }
.cs-title .name {
  font-family: 'Limelight', Georgia, serif; font-size: clamp(2.6rem, 7vw, 4.4rem); line-height: 1.05;
  color: #F0CB6B; text-shadow: 0 2px 0 #7A5716, 0 0 34px rgba(240,203,107,.35);
}
.cs-title .suits { color: #E3B854; letter-spacing: .9em; padding-left: .9em; font-size: 1rem; }
.cs-title .suits b { color: #E5604F; font-weight: 400; }
.cs-title .lead { font-family: 'Barlow', sans-serif; font-size: 1.12rem; color: #F6EFDC; margin-top: .5rem; }
.cs-title .meta { font-family: 'Barlow', sans-serif; font-size: .9rem; color: #B9CBBF; margin-top: .25rem; }

h2, h3 { font-family: 'Limelight', Georgia, serif !important; color: #F0CB6B !important; font-weight: 400 !important; }

/* the suggestion */
.cs-win { display: flex; gap: 1.6rem; align-items: center; padding: 1.3rem; border-radius: 18px;
  border: 2px solid #C99A35; margin-bottom: 1.1rem; background: rgba(4,20,15,.55); box-shadow: inset 0 0 0 5px rgba(4,20,15,.6), inset 0 0 0 6px rgba(201,154,53,.35); }
.cs-win img { width: 190px; max-width: 38%; border-radius: 10px;
  box-shadow: 0 0 0 2px #F0CB6B, 0 0 34px rgba(240,203,107,.45), 0 14px 26px rgba(0,0,0,.5); animation: deal .5s ease-out both; }
.cs-win .who { font-family: 'Limelight', Georgia, serif; font-size: clamp(1.5rem, 3.4vw, 2.3rem); line-height: 1.12; color: #FFF6DD; }
.cs-win .set { font-family: 'Barlow', sans-serif; font-size: 1.1rem; color: #D9E3DA; margin: .3rem 0 1rem; }
.cs-win .note { font-family: 'Barlow', sans-serif; font-size: .88rem; color: #B9CBBF; margin-top: .7rem; }
.stamp { display: inline-block; transform: rotate(-7deg); padding: .35em .7em; border: 4px double #E5604F; border-radius: 8px;
  font-family: 'Limelight', Georgia, serif; font-size: 1.7rem; text-transform: uppercase; color: #E5604F; }
.chip { display: inline-flex; align-items: center; justify-content: center; border-radius: 50%;
  font-family: 'Barlow', sans-serif; font-weight: 700; color: #FFF6DD; background: #B3392B;
  border: .32em dashed #FFF6DD; box-shadow: 0 0 0 .14em #B3392B, 0 5px 10px rgba(0,0,0,.45); }
.chip.big { width: 5.1rem; height: 5.1rem; font-size: 1.35rem; }

/* the other four */
.cs-hand { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin: 1.1rem 0 .6rem; }
.cs-hand figure { margin: 0; text-align: center; animation: deal .5s ease-out both; }
.cs-hand img { width: 100%; border-radius: 8px; box-shadow: 0 8px 16px rgba(0,0,0,.45); transition: transform .18s; }
.cs-hand img:hover { transform: translateY(-8px); }
.cs-hand figcaption { font-family: 'Barlow', sans-serif; font-size: .88rem; line-height: 1.3; color: #D9E3DA; margin-top: .5rem; }
.cs-hand figcaption b { color: #FFF6DD; } .cs-hand figcaption i { color: #F0CB6B; font-style: normal; font-weight: 600; }
@keyframes deal { from { opacity: 0; transform: translate(60px,-70px) rotate(14deg); } to { opacity: 1; transform: none; } }
@media (prefers-reduced-motion: reduce) { .cs-win img, .cs-hand figure { animation: none; } .cs-hand img { transition: none; } }
@media (max-width: 640px) { .cs-hand { grid-template-columns: repeat(2, 1fr); } .cs-win { gap: 1rem; } .chip.big { width: 4.2rem; height: 4.2rem; font-size: 1.1rem; } }

.cs-empty { border: 2px dashed rgba(227,184,84,.55); border-radius: 18px; padding: 4.5rem 1.5rem; text-align: center;
  font-family: 'Barlow', sans-serif; color: #D9E3DA; font-size: 1.1rem; }
.cs-empty b { display: block; font-family: 'Limelight', Georgia, serif; font-weight: 400; font-size: 1.7rem; color: #F0CB6B; margin-bottom: .3rem; }

/* Streamlit's own parts */
.stButton button, .stDownloadButton button { border-radius: 999px; border: 2px solid #C99A35; background: rgba(4,20,15,.5);
  color: #F6EFDC; font-weight: 600; padding: .5rem 1.4rem; }
.stButton button:hover, .stDownloadButton button:hover { border-color: #F0CB6B; color: #F0CB6B; }
.stButton button[kind="primary"] { background: linear-gradient(#F3D27A, #D2A03A); border-color: #F7E2A5; box-shadow: 0 4px 0 #7A5716; }
.stButton button[kind="primary"], .stButton button[kind="primary"] p { color: #2A1C02; font-weight: 700; }
.stButton button[kind="primary"]:hover { filter: brightness(1.07); }
.stButton button[kind="primary"]:active { transform: translateY(3px); box-shadow: 0 1px 0 #7A5716; }
.stButton button:focus-visible { outline: 3px solid #FFF6DD; outline-offset: 2px; }
[data-testid="stFileUploaderDropzone"] { background: rgba(4,20,15,.5); border: 2px dashed rgba(227,184,84,.55); border-radius: 14px; }
[data-testid="stMetric"] { background: rgba(4,20,15,.5); border: 1px solid #C99A35; border-radius: 14px; padding: 1rem 1.2rem; }
[data-testid="stMetricValue"] { color: #F0CB6B; }
[data-testid="stImage"] img { border-radius: 10px; }
[data-testid="stCaptionContainer"], [data-testid="stImageCaption"], [data-testid="stImageCaption"] * { opacity: 1; color: #B9CBBF; }
</style>
"""


def _html(text: str):
    # one line: blank lines or indents would make Markdown treat the HTML as text
    st.markdown("".join(line.strip() for line in text.splitlines()), unsafe_allow_html=True)


def apply():
    st.markdown(CSS.replace("\n\n", "\n"), unsafe_allow_html=True)
    st.sidebar.page_link("streamlit_app.py", label="Home")
    st.sidebar.page_link("pages/monitoring.py", label="Admin")

def title(name: str, lead: str, meta: str):
    _html(f"""<div class="cs-title"><div class="suits" aria-hidden="true">♠<b>♥</b>♣<b>♦</b></div>
        <div class="name" role="heading" aria-level="1">{escape(name)}</div>
        <div class="lead">{escape(lead)}</div><div class="meta">{escape(meta)}</div></div>""")


def empty_table():
    _html("""<div class="cs-empty"><b>The table is open</b>Upload a card or try a sample to see its closest matches.</div>""")


def suggestion(m: dict, latency_ms: float):
    _html(f"""<div class="cs-win"><img src="{escape(m['image_url'])}" alt="{escape(m['name'])} card">
        <div><div class="who">{escape(m['name'])}</div><div class="set">{escape(m['set'])}</div>
        <span class="stamp">{m['score']:.0%} match</span></div></div>""")


def other_matches(matches: list[dict]):
    cards = "".join(
        f"""<figure style="animation-delay:{0.12 * (i + 1):.2f}s"><img src="{escape(m['image_url'])}" alt="{escape(m['name'])} card">
        <figcaption><b>{escape(m['name'])}</b><br>{escape(m['set'])}<br><i>{m['score']:.0%}</i></figcaption></figure>"""
        for i, m in enumerate(matches))
    _html(f'<div class="cs-hand">{cards}</div>')
