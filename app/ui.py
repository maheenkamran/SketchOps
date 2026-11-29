import os
import time

import requests
import streamlit as st
import streamlit.components.v1 as components

API = os.getenv("API_URL", "http://localhost:8000")
PUBLIC = os.getenv("PUBLIC_BASE_URL", API)

st.set_page_config(page_title="SketchOps", page_icon="✏️", layout="wide")
st.title("✏️ SketchOps: sketch → live app")
st.caption("Upload a photo of a hand-drawn app screen. An AI agent builds it, checks it against your sketch, and fixes itself.")

up = st.file_uploader("Sketch photo", type=["png", "jpg", "jpeg", "webp"])
if up and st.button("Build my app", type="primary"):
    st.image(up, caption="Your sketch", width=300)
    job = requests.post(f"{API}/builds", files={"file": (up.name, up.getvalue())}, timeout=60).json()["job_id"]
    box = st.empty()
    while True:
        j = requests.get(f"{API}/builds/{job}", timeout=30).json()
        box.info(f"Status: **{j['status']}**  ·  rounds: {j.get('rounds', '-')}  ·  score: {j.get('score', '-')}")
        if j["status"] in ("done", "failed"):
            break
        time.sleep(2)

    if j["status"] == "done":
        st.success(f"Built in {j['latency_s']}s · {j['rounds']} round(s) · score {j['score']:.2f} · model {j['model_used']}")
    else:
        st.warning(f"Best attempt scored {j.get('score', 0):.2f} (below threshold). Stop reason: {j.get('stop_reason') or j.get('error')}")

    if "url" in j:
        c1, c2 = st.columns([2, 1])
        with c1:
            html = requests.get(f"{API}/apps/{job}", timeout=30).text
            components.html(html, height=700, scrolling=True)
        with c2:
            st.image(f"{API}/builds/{job}/qr", caption="Scan to open on your phone")
            st.code(j["url"])
