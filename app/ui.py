# Streamlit front end.  Run: streamlit run app/ui.py
import os
import time

import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

API = os.getenv("API_URL", "http://localhost:8000")
PUBLIC = os.getenv("PUBLIC_BASE_URL", API)

FEATURE_HELP = {
    "siglip_sim": "overall visual similarity (SigLIP)",
    "ssim": "pixel-level structural similarity",
    "aspect_diff": "difference in page length (lower is better)",
    "row_corr": "sections sit at the same heights",
    "col_corr": "columns line up left to right",
    "grid_corr": "layout blocks line up across the page",
}

st.set_page_config(page_title="SketchOps", page_icon="✏️", layout="wide")
st.title("SketchOps: sketch → live app")
st.caption("Upload a photo of a hand-drawn app screen. An AI agent builds it, checks it against your sketch, and fixes itself.")

up = st.file_uploader("Sketch photo", type=["png", "jpg", "jpeg", "webp"])
if up and st.button("Build my app", type="primary"):
    job = requests.post(f"{API}/builds", files={"file": (up.name, up.getvalue())}, timeout=60).json()["job_id"]
    box = st.empty()
    while True:
        j = requests.get(f"{API}/builds/{job}", timeout=30).json()
        box.info(f"Status: **{j['status']}**  ·  rounds: {j.get('rounds', '-')}  ·  score: {j.get('score', '-')}")
        if j["status"] in ("done", "failed"):
            break
        time.sleep(2)
    box.empty()

    score, thr = float(j.get("score", 0)), float(j.get("threshold", 0.75))
    if j["status"] == "done":
        st.success(f"Built in {j['latency_s']}s · {j['rounds']} round(s) · model {j['model_used']}")
    else:
        st.warning(f"Best attempt is below the threshold. Stop reason: {j.get('stop_reason') or j.get('error')}")

    c1, c2, c3 = st.columns(3)
    c1.metric("Score", f"{score:.2f}", f"{score - thr:+.2f} vs pass mark {thr:.2f}")
    c2.metric("Rounds used", j.get("rounds", "-"))
    ex = j.get("explanation") or {}
    if "probability" in ex:
        c3.metric("Scorer confidence (pass)", f"{ex['probability']:.0%}", f"model v{ex['model_version']}")
    st.progress(min(max(score, 0.0), 1.0), text=f"score {score:.2f}  (pass mark {thr:.2f})")

    left, mid, right = st.columns(3)
    left.image(up, caption="Your sketch")
    shot = requests.get(f"{API}/builds/{job}/screenshot", timeout=30)
    if shot.status_code == 200:
        mid.image(shot.content, caption=f"Built page (round {j.get('best_round', '?')})")
    if j.get("scores"):
        right.caption("Score per round")
        right.line_chart(pd.DataFrame({"score": j["scores"], "pass mark": [thr] * len(j["scores"])},
                                      index=range(1, len(j["scores"]) + 1)))

    st.subheader("Why this score?")
    if ex.get("contributions"):
        df = pd.DataFrame(ex["contributions"])
        df["what it measures"] = df["feature"].map(FEATURE_HELP)
        df["effect"] = df["shap"].apply(lambda v: "towards PASS" if v > 0 else "towards FAIL")
        df = df.sort_values("shap")
        st.bar_chart(df.set_index("feature")["shap"], horizontal=True)
        st.caption("SHAP values: how much each measurement pushed the scorer towards PASS (positive) or FAIL (negative).")
        st.dataframe(df[["feature", "what it measures", "value", "shap", "effect"]], hide_index=True)
    elif ex.get("error"):
        st.info(f"Explanation unavailable: {ex['error']}")
    else:
        st.info("No explanation for this run (the trained scorer is switched off, e.g. mock mode).")

    if "url" in j:
        st.subheader("Your app")
        a, b = st.columns([2, 1])
        with a:
            components.html(requests.get(f"{API}/apps/{job}", timeout=30).text, height=700, scrolling=True)
        with b:
            qr = requests.get(f"{API}/builds/{job}/qr", timeout=30)
            st.image(qr.content, caption="Scan to open on your phone")
            st.code(j["url"])