# Streamlit front end.  Run: streamlit run app/ui.py
import os
import time
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components

API = os.getenv("API_URL", "http://localhost:8000")
PUBLIC = os.getenv("PUBLIC_BASE_URL", API)
EXAMPLES = Path(__file__).parent / "examples"
EXAMPLE_NAMES = {"landing_page.png": "Landing page", "cv_timeline.png": "CV / timeline", "article.png": "Article"}

# what each scorer measurement means, in plain words
FEATURE_LABEL = {
    "siglip_sim": "Overall look",
    "ssim": "Pixel structure",
    "aspect_diff": "Page length",
    "row_corr": "Sections at the same heights",
    "col_corr": "Columns line up",
    "grid_corr": "Blocks in the same places",
}
# longer description of each measurement (for the details table)
FEATURE_HELP = {
    "siglip_sim": "overall visual similarity (SigLIP)",
    "ssim": "pixel-level structural similarity",
    "aspect_diff": "difference in page length (lower is better)",
    "row_corr": "sections sit at the same heights",
    "col_corr": "columns line up left to right",
    "grid_corr": "layout blocks line up across the page",
}
STOP_TEXT = {
    "timeout": "Time limit reached before a version passed.",
    "max_rounds": "All attempts used before a version passed.",
    "no_improvement": "Stopped because the last attempt did not get closer to your sketch.",
}

st.set_page_config(page_title="SketchOps", page_icon="✏️", layout="wide")
ss = st.session_state


def api_get(path, **kw):
    return requests.get(f"{API}{path}", timeout=kw.pop("timeout", 30), **kw)


def start_build():
    r = requests.post(f"{API}/builds", files={"file": (ss.sketch_name, ss.sketch)}, timeout=60)
    r.raise_for_status()
    ss.job_id, ss.started, ss.result = r.json()["job_id"], time.time(), None


@st.cache_data
def thumb(path, w=300, h=210):
    """Top of the sketch, cropped to the same size for every example (sketches have very different heights)."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    im = im.resize((w, round(im.height * w / im.width)))
    canvas = Image.new("RGB", (w, h), "white")
    canvas.paste(im.crop((0, 0, w, min(h, im.height))), (0, 0))
    return canvas


def pct(score):
    return f"{score:.0%}"


DECISION_TEXT = {
    "retry": "↻ Below the pass mark, fixing it",
    "accepted": "✔ Passed, accepted",
    "timeout": "⏱ Time limit reached, stopped",
    "max_rounds": "■ All attempts used, stopped",
    "no_improvement": "■ Did not get closer, stopped",
}


def round_shot(job_id, n):
    """One attempt's screenshot, fetched once and kept (the live view redraws every 2 s)."""
    cache = ss.setdefault("round_shots", {})
    if (job_id, n) not in cache:
        r = api_get(f"/builds/{job_id}/rounds/{n}/screenshot")
        if r.status_code != 200:
            return None
        cache[(job_id, n)] = r.content
    return cache[(job_id, n)]


def timeline(j, thr, finished):
    """One card per attempt: screenshot, score and what the agent decided next."""
    attempts = j.get("attempts") or []
    if not attempts:
        return
    st.markdown("**How the agent got there**" if finished else "**Attempts so far**")
    best = j.get("best_round") if finished else None
    for row in range(0, len(attempts), 4):
        cols = st.columns(4)
        for col, a in zip(cols, attempts[row:row + 4]):
            with col.container(border=True):
                star = " ⭐ best" if best == a["round"] else ""
                st.markdown(f"**Attempt {a['round']}**{star}")
                img = round_shot(ss.job_id, a["round"]) if a.get("has_screenshot") else None
                if img:
                    st.image(img, use_container_width=True)
                mark = "✅" if a["score"] >= thr else "❌"
                st.markdown(f"{mark} **{pct(a['score'])}** match (needs {pct(thr)})")
                st.caption(DECISION_TEXT.get(a["decision"], a["decision"]))
                note = f"AI model: {a.get('model') or '?'}"
                if a.get("skipped_models"):
                    note += " (skipped: " + ", ".join(a["skipped_models"]) + ")"
                st.caption(note)


# ---------- sidebar: what the system is doing ----------
with st.sidebar:
    st.subheader("System status")
    try:
        s = api_get("/status", timeout=5).json()
        st.write(f"**Scorer model:** version {s['model_version']} (@champion)" if s["model_version"]
                 else "**Scorer model:** loads with the first build")
        d = s["drift"]
        if not d["enabled"]:
            st.caption("Drift monitor: off")
        elif d["detected"]:
            st.error("Drift detected: recent sketches look different from the training data.")
        elif d["samples"] < d["needed"]:
            st.info(f"Drift monitor: collecting ({d['samples']}/{d['needed']} sketches)")
        else:
            st.success("Drift monitor: inputs look like the training data")
        b = s["builds"]
        st.caption(f"Builds this session: {b.get('done', 0)} passed · {b.get('failed', 0)} below the mark"
                   f" · {b.get('running', 0) + b.get('queued', 0)} running")
    except Exception:
        st.warning(f"API not reachable at {API}")
    st.caption("Examples are from the Sketch2Code dataset (ODC-By).")

# ---------- input ----------
st.title("SketchOps: sketch → live website")
st.caption("Draw a website on paper, take a photo, and get a live page. An AI agent builds it, a trained "
           "scorer checks it against your sketch, and the agent fixes it until it matches.")

up = st.file_uploader("Your sketch photo", type=["png", "jpg", "jpeg", "webp"])
if up is not None and ss.get("sketch_name") != up.name:
    ss.sketch, ss.sketch_name, ss.job_id, ss.result = up.getvalue(), up.name, None, None

st.write("Or try an example:")
cols = st.columns(len(EXAMPLE_NAMES))
for col, (file, title) in zip(cols, EXAMPLE_NAMES.items()):
    col.image(thumb(EXAMPLES / file), use_container_width=True)
    if col.button(title, key=f"ex_{file}", use_container_width=True):
        ss.sketch, ss.sketch_name, ss.job_id, ss.result = (EXAMPLES / file).read_bytes(), file, None, None

if ss.get("sketch"):
    pv, act = st.columns([1, 2])
    pv.image(ss.sketch, caption=f"Sketch: {ss.sketch_name}", use_container_width=True)
    with act:
        busy = bool(ss.get("job_id")) and not ss.get("result")
        if st.button("Build my page", type="primary", disabled=busy):
            start_build()
            st.rerun()
        st.caption("A build usually takes 1–3 minutes (longer when the free AI models are busy).")

# ---------- live progress ----------
if ss.get("job_id") and not ss.get("result"):
    box = st.empty()
    while True:
        try:
            j = api_get(f"/builds/{ss.job_id}").json()
        except Exception as e:
            box.error(f"Lost contact with the API: {e}")
            break
        elapsed = int(time.time() - ss.started)
        with box.container():
            st.info(f"**{j.get('activity', 'Queued')}**  ·  {elapsed // 60}m {elapsed % 60:02d}s")
            if j.get("scores"):
                st.write("Scores so far: " + "  →  ".join(pct(x) for x in j["scores"]) + "  (pass mark 75%)")
            timeline(j, float(j.get("threshold") or 0.75), finished=False)
        if j.get("status") in ("done", "failed"):
            ss.result = j
            st.rerun()  # redraw everything, sidebar included, with the finished result
        time.sleep(2)

# ---------- result ----------
j = ss.get("result")
if j:
    score, thr = float(j.get("score") or 0), float(j.get("threshold") or 0.75)
    secs = int(float(j.get("latency_s") or 0))
    took = f"{secs // 60}m {secs % 60:02d}s"
    n = j.get("rounds") or 0
    if j["status"] == "done":
        st.success(f"Your page is ready: **{pct(score)} match** with your sketch after {n} attempt(s), in {took}"
                   f" (AI model: {j.get('model_used') or '?'}).")
    elif j.get("error"):
        st.error(f"Something went wrong: {j['error']}")
    else:
        reason = STOP_TEXT.get(j.get("stop_reason"), "The agent stopped before a version passed.")
        st.warning(f"{reason} Here is the closest version: **{pct(score)} match** (needs {pct(thr)}), "
                   f"after {n} attempt(s), in {took}.")

    a, b, c = st.columns([1, 1, 2])
    a.metric("Match with your sketch", pct(score), f"{score - thr:+.0%} vs {pct(thr)}")
    b.metric("Attempts", n)
    if j.get("scores"):
        df = pd.DataFrame({"attempt": range(1, len(j["scores"]) + 1), "match": j["scores"]})
        line = alt.Chart(df).mark_line(point=True).encode(
            x=alt.X("attempt:O", title="Attempt"), y=alt.Y("match:Q", title="Match", scale=alt.Scale(domain=[0, 1]),
                                                           axis=alt.Axis(format="%")))
        rule = alt.Chart(pd.DataFrame({"y": [thr]})).mark_rule(strokeDash=[4, 4], color="gray").encode(y="y:Q")
        c.altair_chart((line + rule).properties(height=170, title="Match per attempt (dashed = pass mark)"),
                       use_container_width=True)

    if st.button("Try again"):
        start_build()
        st.rerun()

    timeline(j, thr, finished=True)

    # sketch next to the screenshot of the best version
    left, right = st.columns(2)
    left.image(ss.sketch, caption="Your sketch", use_container_width=True)
    shot = api_get(f"/builds/{ss.job_id}/screenshot")
    if shot.status_code == 200:
        right.image(shot.content, caption=f"Built page (round {j.get('best_round', '?')})", use_container_width=True)

    # why this score
    ex = j.get("explanation") or {}
    st.subheader("Why this score?")
    if ex.get("contributions"):
        df = pd.DataFrame(ex["contributions"])
        df["measurement"] = df["feature"].map(FEATURE_LABEL).fillna(df["feature"])
        df["what it measures"] = df["feature"].map(FEATURE_HELP)
        df["direction"] = df["shap"].apply(lambda v: "towards pass" if v > 0 else "towards fail")
        df = df.reindex(df["shap"].abs().sort_values(ascending=False).index)
        helps, hurts = df[df["shap"] > 0], df[df["shap"] < 0]
        parts = []
        if len(helps):
            parts.append(f"Helped most: **{helps.iloc[0]['measurement'].lower()}**")
        if len(hurts):
            parts.append(f"held back most by: **{hurts.iloc[0]['measurement'].lower()}**")
        st.write(f"Model version {ex.get('model_version', '?')} gave this page a pass probability of "
                 f"{pct(ex['probability'])}. " + ", ".join(parts) + ".")
        chart = alt.Chart(df).mark_bar().encode(
            x=alt.X("shap:Q", title="← pushes towards fail     |     pushes towards pass →"),
            y=alt.Y("measurement:N", sort=list(df["measurement"]), title=None, axis=alt.Axis(labelLimit=260)),
            color=alt.Color("direction:N", scale=alt.Scale(domain=["towards pass", "towards fail"],
                                                           range=["#2e9d5b", "#d1495b"]), legend=None),
            tooltip=["measurement", alt.Tooltip("value:Q", format=".3f"), alt.Tooltip("shap:Q", format="+.3f")])
        st.altair_chart(chart.properties(height=230), use_container_width=True)
        with st.expander("Details (SHAP values)"):
            st.caption("SHAP values show how much each measurement moved the scorer's decision. Positive = towards "
                       "pass, negative = towards fail. 'value' is the raw measurement for this page.")
            st.dataframe(df[["measurement", "feature", "what it measures", "value", "shap", "direction"]],
                         hide_index=True)
    elif ex.get("error"):
        st.info(f"Explanation unavailable: {ex['error']}")
    else:
        st.info("No explanation for this run (the trained scorer is switched off, e.g. in mock mode).")

    # the page itself
    if "url" in j:
        st.subheader("Your page")
        html = api_get(f"/apps/{ss.job_id}").text
        l, m, r = st.columns(3)
        l.link_button("Open full page ↗", j["url"], use_container_width=True)
        m.download_button("Download HTML", html, file_name="sketchops_page.html", mime="text/html",
                          use_container_width=True)
        r.image(api_get(f"/builds/{ss.job_id}/qr").content, caption="Scan to open on your phone", width=180)
        st.code(j["url"])
        components.html(html, height=900, scrolling=True)
