# Streamlit front end.  Run: streamlit run app/ui.py
import base64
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


# ---------- top bar: what the system is doing ----------
TOPBAR_CSS = """<style>
.topbar {display: flex; flex-wrap: wrap; align-items: center; gap: 10px; padding: 10px 14px; margin-bottom: 8px;
    border: 1px solid rgba(231,111,81,.35); border-left: 5px solid #e76f51; border-radius: 12px; font-size: 14px;
    background: linear-gradient(90deg, rgba(231,111,81,.12), rgba(233,196,106,.06), rgba(42,157,143,.08));}
.topbar .label {font-weight: 700; margin-right: 4px; color: #f4a261;}
.pill {padding: 4px 12px; border-radius: 999px; background: rgba(128,128,128,.18); white-space: nowrap;}
.pill.ok {background: rgba(138,177,125,.28);} .pill.info {background: rgba(42,157,143,.28);}
.pill.bad {background: rgba(231,111,81,.38);}
.topbar .credit {margin-left: auto; opacity: .6; font-size: 12px;}
</style>"""


def pill(text, kind="", tip=""):
    return f'<span class="pill {kind}" title="{tip}">{text}</span>'


def top_bar():
    """Scorer version, drift monitor and builds in one line (this used to be the sidebar)."""
    items = ['<span class="label">System status</span>']
    try:
        s = api_get("/status", timeout=5).json()
        items.append(pill(f"Scorer model: version {s['model_version']} (@champion)" if s["model_version"]
                          else "Scorer model: loads with the first build"))
        d = s["drift"]
        if not d["enabled"]:
            items.append(pill("Drift monitor: off"))
        elif d["detected"]:
            items.append(pill("⚠ Drift detected", "bad", "Recent sketches look different from the training data."))
        elif d["samples"] < d["needed"]:
            items.append(pill(f"Drift monitor: collecting ({d['samples']}/{d['needed']} sketches)", "info"))
        else:
            items.append(pill("Drift monitor: inputs look like the training data", "ok"))
        b = s["builds"]
        items.append(pill(f"Builds this session: {b.get('done', 0)} passed · {b.get('failed', 0)} below the mark"
                          f" · {b.get('running', 0) + b.get('queued', 0)} running"))
    except Exception:
        items.append(pill(f"API not reachable at {API}", "bad"))
    items.append('<span class="credit">Examples are from the Sketch2Code dataset (ODC-By).</span>')
    st.markdown(TOPBAR_CSS + '<div class="topbar">' + "".join(items) + "</div>", unsafe_allow_html=True)


top_bar()

# ---------- input: examples + upload, then sketch -> page ----------
SKELETON_CSS = """<style>
/* painter's palette: terracotta = drawing, saffron = photo, sea teal -> sage = the live page */
:root {--draw: #e76f51; --photo: #e9c46a; --live: #2a9d8f; --live2: #8ab17d; --warm: #f4a261;}
.hero {font-size: 3rem; font-weight: 800; margin: .2em 0 .1em; line-height: 1.15;}
.hero .draw {color: var(--draw);} .hero .photo {color: var(--photo);}
.hero .live {background: linear-gradient(90deg, var(--live), var(--live2)); -webkit-background-clip: text;
    background-clip: text; color: transparent;}
.hero .to {opacity: .45; font-weight: 400;}
[data-testid="stHeading"] h3 {border-left: 4px solid var(--draw); padding-left: 10px;}
[data-testid="stBaseButton-primary"] {background: linear-gradient(90deg, var(--draw), var(--warm));
    border: none; font-weight: 700;}
[data-testid="stBaseButton-primary"]:hover {filter: brightness(1.12); border: none;}
[data-testid="stBaseButton-secondary"]:hover {border-color: var(--photo); color: var(--photo);}
[data-testid="stFileUploaderDropzone"] {min-height: 270px; flex-direction: column; justify-content: flex-end; align-items: stretch;
    border: 2px dashed var(--photo); border-radius: 12px; position: relative; background: rgba(233,196,106,.07);}
[data-testid="stFileUploaderDropzone"] > span {order: 2; width: 100%;}
[data-testid="stFileUploaderDropzone"] > span button {width: 100%;}
[data-testid="stFileUploaderDropzoneInstructions"] {order: 1; text-align: center; margin-bottom: 8px; font-size: 12px;}
[data-testid="stFileUploaderDropzone"]::before {content: "\\2191"; font-size: 56px; line-height: 1; color: var(--photo);
    position: absolute; top: 28px; left: 50%; transform: translateX(-50%);}
.sk-page {border: 2px dashed rgba(42,157,143,.6); border-radius: 12px; padding: 18px; height: 600px;
    box-sizing: border-box; display: flex; flex-direction: column; gap: 14px;}
.frame {height: 600px; box-sizing: border-box; overflow-y: auto; border-radius: 12px; background: #fff;
    border: 3px solid var(--live); box-shadow: 0 6px 24px rgba(42,157,143,.28);}
.frame.sketch {border-color: var(--draw); box-shadow: 0 6px 24px rgba(231,111,81,.25);}
.frame img {width: 100%; display: block;}
/* dot-matrix reveal: the page appears through a grid of dots that grow until they merge,
   while a solid wave sweeps from the sketch side (left) to the right */
@property --dot {syntax: "<length>"; inherits: false; initial-value: 0px;}
.frame img.reveal {
    -webkit-mask-image: radial-gradient(circle, #000 var(--dot), transparent calc(var(--dot) + .5px)),
                        linear-gradient(90deg, #000 40%, transparent 60%);
            mask-image: radial-gradient(circle, #000 var(--dot), transparent calc(var(--dot) + .5px)),
                        linear-gradient(90deg, #000 40%, transparent 60%);
    -webkit-mask-size: 14px 14px, 250% 100%;      mask-size: 14px 14px, 250% 100%;
    -webkit-mask-repeat: repeat, no-repeat;        mask-repeat: repeat, no-repeat;
    -webkit-mask-composite: source-over;           mask-composite: add;
    animation: dot-reveal 2.2s cubic-bezier(.3,.7,.4,1) forwards;}
@keyframes dot-reveal {
    0%   {--dot: 0px;  -webkit-mask-position: 0 0, 100% 0; mask-position: 0 0, 100% 0;}
    55%  {--dot: 6px;}
    100% {--dot: 11px; -webkit-mask-position: 0 0, 0% 0;   mask-position: 0 0, 0% 0;}}
.frame-note {text-align: center; opacity: .7; margin-top: 6px;}
.sk-row {display: flex; gap: 14px;}
.sk {background: rgba(42,157,143,.18); border-radius: 8px;}
.sk-live .sk {background: linear-gradient(90deg, rgba(42,157,143,.14) 25%, rgba(138,177,125,.45) 50%,
    rgba(42,157,143,.14) 75%); background-size: 200% 100%; animation: sk-shine 1.4s infinite linear;}
@keyframes sk-shine {from {background-position: 200% 0} to {background-position: -200% 0}}
.sk-arrow {font-size: 56px; font-weight: 700; text-align: center; padding-top: 260px;
    background: linear-gradient(90deg, var(--draw), var(--photo), var(--live)); -webkit-background-clip: text;
    background-clip: text; color: transparent;}
</style>"""


def skeleton(live: bool, note: str):
    """Grey outline of a page: what the built page will replace (shimmers while the agent works)."""
    return f"""<div class="sk-page {'sk-live' if live else ''}">
  <div class="sk-row"><div class="sk" style="width:30%;height:48px"></div>
                      <div class="sk" style="width:30%;height:48px;margin-left:auto"></div></div>
  <div class="sk" style="height:120px"></div>
  <div class="sk" style="width:85%;height:14px"></div>
  <div class="sk" style="width:65%;height:14px"></div>
  <div class="sk" style="width:75%;height:14px"></div>
</div><p class="frame-note">{note}</p>"""


def framed(img: bytes, note: str, kind: str = "page", reveal: bool = False):
    """An image in a fixed-height box (scroll inside it for the rest), so the sketch and the page line up
    side by side however long each one is."""
    fmt = "jpeg" if img[:3] == b"\xff\xd8\xff" else "webp" if img[8:12] == b"WEBP" else "png"
    src = f"data:image/{fmt};base64,{base64.b64encode(img).decode()}"
    cls = ' class="reveal"' if reveal else ""
    return f'<div class="frame {kind}"><img{cls} src="{src}"></div><p class="frame-note">{note}</p>'


def first_time(round_no) -> bool:
    """True the first time a page is shown, so the dot reveal plays once and not again on every redraw."""
    seen = ss.setdefault("revealed", set())
    key = (ss.get("job_id"), round_no)
    if key in seen:
        return False
    seen.add(key)
    return True


st.markdown(SKELETON_CSS, unsafe_allow_html=True)
st.markdown('<h1 class="hero"><span class="draw">Draw</span> <span class="to">→</span> '
            '<span class="photo">Photo</span> <span class="to">→</span> <span class="live">Live</span></h1>',
            unsafe_allow_html=True)
st.caption("Draw a website on paper, take a photo, and get a live page. An AI agent builds it, a trained "
           "scorer checks it against your sketch, and the agent fixes it until it matches.")

busy = bool(ss.get("job_id")) and not ss.get("result")
ex_side, up_side = st.columns([3, 1.3], gap="large")
with ex_side:
    st.caption("e.g. try an example")
    cols = st.columns(len(EXAMPLE_NAMES))
    for col, (file, title) in zip(cols, EXAMPLE_NAMES.items()):
        col.image(thumb(EXAMPLES / file), use_container_width=True)
        if col.button(title, key=f"ex_{file}", use_container_width=True):
            ss.sketch, ss.sketch_name, ss.job_id, ss.result = (EXAMPLES / file).read_bytes(), file, None, None
            busy = False
    _, mid, _ = st.columns([1, 1, 1])
    if mid.button("Build", type="primary", use_container_width=True, disabled=busy or not ss.get("sketch")):
        start_build()
        st.rerun()
    st.caption("A build usually takes 1–3 minutes (longer when the free AI models are busy).")
with up_side:
    up = st.file_uploader("Upload", type=["png", "jpg", "jpeg", "webp"])
    if up is not None and ss.get("sketch_name") != up.name:
        ss.sketch, ss.sketch_name, ss.job_id, ss.result = up.getvalue(), up.name, None, None
        st.rerun()  # so the Build button and the sketch below update at once

st.subheader("Your sketch")
sk_side, arrow, page_side = st.columns([5, 1, 5])
if ss.get("sketch"):
    sk_side.markdown(framed(ss.sketch, ss.sketch_name, "sketch"), unsafe_allow_html=True)
else:
    sk_side.markdown(skeleton(False, "Pick an example or upload a photo"), unsafe_allow_html=True)
arrow.markdown('<div class="sk-arrow">→</div>', unsafe_allow_html=True)
preview = page_side.empty()  # skeleton -> latest attempt while building -> best page when done
if ss.get("result") and ss.result.get("attempts"):
    best = ss.result.get("best_round") or ss.result["attempts"][-1]["round"]
    img = round_shot(ss.job_id, best)
    if img:
        preview.markdown(framed(img, f"Your page (attempt {best})", reveal=first_time(best)),
                         unsafe_allow_html=True)
elif busy:
    preview.markdown(skeleton(True, "Building your page…"), unsafe_allow_html=True)
else:
    preview.markdown(skeleton(False, "Your page will appear here"), unsafe_allow_html=True)

# ---------- live progress ----------
if ss.get("job_id") and not ss.get("result"):
    box, shown = st.empty(), None  # shown = the attempt currently in the preview next to the sketch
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
        done_rounds = [a["round"] for a in j.get("attempts") or [] if a.get("has_screenshot")]
        if done_rounds and done_rounds[-1] != shown:  # a new attempt: it replaces the skeleton
            img = round_shot(ss.job_id, done_rounds[-1])
            if img:
                preview.markdown(framed(img, f"Latest attempt ({done_rounds[-1]}), still working…",
                                        reveal=first_time(done_rounds[-1])), unsafe_allow_html=True)
                shown = done_rounds[-1]
        if j.get("status") in ("done", "failed"):
            ss.result = j
            st.rerun()  # redraw everything, top bar included, with the finished result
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
        line = alt.Chart(df).mark_line(point=True, color="#2a9d8f").encode(
            x=alt.X("attempt:O", title="Attempt"), y=alt.Y("match:Q", title="Match", scale=alt.Scale(domain=[0, 1]),
                                                           axis=alt.Axis(format="%")))
        rule = alt.Chart(pd.DataFrame({"y": [thr]})).mark_rule(strokeDash=[4, 4], color="#e9c46a").encode(y="y:Q")
        c.altair_chart((line + rule).properties(height=170, title="Match per attempt (dashed = pass mark)"),
                       use_container_width=True)

    if st.button("Try again"):
        start_build()
        st.rerun()

    timeline(j, thr, finished=True)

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
                                                           range=["#8ab17d", "#e76f51"]), legend=None),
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
