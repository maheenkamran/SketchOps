# Streamlit front end.  Run: streamlit run app/ui.py
import base64
import json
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


DEMO = Path(os.getenv("DEMO_DIR") or Path(__file__).parent / "demo")  # a saved build that ▶ Demo replays
DEMO_STEP = 9  # seconds per replayed attempt: write, render, score, decide


class _Saved:
    """Looks like a requests.Response, filled from a file in app/demo."""
    def __init__(self, content=b"", status_code=200):
        self.content, self.status_code = content, status_code
        self.text = content.decode("utf-8", "replace")

    def json(self):
        import json
        return json.loads(self.content)

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}", response=self)


def demo_script(j):
    """The saved build's steps on a timer, the way the API reports a live one: [(second, event, data)].
    Each attempt: write (asking the model, skipped models) -> render -> score -> decide."""
    steps, t = [], 0.0
    for a in j["attempts"]:
        n, fixing = a["round"], a["round"] > 1
        steps.append((t, "round_start", dict(round=n, fixing=fixing)))
        for k, m in enumerate(a.get("skipped_models") or []):
            steps += [(t + .3 + k, "model_try", dict(round=n, model=m.split()[0])),
                      (t + .9 + k, "model_failed", dict(round=n, text=m))]
        steps.append((t + .4 + len(a.get("skipped_models") or []), "model_try", dict(round=n, model=a["model"])))
        steps += [(t + DEMO_STEP * .5, "render_start", dict(round=n)), (t + DEMO_STEP * .7, "score_start", dict(round=n)),
                  (t + DEMO_STEP * .9, "round_done", dict(round=n, attempt=a))]
        t += DEMO_STEP
    return steps, t + 1.5  # the result appears shortly after the last decision


def demo_job():
    """The saved build as the API would report it right now: each attempt goes through its steps, then done."""
    import json
    j = json.loads((DEMO / "job.json").read_text())
    steps, total = demo_script(j)
    elapsed = time.time() - ss.get("started", 0)
    job = dict(status="running", attempts=[], scores=[], threshold=j["threshold"], events=[], stage="write",
               activity="Starting")
    fixing = False
    for t, ev, d in steps:
        if t > elapsed:
            break
        n = d["round"]
        if ev == "round_start":
            fixing = d["fixing"]
            job["stage"] = "fix" if fixing else "write"
            line = (f"Round {n}: fixing the page using the scorer's feedback" if fixing
                    else "Round 1: the AI is writing the page from your sketch")
        elif ev == "model_try":
            line = f"Round {n}: asking {d['model']} to {'fix' if fixing else 'write'} the page"
        elif ev == "model_failed":
            line = f"AI model {d['text']}, switching to the next one"
        elif ev == "render_start":
            job["stage"], line = "render", f"Round {n}: rendering the page in a browser and taking a screenshot"
        elif ev == "score_start":
            job["stage"], line = "score", f"Round {n}: the scorer compares the screenshot with your sketch"
        else:
            a = d["attempt"]
            job["stage"] = "decide"
            job["attempts"].append(a)
            job["scores"].append(a["score"])
            line = f"Round {n} scored {pct(a['score'])}" + {"retry": ": below the pass mark, the agent will fix it",
                                                           "accepted": ": passed, page accepted"}.get(a["decision"],
                                                                                                       ": stopping here")
        if ev in ("round_start", "render_start", "score_start", "model_failed", "round_done"):
            job["activity"] = line
        job["events"].append(dict(t=round(t, 1), event=ev, round=n, text=line))
    if elapsed >= total:
        return {**j, "events": job["events"], "stage": "done"}
    return job


def demo_get(path):
    if path == "/builds/demo":
        import json
        return _Saved(json.dumps(demo_job()).encode())
    if path.startswith("/builds/demo/rounds/"):
        f = DEMO / f"round_{path.split('/')[4]}.png"
        return _Saved(f.read_bytes()) if f.exists() else _Saved(status_code=404)
    if path == "/builds/demo/qr":
        return _Saved((DEMO / "qr.png").read_bytes())
    if path == "/apps/demo":
        return _Saved((DEMO / "page.html").read_bytes())
    return None


def api_get(path, **kw):
    if ss.get("job_id") == "demo" and (saved := demo_get(path)) is not None:
        return saved
    return requests.get(f"{API}{path}", timeout=kw.pop("timeout", 30), **kw)


OFFLINE = (f"Can't reach the build server at {API}. Start the API, or press **▶ Demo** to see a saved build "
           "without it.")


def friendly(e) -> str:
    """A plain-words message for a failed call to the API (never a raw exception)."""
    if isinstance(e, requests.ConnectionError):
        return OFFLINE
    if isinstance(e, requests.Timeout):
        return "The build server took too long to answer. It may be busy; try again in a minute."
    if isinstance(e, requests.HTTPError) and e.response is not None:
        code = e.response.status_code
        try:
            detail = e.response.json().get("detail", "")
        except ValueError:
            detail = ""
        if code == 400:
            return f"{detail or 'That file could not be used'}. Upload a PNG or JPG photo of your sketch."
        if code in (429, 503):
            return "The build server is busy right now. Try again in a minute."
        return f"The build server had a problem (error {code}). Try again, or press **▶ Demo**."
    return "Something unexpected went wrong. Try again, or press **▶ Demo**."


def build_error_text(err: str) -> str:
    """The API's error for a failed build, in plain words."""
    if "out of quota" in err or "all Gemini models failed" in err:
        return ("All the free AI models are busy or out of today's quota. Try again later, or press **▶ Demo** "
                "to see a saved build.")
    if "no text" in err:
        return "The AI model sent back an empty page. Try again."
    return "The build stopped because of an error on the server. Try again, or press **▶ Demo**."


def start_build() -> bool:
    """Send the sketch to the API. On failure shows a friendly message where it was called and returns False."""
    try:
        r = requests.post(f"{API}/builds", files={"file": (ss.sketch_name, ss.sketch)}, timeout=60)
        r.raise_for_status()
    except requests.RequestException as e:
        st.error(friendly(e))
        return False
    ss.job_id, ss.started, ss.result = r.json()["job_id"], time.time(), None
    return True


def start_demo():
    import json
    name = json.loads((DEMO / "job.json").read_text())["demo_sketch"]
    ss.sketch, ss.sketch_name = (EXAMPLES / name).read_bytes(), name
    ss.job_id, ss.started, ss.result = "demo", time.time(), None
    ss.pop("revealed", None)  # play the resize-to-fit reveal again
    ss.get("round_shots", {}).pop(("demo", 1), None)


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
    "retry": "Below the pass mark, fixing it",
    "accepted": "Passed, accepted",
    "timeout": "Time limit reached, stopped",
    "max_rounds": "All attempts used, stopped",
    "no_improvement": "Did not get closer, stopped",
}


def round_shot(job_id, n):
    """One attempt's screenshot, fetched once and kept (the live view redraws every 2 s)."""
    cache = ss.setdefault("round_shots", {})
    if (job_id, n) not in cache:
        try:
            r = api_get(f"/builds/{job_id}/rounds/{n}/screenshot")
        except requests.RequestException:
            return None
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
                star = ' <span class="best">best</span>' if best == a["round"] else ""
                st.markdown(f"**Attempt {a['round']}**{star}", unsafe_allow_html=True)
                img = round_shot(ss.job_id, a["round"]) if a.get("has_screenshot") else None
                if img:
                    st.image(img, use_container_width=True)
                ok = "ok" if a["score"] >= thr else "low"
                st.markdown(f'<span class="att-{ok}">{pct(a["score"])}</span> match (needs {pct(thr)})',
                            unsafe_allow_html=True)
                st.caption(DECISION_TEXT.get(a["decision"], a["decision"]))
                note = f"AI model: {a.get('model') or '?'}"
                if a.get("skipped_models"):
                    note += " (skipped: " + ", ".join(a["skipped_models"]) + ")"
                st.caption(note)


# ---------- top bar: what the system is doing ----------
TOPBAR_CSS = """<style>
.topbar {display: flex; flex-wrap: wrap; align-items: center; gap: 10px; padding: 10px 14px; margin-bottom: 8px;
    border: 1px solid rgba(128,128,128,.28); border-left: 4px solid #a3e635; border-radius: 12px; font-size: 14px;
    background: rgba(128,128,128,.07);}
.topbar .label {font-weight: 700; margin-right: 4px;}
.pill {padding: 4px 12px; border-radius: 999px; background: rgba(128,128,128,.18); white-space: nowrap;}
.pill.ok {background: rgba(163,230,53,.2);} .pill.info {background: rgba(128,128,128,.3);}
.pill.bad {background: rgba(248,113,113,.32);}
.topbar .credit {margin-left: auto; opacity: .8; font-size: 12.5px;}
</style>"""


def stat(key, value, side="", kind="", style=""):
    """One rounded box of the result card: label, value and an optional faint note on the right."""
    side = f'<span class="s">{side}</span>' if side else ""
    return (f'<div class="stat {kind}" style="{style}"><span class="k">{key}</span><span class="v">{value}</span>'
            f'{side}</div>')


def pill(text, kind="", tip=""):
    return f'<span class="pill {kind}" title="{tip}">{text}</span>'


def top_bar():
    """Scorer version, drift monitor and builds in one line (this used to be the sidebar)."""
    items = ['<span class="label">System status</span>']
    try:
        s = api_get("/status", timeout=5).json()
        ss.api_ok = True
        items.append(pill(f"Scorer model: version {s['model_version']} (@champion)" if s["model_version"]
                          else "Scorer model: loads with the first build"))
        d = s["drift"]
        if not d["enabled"]:
            items.append(pill("Drift monitor: off"))
        elif d["detected"]:
            items.append(pill("Drift detected", "bad", "Recent sketches look different from the training data."))
        elif d["samples"] < d["needed"]:
            items.append(pill(f"Drift monitor: collecting ({d['samples']}/{d['needed']} sketches)", "info"))
        else:
            items.append(pill("Drift monitor: inputs look like the training data", "ok"))
        b = s["builds"]
        items.append(pill(f"Builds this session: {b.get('done', 0)} passed · {b.get('failed', 0)} below the mark"
                          f" · {b.get('running', 0) + b.get('queued', 0)} running"))
    except Exception:
        ss.api_ok = False
        items.append(pill("Build server offline", "bad", f"No answer from {API}"))
    if ss.get("job_id") == "demo":
        items.append(pill("▶ Demo: replaying a saved build, no AI calls", "info"))
    items.append('<span class="credit">Examples are from the Sketch2Code dataset (ODC-By).</span>')
    st.markdown(TOPBAR_CSS + '<div class="topbar">' + "".join(items) + "</div>", unsafe_allow_html=True)


# ---------- brand: logo + wordmark ----------
# Caveat (handwritten) for "Sketch", Space Grotesk for "Ops" and the tagline; system fonts if Google Fonts can't load
BRAND = """<style>
@import url("https://fonts.googleapis.com/css2?family=Caveat:wght@700&family=Space+Grotesk:wght@500;700&display=swap");
.brand {display: flex; align-items: center; gap: 12px; margin: 0 0 12px;}
.brand svg {width: 52px; height: 52px; flex: none;}
.brand .word {font-size: 2.7rem; line-height: 1; letter-spacing: -.01em;}
.brand .w-sketch {font-family: "Caveat", "Comic Sans MS", cursive; font-weight: 700; font-size: 1.18em;}
/* Streamlit leaves ~6rem above the page for its header bar; the logo sits beside that bar instead */
[data-testid="stMainBlockContainer"] {padding-top: 1.6rem;}
/* the warped grid's invisible component (below) shouldn't leave a gap in the layout */
.stElementContainer:has(> [data-testid="stIFrame"]) {display: none;}
.brand .w-ops {font-family: "Space Grotesk", system-ui, sans-serif; font-weight: 700; color: #a3e635;}
</style>
<div class="brand">
  <svg viewBox="0 0 48 48" aria-hidden="true">
    <rect x="3" y="6" width="42" height="36" rx="8" fill="#1a2e05" stroke="#a3e635" stroke-width="2.5"/>
    <line x1="3" y1="15" x2="45" y2="15" stroke="#a3e635" stroke-width="2"/>
    <circle cx="9" cy="10.5" r="1.4" fill="#a3e635"/><circle cx="13.5" cy="10.5" r="1.4" fill="#a3e635"/>
    <path d="M9 21.5 q3 -1.2 6.5 .2 t6 -.3 M9.5 21 l.3 5.5 M21.4 21 l-.2 5.6 M9.6 26.6 q5 .8 11.8 -.1
             M9 31 q4 -.8 12.5 .3 M9.4 35.5 q3 .6 8 -.2" fill="none" stroke="#e5e7eb" stroke-width="1.5"
          stroke-linecap="round"/>
    <rect x="26" y="20.5" width="13.5" height="6.5" rx="1.8" fill="#a3e635"/>
    <rect x="26" y="30" width="13.5" height="2.6" rx="1.3" fill="#a3e635" opacity=".7"/>
    <rect x="26" y="34.6" width="9" height="2.6" rx="1.3" fill="#a3e635" opacity=".7"/>
  </svg>
  <span class="word"><span class="w-sketch">Sketch</span><span class="w-ops">Ops</span></span>
</div>"""
st.markdown(BRAND, unsafe_allow_html=True)

# ---------- background: graph paper that bends around the mouse ----------
# Streamlit runs no JavaScript in the page itself, only inside component iframes. This (invisible) component adds
# a script to the main page once, which draws the grid on a fixed canvas behind everything. It relies on the
# component iframe being same-origin, which is how Streamlit builds them today; if that changes, the app simply
# shows its plain background.
WARP_GRID_JS = """
(function () {
  if (window.__skGrid) return;                       // already running: Streamlit reruns re-send this component
  window.__skGrid = true;
  const doc = document, app = doc.querySelector('[data-testid="stApp"]');
  if (!app) { window.__skGrid = false; return; }
  const css = doc.createElement('style');
  css.textContent = '#sk-grid {position: fixed; inset: 0; z-index: 0; pointer-events: none;}'
    + '[data-testid="stAppViewContainer"], [data-testid="stHeader"], [data-testid="stMain"] {background: transparent;}'
    + '[data-testid="stAppViewContainer"] {position: relative; z-index: 1;}';
  doc.head.appendChild(css);
  const cv = doc.createElement('canvas'); cv.id = 'sk-grid'; app.prepend(cv);
  const ctx = cv.getContext('2d');
  const GAP = 44, STEP = 10, R = 170, PUSH = 0.42;   // cell size, sample step, lens radius, lens strength
  const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  let W = 0, H = 0, dpr = 1, target = {x: -9999, y: -9999}, m = {x: -9999, y: -9999}, a = 0, aim = 0, raf = 0;
  function size() {
    dpr = window.devicePixelRatio || 1; W = innerWidth; H = innerHeight;
    cv.width = W * dpr; cv.height = H * dpr; cv.style.width = W + 'px'; cv.style.height = H + 'px';
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); kick();
  }
  function warp(x, y) {                               // push a point away from the mouse: a soft lens bulge
    if (a < 0.01) return [x, y];
    const dx = x - m.x, dy = y - m.y, f = PUSH * a * Math.exp(-(dx * dx + dy * dy) / (2 * R * R));
    return [x + dx * f, y + dy * f];
  }
  function lines(stroke, width) {
    ctx.strokeStyle = stroke; ctx.lineWidth = width; ctx.beginPath();
    for (let x = 0; x <= W + GAP; x += GAP) for (let y = -STEP; y <= H + STEP; y += STEP) {
      const [px, py] = warp(x, y); y === -STEP ? ctx.moveTo(px, py) : ctx.lineTo(px, py); }
    for (let y = 0; y <= H + GAP; y += GAP) for (let x = -STEP; x <= W + STEP; x += STEP) {
      const [px, py] = warp(x, y); x === -STEP ? ctx.moveTo(px, py) : ctx.lineTo(px, py); }
    ctx.stroke();
  }
  function draw() {
    raf = 0;
    m.x += (target.x - m.x) * 0.18; m.y += (target.y - m.y) * 0.18; a += (aim - a) * 0.12;  // ease, don't snap
    ctx.clearRect(0, 0, W, H);
    lines('rgba(160,160,160,0.07)', 1);              // faint graph paper everywhere
    if (a > 0.01) {                                   // lime glow on the lines near the mouse
      const g = ctx.createRadialGradient(m.x, m.y, 0, m.x, m.y, R * 1.5);
      g.addColorStop(0, 'rgba(163,230,53,' + (0.45 * a) + ')'); g.addColorStop(1, 'rgba(163,230,53,0)');
      lines(g, 1.2);
    }
    const moving = Math.abs(target.x - m.x) + Math.abs(target.y - m.y) > 0.5 || Math.abs(aim - a) > 0.01;
    if (moving) kick();                               // keep animating only while something is still settling
  }
  function kick() { if (!raf) raf = requestAnimationFrame(draw); }
  if (!still) {
    doc.addEventListener('mousemove', e => {
      if (m.x < -9000) { m.x = e.clientX; m.y = e.clientY; }
      target.x = e.clientX; target.y = e.clientY; aim = 1; kick(); }, {passive: true});
    doc.addEventListener('mouseleave', () => { aim = 0; kick(); });
  }
  window.addEventListener('resize', size); size();
})();
"""
components.html("<script>(function () { const p = window.parent; if (p.__skGrid) return;"
                " const s = p.document.createElement('script'); s.textContent = " + json.dumps(WARP_GRID_JS) +
                "; p.document.head.appendChild(s); })();</script>", height=0)

top_bar()

# ---------- input: examples + upload, then sketch -> page ----------
SKELETON_CSS = """<style>
/* mono + one accent: greys everywhere, lime only for what matters (the live page, the main action, the score) */
:root {--accent: #a3e635; --accent-ink: #1a2e05; --grey: #9ca3af; --line: rgba(128,128,128,.35);
    --warn: #fbbf24; --bad: #f87171;}
.hero {font-family: "Space Grotesk", system-ui, sans-serif; font-size: 2.6rem; font-weight: 700;
    letter-spacing: -.02em; margin: .3em 0 .1em; line-height: 1.15;}
.hero .live {color: var(--accent);}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {color: inherit; opacity: .82;
    font-size: .92rem;}
[data-testid="stHeading"] h3 {border-left: 4px solid var(--accent); padding-left: 10px;}
[data-testid="stBaseButton-primary"], [data-testid="stBaseLinkButton-primary"] {background: var(--accent);
    color: var(--accent-ink); border: none; font-weight: 700;}
[data-testid="stBaseButton-primary"] p, [data-testid="stBaseLinkButton-primary"] p {color: var(--accent-ink);}
[data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseLinkButton-primary"]:hover {filter: brightness(1.1);
    border: none; color: var(--accent-ink);}
.best {font-size: .72rem; font-weight: 700; padding: 1px 7px; border-radius: 99px; margin-left: 4px;
    background: var(--accent); color: var(--accent-ink); vertical-align: 2px;}
.att-ok, .att-low {font-weight: 700;} .att-ok {color: var(--accent);} .att-low {color: var(--bad);}
[data-testid="stBaseButton-primary"]:disabled, [data-testid="stBaseButton-primary"]:disabled p {
    background: rgba(163,230,53,.14); color: rgba(163,230,53,.55); border: 1px solid rgba(163,230,53,.3);}
[data-testid="stBaseButton-secondary"]:hover {border-color: var(--accent); color: var(--accent);}
[data-testid="stFileUploaderDropzone"] {min-height: 270px; flex-direction: column; justify-content: flex-end; align-items: stretch;
    border: 2px dashed var(--line); border-radius: 12px; position: relative; background: rgba(128,128,128,.06);}
[data-testid="stFileUploaderDropzone"] > span {order: 2; width: 100%;}
[data-testid="stFileUploaderDropzone"] > span button {width: 100%;}
[data-testid="stFileUploaderDropzoneInstructions"] {order: 1; text-align: center; margin-bottom: 8px; font-size: 12px;}
[data-testid="stFileUploaderDropzone"]::before {content: "\\2191"; font-size: 56px; line-height: 1; color: var(--accent);
    position: absolute; top: 28px; left: 50%; transform: translateX(-50%);}
.sk-page {border: 2px dashed var(--line); border-radius: 12px; padding: 18px; height: 600px;
    box-sizing: border-box; display: flex; flex-direction: column; gap: 14px;}
.frame {height: 600px; box-sizing: border-box; overflow-y: auto; border-radius: 12px; background: #fff;
    border: 3px solid var(--accent); box-shadow: 0 6px 24px rgba(163,230,53,.18);}
.frame.sketch {border-color: var(--grey); box-shadow: none;}
.frame img {width: 100%; display: block;}
/* resize-to-fit reveal: a cursor drags a selection box from the bottom-right corner out to the whole frame,
   ending top-left so the cursor stays over the page, then the page appears in it */
.fit-wrap {position: relative;}
.frame.fit {animation: fit-frame 2.8s ease forwards;}
.frame.fit img {opacity: 0; animation: fit-img .6s ease-out 1.9s forwards;}
.fit-box {position: absolute; right: 0; bottom: 0; width: 34%; height: 22%; box-sizing: border-box; pointer-events: none;
    border: 2px dashed var(--accent); border-radius: 12px; background: rgba(163,230,53,.08);
    animation: fit-box 2.8s cubic-bezier(.5,0,.2,1) forwards;}
.fit-cur {position: absolute; left: 66%; top: 78%; z-index: 3; display: flex; align-items: flex-start; gap: 2px;
    pointer-events: none; filter: drop-shadow(0 2px 3px rgba(0,0,0,.4)); transform-origin: 0 0;
    animation: fit-cur 2.8s cubic-bezier(.5,0,.2,1) forwards;}
.fit-cur span {margin-top: 14px; padding: 2px 8px; border-radius: 6px; font-size: .75rem; font-weight: 700;
    white-space: nowrap; background: var(--accent); color: var(--accent-ink);}
@keyframes fit-box {0%, 12% {width: 34%; height: 22%; opacity: 1;}
    60% {width: 100%; height: 100%; background: rgba(163,230,53,.08);}
    68% {background: rgba(163,230,53,.25);} 80% {opacity: 1;} 100% {width: 100%; height: 100%; opacity: 0;}}
/* at the corner the cursor grows for a moment (the "focus" beat), then shrinks back and fades as the page shows */
@keyframes fit-cur {0%, 12% {left: 66%; top: 78%; opacity: 1; transform: scale(1);}
    58% {left: 6px; top: 6px; transform: scale(1);}
    66%, 76% {transform: scale(1.7);} 86% {opacity: 1; transform: scale(1);}
    100% {left: 6px; top: 6px; opacity: 0; transform: scale(1);}}
@keyframes fit-frame {0%, 55% {background: transparent; border-color: transparent; box-shadow: none;}
    100% {background: #fff; border-color: var(--accent); box-shadow: 0 6px 24px rgba(163,230,53,.18);}}
@keyframes fit-img {from {opacity: 0; transform: scale(.97);} to {opacity: 1; transform: none;}}
@media (prefers-reduced-motion: reduce) {.fit-box, .fit-cur {display: none;}
    .frame.fit, .frame.fit img {animation: none; opacity: 1;}}
.frame-note {text-align: center; opacity: .88; margin-top: 6px;}
.sk-row {display: flex; gap: 14px;}
.sk {background: rgba(128,128,128,.18); border-radius: 8px;}
.sk-live .sk {background: linear-gradient(90deg, rgba(128,128,128,.14) 25%, rgba(163,230,53,.32) 50%,
    rgba(128,128,128,.14) 75%); background-size: 200% 100%; animation: sk-shine 1.4s infinite linear;}
@keyframes sk-shine {from {background-position: 200% 0} to {background-position: -200% 0}}
/* ghost cursor: a labelled pointer drags out the page's boxes while the agent works */
.ghost {position: relative; overflow: visible; display: block; padding: 0;}  /* the name tag may poke out */
.gb {position: absolute; border-radius: 8px; border: 1.5px solid rgba(163,230,53,.55);
    background: rgba(128,128,128,.16); opacity: 0;
    animation-duration: var(--loop); animation-iteration-count: infinite; animation-timing-function: ease-in-out;}
.gcur {position: absolute; z-index: 2; display: flex; align-items: flex-start; gap: 2px;
    animation-duration: var(--loop); animation-iteration-count: infinite; animation-timing-function: ease-in-out;
    filter: drop-shadow(0 2px 3px rgba(0,0,0,.4));}
.gcur span {margin-top: 14px; padding: 2px 8px; border-radius: 6px; font-size: .75rem; font-weight: 700;
    white-space: nowrap; background: var(--c); color: var(--i);}
@media (prefers-reduced-motion: reduce) {.gb {animation: none; opacity: 1;} .gcur {display: none;}}
/* live agent panel: loop diagram (step glows), score meter (slides + counts up), agent log (lines slide in) */
.loopwrap {border: 1px solid var(--line); border-radius: 14px; padding: 10px 18px 0; background: rgba(20,20,20,.55);
    max-width: 980px; margin: 0 auto 4px;}
.loop {width: 100%; height: auto; display: block; overflow: visible;}
.loop .box {fill: rgba(128,128,128,.10); stroke: rgba(160,160,160,.45); stroke-width: 1.5; transition: all .4s;}
.loop .nm {fill: currentColor; font-weight: 700; font-size: 14px; text-anchor: middle; opacity: .55;}
.loop .sb {fill: currentColor; font-size: 10.5px; text-anchor: middle; opacity: .4;}
.loop .node.past .box {stroke: var(--accent); fill: rgba(163,230,53,.07);}
.loop .node.past .nm {opacity: .85;}
.loop .node.on .box {stroke: var(--accent); stroke-width: 2.2; fill: rgba(163,230,53,.22);}
.loop .node.on .nm, .loop .node.on .sb {opacity: 1;}
.loop .node.on .nm {fill: var(--accent);}
.loop .ring {fill: none; stroke: var(--accent); stroke-width: 2; transform-box: fill-box; transform-origin: center;
    animation: ring 1.6s ease-out infinite;}
@keyframes ring {from {transform: scale(1); opacity: .8;} to {transform: scale(1.22, 1.5); opacity: 0;}}
.loop .node.on .box {animation: breathe 1.6s ease-in-out infinite;}
@keyframes breathe {50% {fill: rgba(163,230,53,.34);}}
.loop .node.live .box {fill: transparent; stroke-dasharray: 4 4;}
.loop .node.live.on .box {fill: var(--accent); stroke-dasharray: none; animation: none;}
.loop .node.live.on .nm {fill: var(--accent-ink); opacity: 1;}
.loop .edge {fill: none; stroke: rgba(160,160,160,.45); stroke-width: 2;}
.loop .edge.past {stroke: var(--accent); opacity: .6;}
.loop .edge.flow {stroke: var(--accent); stroke-dasharray: 6 6; animation: flow .6s linear infinite;}
@keyframes flow {to {stroke-dashoffset: -12;}}
.loop .fixpath {stroke-dasharray: 5 6;}
.loop .fixpath.flow {stroke-width: 2.5;}
.loop .ahd {fill: rgba(160,160,160,.7);}
.loop .fixlbl {fill: currentColor; font-size: 12px; text-anchor: middle; opacity: .45;}
.loop .fixlbl.on {fill: var(--accent); opacity: 1; font-weight: 700; animation: blink 1.2s ease-in-out infinite;}
@keyframes blink {50% {opacity: .55;}}
.loop .runner {display: none; fill: var(--accent); filter: drop-shadow(0 0 6px rgba(163,230,53,.9));}
@supports (offset-path: path("M0 0")) {
  .loop .runner {display: block; offset-path: path("M482 76 C482 150, 68 150, 68 80");
      animation: run 1.8s cubic-bezier(.45,0,.55,1) infinite;}}
@keyframes run {from {offset-distance: 0%;} to {offset-distance: 100%;}}
@property --n {syntax: "<integer>"; inherits: false; initial-value: 0;}
.meter {position: relative; height: 44px; margin: 6px 0 8px; border-radius: 999px; overflow: hidden;
    border: 1.5px solid var(--line); background: rgba(128,128,128,.08);}
.meter-fill {position: absolute; inset: 0 auto 0 0; width: var(--to); border-radius: 999px;
    background: linear-gradient(90deg, rgba(251,191,36,.25), rgba(251,191,36,.55));}
.meter.ok .meter-fill {background: linear-gradient(90deg, rgba(163,230,53,.25), rgba(163,230,53,.6));}
.meter.ok {border-color: var(--accent);} .meter.low {border-color: rgba(251,191,36,.6);}
.meter.anim .meter-fill {animation: grow 1.3s cubic-bezier(.3,.7,.3,1) both;}
@keyframes grow {from {width: var(--from);} to {width: var(--to);}}
.meter-mark {position: absolute; top: 0; bottom: 0; border-left: 2px dashed rgba(220,220,220,.7);}
.meter-num {position: absolute; left: 16px; top: 50%; transform: translateY(-50%); font-weight: 800;
    font-size: 1.15rem; counter-reset: n var(--b);}
.meter-num::after {content: counter(n) "% match";}
.meter.anim .meter-num {animation: count 1.3s cubic-bezier(.3,.7,.3,1) both;}
@keyframes count {from {--n: var(--a);} to {--n: var(--b);}}
.meter-pm {position: absolute; right: 14px; top: 50%; transform: translateY(-50%); font-size: .85rem; opacity: .8;}
.meter.wait .meter-txt {position: absolute; left: 16px; top: 50%; transform: translateY(-50%); opacity: .7;}
.meter.ok.anim {animation: pass-glow 1.6s ease-out 1.1s both;}
@keyframes pass-glow {0% {box-shadow: 0 0 0 0 rgba(163,230,53,.6);} 100% {box-shadow: 0 0 0 14px rgba(163,230,53,0);}}
.chips {font-size: .85rem; opacity: .9;}
.chip {padding: 1px 8px; border-radius: 99px; font-weight: 700;}
.chip.ok {background: rgba(163,230,53,.2); color: var(--accent);} .chip.low {background: rgba(251,191,36,.16); color: var(--warn);}
.feed {font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: .8rem; line-height: 1.55;
    border: 1px solid var(--line); border-radius: 14px; padding: 10px 14px; background: rgba(10,10,10,.6);
    min-height: 150px;}
.feed-head {font-family: "Space Grotesk", system-ui, sans-serif; font-weight: 700; font-size: .85rem;
    margin-bottom: 6px; opacity: .75; letter-spacing: .04em; text-transform: uppercase;}
.fl {opacity: .8; padding-left: 3.2em; text-indent: -3.2em;}  /* wrapped lines line up after the time */
.fl .ft {opacity: .5; margin-right: 10px;}
.fl.ok {color: var(--accent); opacity: 1;} .fl.warn {color: var(--warn);}
.fl.new {animation: line-in .45s ease-out var(--d) both;}
@keyframes line-in {from {opacity: 0; transform: translateX(-12px);} to {opacity: .8; transform: none;}}
.fl.cur {opacity: 1;}
.fl.cur::after {content: "▍"; margin-left: 4px; color: var(--accent); animation: caret 1s steps(1) infinite;}
@keyframes caret {50% {opacity: 0;}}
.live-time {font-size: .85rem; opacity: .75; margin: 2px 0 6px;}
@media (prefers-reduced-motion: reduce) {.loop *, .meter *, .meter, .fl {animation: none !important;}}
/* result card: "Ready" + rounded stat boxes on the left, QR with its buttons on the right */
.ready {font-size: 2.2rem; font-weight: 800; line-height: 1.1; margin: 2px 0 4px; color: var(--accent);}
.ready.warn {color: var(--warn);}
.ready-note {opacity: .88; margin-bottom: 12px;}
.stat {position: relative; display: flex; align-items: center; gap: 12px; margin: 0 0 8px; padding: 8px 18px;
    border: 1.5px solid rgba(128,128,128,.3); border-radius: 999px; background: rgba(128,128,128,.06);}
.stat .k {opacity: .85; min-width: 90px;} .stat .v {font-weight: 700; font-size: 1.1rem;}
.stat .s {margin-left: auto; opacity: .8; font-size: .9rem;}
/* the Match box fills up to the score, with a thin line at the pass mark */
.stat.match {border-color: var(--accent); overflow: hidden;
    background: linear-gradient(90deg, rgba(163,230,53,.22) var(--fill), transparent var(--fill));}
.stat.match::after {content: ""; position: absolute; top: 0; bottom: 0; left: var(--mark);
    border-left: 2px dashed rgba(200,200,200,.7);}
.stat.match.warn {border-color: var(--warn);
    background: linear-gradient(90deg, rgba(251,191,36,.22) var(--fill), transparent var(--fill));}
.qr-box {text-align: center; font-size: .88rem; margin-bottom: 10px;}
.qr-box img {width: 100%; max-width: 190px; border-radius: 12px; background: #fff; padding: 8px; display: block;
    margin: 0 auto 6px;}
.sk-arrow {font-size: 56px; font-weight: 700; text-align: center; padding-top: 260px; color: var(--accent);}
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


# the ghost crew: each cursor drags out its own part of the page, (left, top, width, height) in % of the preview;
# a last "Scorer" cursor follows behind and hovers over boxes once they are drawn. Colours stay in the palette.
GHOST_CREW = [  # (name tag, cursor colour, tag text colour, boxes)
    (None,     "#a3e635", "#1a2e05", [(4, 4, 26, 7), (70, 4, 26, 7), (4, 93, 92, 4)]),        # nav + footer
    ("Hero",   "#e5e7eb", "#111827", [(4, 16, 92, 22), (8, 20, 50, 5), (8, 29, 16, 6)]),     # hero, title, button
    ("Text",   "#9ca3af", "#111827", [(4, 44, 80, 3), (4, 50, 62, 3), (4, 56, 72, 3)]),
    ("Cards",  "#d9f99d", "#1a2e05", [(4, 64, 28, 26), (36, 64, 28, 26), (68, 64, 28, 26)]),
]
SCORER = ("Scorer", "#65a30d", "#ffffff")


def _cursor(i, name, colour, ink, path):
    """One cursor: an arrow plus its name tag, moved along path = [(% of loop, left %, top %), ...]."""
    frames = " ".join(f"{t:.2f}% {{left: {x}%; top: {y}%}}" for t, x, y in path)
    return (f"@keyframes gc{i} {{{frames}}}",
            f'<div class="gcur" style="--c:{colour};--i:{ink};animation-name:gc{i};left:{path[0][1]}%;'
            f'top:{path[0][2]}%"><svg viewBox="0 0 16 20" width="18" height="22"><path d="M1 1 L1 16 L5 12 '
            f'L8 19 L11 18 L8 11 L14 11 Z" fill="{colour}" stroke="#111" stroke-width="1.3" '
            f'stroke-linejoin="round"/></svg><span>{name}</span></div>')


def ghost(note: str, label: str = "Agent"):
    """A small crew of labelled cursors building a page together, like other people working in a shared file.
    Plain CSS (Streamlit markdown runs no JavaScript): every box and cursor gets keyframes on one shared loop,
    so each cursor arrives exactly where its next box starts growing. label = the lead cursor's name tag."""
    loop = 10                                 # seconds per loop
    css, boxes, cursors, finished = [], [], [], []
    for k, (name, colour, ink, crew_boxes) in enumerate(GHOST_CREW):
        rest = (8 + 22 * k, 96)               # each cursor waits at its own spot along the bottom edge
        s0 = 2 + 6 * k                        # staggered starts, so they don't all move at once
        slot = (86 - s0) / len(crew_boxes)
        path = [(0, *rest)]
        for j, (x, y, w, h) in enumerate(crew_boxes):
            t0 = s0 + j * slot
            grab, done = t0 + slot * .35, t0 + slot * .95
            path += [(grab, x, y), (done, x + w, y + h)]
            n = len(boxes)
            css.append(f"@keyframes gb{n} {{0%, {grab:.2f}% {{opacity: 0; clip-path: inset(0 100% 100% 0)}}"
                       f" {grab + .01:.2f}% {{opacity: 1; clip-path: inset(0 100% 100% 0)}}"
                       f" {done:.2f}%, 95% {{opacity: 1; clip-path: inset(0 0 0 0)}}"
                       f" 100% {{opacity: 0; clip-path: inset(0 0 0 0)}}}}")
            boxes.append(f'<div class="gb" style="left:{x}%;top:{y}%;width:{w}%;height:{h}%;'
                         f'animation-name:gb{n}"></div>')
            finished.append((done, x + w / 2, y + h / 2))
        path += [(95, *rest), (100, *rest)]
        kf, div = _cursor(k, label if name is None else name, colour, ink, path)
        css.append(kf); cursors.append(div)
    # the scorer hovers over boxes in the order they get finished, pausing on each one
    rest, t, path = (92, 96), 0.0, [(0, 92, 96)]
    for done, cx, cy in sorted(finished):
        arrive = max(done + 2, t + 7)
        if arrive + 3 > 93:
            break
        path += [(arrive, cx, cy), (arrive + 3, cx, cy)]
        t = arrive + 3
    path += [(96, *rest), (100, *rest)]
    kf, div = _cursor(len(GHOST_CREW), SCORER[0], SCORER[1], SCORER[2], path)
    css.append(kf); cursors.append(div)
    return f"""<style>{''.join(css)}</style>
<div class="sk-page ghost" style="--loop: {loop}s">
  {''.join(boxes)}{''.join(cursors)}
</div><p class="frame-note">{note}</p>"""


def ghost_label(stage: str) -> str:
    """Short words for the lead cursor's name tag, from the step the agent is on."""
    return "Agent · " + {"write": "building", "fix": "fixing", "render": "rendering", "score": "checking",
                         "decide": "deciding"}.get(stage or "", "starting")


LOOP_STEPS = [("write", "Write page", "Gemini"), ("render", "Render", "Playwright"),
              ("score", "Score", "trained scorer"), ("decide", "Decide", "pass mark?")]


def loop_diagram(stage: str, rnd: int, max_rounds: int = 4):
    """The agent loop as a diagram: the step it is on glows, finished steps of this round are outlined, and on a
    fix round a dot runs along the Fix arrow from Decide back to Write. Drawn from the API's real stage."""
    idx = {"write": 0, "fix": 0, "render": 1, "score": 2, "decide": 3, "done": 4}.get(stage, 0)
    nodes, edges = [], []
    for i, (key, name, sub) in enumerate(LOOP_STEPS):
        x = 12 + i * 142
        cls = "on" if i == idx else "past" if i < idx else ""
        ring = f'<rect class="ring" x="{x}" y="22" width="112" height="52" rx="14"/>' if i == idx else ""
        nodes.append(f'<g class="node {cls}">{ring}<rect class="box" x="{x}" y="22" width="112" height="52" rx="14"/>'
                     f'<text x="{x + 56}" y="45" class="nm">{name}</text>'
                     f'<text x="{x + 56}" y="62" class="sb">{sub}</text></g>')
        if i < 3:
            flow = " flow" if i + 1 == idx else (" past" if i + 1 < idx else "")
            edges.append(f'<path class="edge{flow}" d="M{x + 114} 48 L{x + 140} 48" marker-end="url(#ah)"/>')
    live = "on" if idx == 4 else ""
    fixing = stage == "fix"
    fix_cls = "edge fixpath" + (" flow" if fixing else "")
    label = f"Fix: round {rnd} of {max_rounds}" if fixing else "Fix (below the pass mark)"
    dot = '<circle class="runner" r="5"/>' if fixing else ""
    return f"""<div class="loopwrap"><svg class="loop" viewBox="0 0 668 172" aria-label="agent loop">
<defs><marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
<path d="M0 0 L10 5 L0 10 z" class="ahd"/></marker></defs>
{''.join(edges)}
<path class="edge{' past' if idx == 4 else ''}" d="M552 48 L578 48" marker-end="url(#ah)"/>
<g class="node live {live}"><rect class="box" x="580" y="28" width="76" height="40" rx="20"/>
<text x="618" y="53" class="nm">Live</text></g>
<path class="{fix_cls}" d="M482 76 C482 150, 68 150, 68 80" marker-end="url(#ah)"/>
{dot}
<text x="275" y="160" class="fixlbl{' on' if fixing else ''}">{label}</text>
{''.join(nodes)}
</svg></div>""".replace("\n", "")  # one line: a blank line would end Streamlit's HTML block early


def score_meter(scores, thr: float, animate: bool):
    """Latest match against the pass mark. A new score slides (and counts) up from the previous one."""
    if not scores:
        return ('<div class="meter wait"><div class="meter-mark" style="left:' + f'{thr:.0%}' + '"></div>'
                '<span class="meter-txt">waiting for the first score…</span></div>')
    cur, prev = scores[-1], (scores[-2] if len(scores) > 1 else 0.0)
    a, b = round(prev * 100), round(cur * 100)
    ok = "ok" if cur >= thr else "low"
    anim = " anim" if animate else ""
    chips = " → ".join(f'<span class="chip {"ok" if x >= thr else "low"}">{pct(x)}</span>' for x in scores)
    return (f'<div class="meter {ok}{anim}" style="--from:{a}%;--to:{b}%;--a:{a};--b:{b}">'
            f'<div class="meter-fill"></div><div class="meter-mark" style="left:{thr:.0%}"></div>'
            f'<span class="meter-num"></span><span class="meter-pm">pass mark {pct(thr)}</span></div>'
            f'<div class="chips">{chips}</div>')


def agent_log(events, new_from: int = 0, running: bool = True, last: int = 9):
    """The agent's steps as a terminal-style log; lines from new_from on slide in, the newest one has a caret."""
    shown = list(enumerate(events))[-last:]
    rows = []
    for i, e in shown:
        t = int(e.get("t", 0))
        cls = "fl" + (" new" if i >= new_from else "") + (" cur" if running and i == len(events) - 1 else "")
        kind = "ok" if "passed" in e["text"] else "warn" if ("below" in e["text"] or "switching" in e["text"]) else ""
        rows.append(f'<div class="{cls} {kind}" style="--d:{max(0, i - new_from) * .12:.2f}s">'
                    f'<span class="ft">{t // 60}:{t % 60:02d}</span>{e["text"]}</div>')
    if not rows:
        rows.append('<div class="fl cur"><span class="ft">0:00</span>Starting…</div>')
    return f'<div class="feed"><div class="feed-head">Agent log</div>{"".join(rows)}</div>'


def framed(img: bytes, note: str, kind: str = "page", reveal: bool = False):
    """An image in a fixed-height box (scroll inside it for the rest), so the sketch and the page line up
    side by side however long each one is."""
    fmt = "jpeg" if img[:3] == b"\xff\xd8\xff" else "webp" if img[8:12] == b"WEBP" else "png"
    src = f"data:image/{fmt};base64,{base64.b64encode(img).decode()}"
    if not reveal:
        return f'<div class="frame {kind}"><img src="{src}"></div><p class="frame-note">{note}</p>'
    # first showing: the agent's cursor drags a box out to the whole frame, then the page fades in inside it
    cursor = ('<div class="fit-cur"><svg viewBox="0 0 16 20" width="18" height="22"><path d="M1 1 L1 16 L5 12 '
              'L8 19 L11 18 L8 11 L14 11 Z" fill="#a3e635" stroke="#111" stroke-width="1.3" '
              'stroke-linejoin="round"/></svg><span>Agent</span></div>')
    return (f'<div class="fit-wrap"><div class="frame {kind} fit"><img src="{src}"></div>'
            f'<div class="fit-box"></div>{cursor}</div><p class="frame-note">{note}</p>')


def first_time(round_no) -> bool:
    """True the first time a page is shown, so the resize-to-fit reveal plays once and not again on every redraw."""
    seen = ss.setdefault("revealed", set())
    key = (ss.get("job_id"), round_no)
    if key in seen:
        return False
    seen.add(key)
    return True


st.markdown(SKELETON_CSS, unsafe_allow_html=True)
st.markdown('<h1 class="hero">Sketch it. Snap it. <span class="live">Ship it.</span></h1>', unsafe_allow_html=True)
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
    _, mid, demo_col, _ = st.columns([1, 1, 1, 1])
    build_failed = False
    if mid.button("Build", type="primary", use_container_width=True, disabled=busy or not ss.get("sketch")):
        if start_build():
            st.rerun()
        build_failed = True  # start_build already showed why
    if DEMO.exists() and demo_col.button("▶ Demo", use_container_width=True, disabled=busy,
                                         help="Replays a saved real build: no AI calls, no credits used"):
        start_demo()
        st.rerun()
    if not ss.get("api_ok", True) and not build_failed:
        st.warning("The build server isn't running, so **Build** won't work right now. **▶ Demo** still works.")
    st.caption("A build usually takes 1–3 minutes (longer when the free AI models are busy). "
               "**Demo** replays a saved build instantly, without using any credits.")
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
    preview.markdown(ghost("Building your page…", ghost_label("")), unsafe_allow_html=True)
else:
    preview.markdown(skeleton(False, "Your page will appear here"), unsafe_allow_html=True)  # still: nothing runs yet

# ---------- live progress ----------
if ss.get("job_id") and not ss.get("result"):
    timer, panel, attempts_box = st.empty(), st.empty(), st.empty()
    shown, misses = None, 0  # shown = the attempt currently in the preview next to the sketch
    tag = ghost_label("")  # the lead cursor's name tag while no attempt is on screen yet
    drawn, log_seen, n_scores, n_attempts = None, 0, 0, -1  # what's on screen, so it's only redrawn when it changes
    while True:
        try:
            r = api_get(f"/builds/{ss.job_id}")
            if r.status_code == 404:  # the API was restarted and forgot this build
                panel.warning("This build is no longer on the server (it was probably restarted). "
                              "Press **Build** to start again.")
                ss.job_id = None
                break
            r.raise_for_status()
            j, misses = r.json(), 0
        except requests.RequestException as e:
            misses += 1
            if misses < 6:  # a short drop: keep the progress on screen and try again
                time.sleep(1)
                continue
            panel.error(friendly(e) + " Your build may still be running: reload the page in a minute.")
            break
        elapsed = int(time.time() - ss.started)
        thr = float(j.get("threshold") or 0.75)
        timer.markdown(f'<div class="live-time"><b>{j.get("activity", "Queued")}</b> · {elapsed // 60}m '
                       f'{elapsed % 60:02d}s</div>', unsafe_allow_html=True)
        events, scores, stage = j.get("events") or [], j.get("scores") or [], j.get("stage") or "write"
        rnd = (events[-1].get("round") if events else None) or len(scores) + 1
        state = (stage, rnd, len(scores), len(events))
        if state != drawn:  # a new step: redraw the panel (its animations restart only now, not every poll)
            with panel.container():
                st.markdown(loop_diagram(stage, rnd), unsafe_allow_html=True)
                left, right = st.columns([1, 1.25], gap="medium")
                left.markdown(score_meter(scores, thr, len(scores) != n_scores), unsafe_allow_html=True)
                right.markdown(agent_log(events, log_seen), unsafe_allow_html=True)
            drawn, log_seen, n_scores = state, len(events), len(scores)
        if len(j.get("attempts") or []) != n_attempts:
            n_attempts = len(j.get("attempts") or [])
            with attempts_box.container():
                timeline(j, thr, finished=False)
        done_rounds = [a["round"] for a in j.get("attempts") or [] if a.get("has_screenshot")]
        if shown is None and ghost_label(stage) != tag:
            tag = ghost_label(stage)
            preview.markdown(ghost("Building your page…", tag), unsafe_allow_html=True)
        if done_rounds and done_rounds[-1] != shown:  # a new attempt: it replaces the skeleton
            img = round_shot(ss.job_id, done_rounds[-1])
            if img:
                preview.markdown(framed(img, f"Latest attempt ({done_rounds[-1]}), still working…",
                                        reveal=first_time(done_rounds[-1])), unsafe_allow_html=True)
                shown = done_rounds[-1]
        if j.get("status") in ("done", "failed"):
            ss.result = j
            st.rerun()  # redraw everything, top bar included, with the finished result
        time.sleep(1)

# ---------- result ----------
j = ss.get("result")
if j:
    score, thr = float(j.get("score") or 0), float(j.get("threshold") or 0.75)
    secs = int(float(j.get("latency_s") or 0))
    took = f"{secs // 60}m {secs % 60:02d}s"
    n = j.get("rounds") or 0
    if j.get("error"):
        st.error(build_error_text(str(j["error"])))
    ok = j["status"] == "done"
    warn = "" if ok else " warn"
    with st.container(border=True):
        info, qr_side = st.columns([2.3, 1], gap="large")
        with info:
            note = ("Your page is live: scan the QR code or open it in a new tab." if ok else
                    STOP_TEXT.get(j.get("stop_reason"), "The agent stopped before a version passed."))
            fill = f"{min(score, 1):.0%}"
            st.markdown(f'<div class="ready{warn}">{"Ready" if ok else "Closest version"}</div>'
                        f'<div class="ready-note">{note}</div>'
                        + stat("Model", j.get("model_used") or "?", f"prompt {j.get('prompt_version') or '?'}")
                        + stat("Match", pct(score), f"pass mark {pct(thr)}", "match" + warn,
                               f"--fill: {fill}; --mark: {thr:.0%}")
                        + stat("Attempts", n, f"in {took}"), unsafe_allow_html=True)
            if "url" in j:
                st.code(j["url"], language=None)
        if "url" in j:
            with qr_side:
                try:
                    qr = base64.b64encode(api_get(f"/builds/{ss.job_id}/qr").content).decode()
                    html = api_get(f"/apps/{ss.job_id}").text
                except requests.RequestException:
                    st.info("The QR code and download need the build server, which isn't reachable right now.")
                else:
                    st.markdown(f'<div class="qr-box"><img src="data:image/png;base64,{qr}">'
                                f'<div>Scan to open on your phone</div></div>', unsafe_allow_html=True)
                    st.link_button("Open full page ↗", j["url"], type="primary", use_container_width=True)
                    st.download_button("Download HTML", html, file_name="sketchops_page.html", mime="text/html",
                                       use_container_width=True)

    if st.button("Try again"):
        if ss.job_id == "demo":  # the demo replays instead of spending credits
            start_demo()
            st.rerun()
        elif start_build():
            st.rerun()

    timeline(j, thr, finished=True)
    if j.get("events"):
        with st.expander("Agent log: every step of this build"):
            st.markdown(agent_log(j["events"], new_from=len(j["events"]), running=False, last=200),
                        unsafe_allow_html=True)
    if len(j.get("scores") or []) > 1:  # one attempt = one dot, which the Match box already says
        df = pd.DataFrame({"attempt": range(1, len(j["scores"]) + 1), "match": j["scores"]})
        line = alt.Chart(df).mark_line(color="#a3e635", strokeWidth=2.5,
                                       point=alt.OverlayMarkDef(color="#a3e635", size=70, filled=True)).encode(
            x=alt.X("attempt:O", title=None, axis=alt.Axis(labelAngle=0, labelExpr="'Attempt ' + datum.label")),
            y=alt.Y("match:Q", title=None, scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format="%", values=[0, .5, 1], grid=True, gridOpacity=.15)),
            tooltip=[alt.Tooltip("attempt:O", title="Attempt"), alt.Tooltip("match:Q", title="Match", format=".0%")])
        rule = alt.Chart(pd.DataFrame({"y": [thr]})).mark_rule(strokeDash=[4, 4], color="#9ca3af").encode(y="y:Q")
        st.markdown("**Match per attempt** (dashed line = pass mark)")  # outside the chart: Vega's title ate the plot
        st.altair_chart((line + rule).properties(height=150).configure_view(stroke=None), use_container_width=True)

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
                                                           range=["#a3e635", "#f87171"]), legend=None),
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
