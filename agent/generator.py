"""Code generation: tries the Gemini models in config.GEMINI_MODELS in order (free tier = 20 requests/day per model).
Groq is an optional last resort (GROQ_FALLBACK=1); its free tier is too small for whole pages."""
import base64
import logging
import os
import re
import time

from shared import config
from shared.images import mime as _mime
from shared.images import shrink as _shrink

log = logging.getLogger("generator")

MOCK_HTML = """<!doctype html><html><head><meta name="viewport" content="width=device-width,initial-scale=1">
<script src="https://cdn.jsdelivr.net/npm/@tailwindcss/browser@4.3.5"></script></head>
<body class="p-6 font-sans"><h1 class="text-2xl font-bold mb-4">Mock App</h1>
<input class="border p-2 w-full mb-3" placeholder="Email"><button class="bg-blue-600 text-white px-4 py-2 rounded">Login</button>
</body></html>"""


def extract_html(text: str) -> str:
    """Take the code out of a ```html ... ``` block (also works if the closing ``` is missing)."""
    m = re.search(r"```(?:html)?\s*(.*?)(?:```|$)", text or "", re.S)
    return (m.group(1) if m else text or "").strip()


_out_of_quota = set()  # Gemini models that hit their daily free-tier limit in this run
_cooling = {}  # model -> time until which it is skipped (it was overloaded or too slow a moment ago)


def _models_to_try() -> list:
    """Models not out of quota, in the configured order, minus the ones cooling down.
    If every remaining model is cooling down, try them anyway (the one whose cool-down ends first goes first):
    a slow answer is better than no page."""
    left = [m for m in config.GEMINI_MODELS if m not in _out_of_quota]
    now = time.time()
    ready = [m for m in left if _cooling.get(m, 0) <= now]
    return ready or sorted(left, key=lambda m: _cooling.get(m, 0))


def _is_daily_quota(e) -> bool:
    """429 with a per-day quota (resets tomorrow). A per-minute 429 or a 503 'overloaded' is only temporary."""
    s = str(e)
    return "RESOURCE_EXHAUSTED" in s and "PerDay" in s


def _gemini(text, images, model):
    from google import genai
    from google.genai import types

    # time limit per request (in ms): an overloaded model can otherwise hang forever; on timeout we try the next model
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"],
                          http_options=types.HttpOptions(timeout=int(config.GEMINI_TIMEOUT_S * 1000)))
    contents = [text] + [types.Part.from_bytes(data=i, mime_type=_mime(i)) for i in images]
    r = client.models.generate_content(model=model, contents=contents)
    if not r.text:  # e.g. blocked by a safety filter -> treat as a failure so Groq takes over
        raise RuntimeError("Gemini returned no text")
    u = getattr(r, "usage_metadata", None)
    thinking = getattr(u, "thoughts_token_count", 0) or 0  # thinking is billed as output, so it counts as output
    usage = {"input": getattr(u, "prompt_token_count", 0) or 0,
             "output": (getattr(u, "candidates_token_count", 0) or 0) + thinking,
             "thinking": thinking, "total": getattr(u, "total_token_count", 0) or 0}
    return r.text, usage


def _groq(text, images):
    from groq import Groq

    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    content = [{"type": "text", "text": text}]
    for i in images:
        b64 = base64.b64encode(i).decode()
        content.append({"type": "image_url", "image_url": {"url": f"data:{_mime(i)};base64,{b64}"}})
    r = client.chat.completions.create(
        model=config.GROQ_VISION_MODEL,
        messages=[{"role": "user", "content": content}],
        max_tokens=8192,  # desktop pages are long; 4096 could cut the HTML off
    )
    u = r.usage
    return r.choices[0].message.content, {"input": getattr(u, "prompt_tokens", 0) or 0,
                                          "output": getattr(u, "completion_tokens", 0) or 0,
                                          "total": getattr(u, "total_tokens", 0) or 0}


def cost(model: str, usage: dict):
    """Paid-tier price of one call in USD: {"input", "output", "total"}, or None if the model has no price."""
    p = config.GEMINI_PRICES.get(model)
    if not p:
        return None
    i, o = usage.get("input", 0) * p[0] / 1e6, usage.get("output", 0) * p[1] / 1e6
    return {"input": round(i, 6), "output": round(o, 6), "total": round(i + o, 6)}


def _why(e) -> str:
    """A short, human reason for a failed model call (shown live in the UI)."""
    s = str(e)
    if _is_daily_quota(e) or "RESOURCE_EXHAUSTED" in s:
        return "out of free quota"
    if "503" in s or "UNAVAILABLE" in s:
        return "busy right now"
    if "timed out" in s.lower() or "timeout" in s.lower():
        return "took too long to answer"
    return "error"


def generate(prompt: str, sketch: bytes, prev_html: str = None, screenshot: bytes = None,
             on_event=None) -> dict:
    """Returns dict(html, model_used, api_calls, fallback_used, tokens, cost_usd), plus for tracing: prompt_sent (the
    exact text sent), images (what the attached images are), usage (input/output/thinking/total tokens), cost (USD
    split, or None if the model has no price) and models_failed.
    on_event(event, data), if given, is told which model is asked (model_try) and when one fails and the next one
    is tried (model_failed), for live progress."""
    if config.MOCK_MODE:
        return dict(html=MOCK_HTML, model_used="mock", api_calls=1, fallback_used=False, tokens=0,
                    prompt_sent=prompt, images=["sketch"], usage={"input": 0, "output": 0, "total": 0},
                    cost=None, cost_usd=0.0, models_failed=[])

    text = prompt
    images, what = [_shrink(sketch)], ["sketch"]
    text += "\n\nImage 1 is the hand-drawn sketch."
    if prev_html and screenshot:
        images.append(_shrink(screenshot))
        what.append("screenshot of the current page")
        text += "\nImage 2 is a screenshot of the CURRENT code rendered.\n\nCURRENT CODE:\n" + prev_html

    api_calls, errors, failed = 0, [], []
    for model in _models_to_try():
        if on_event:
            on_event("model_try", {"model": model})
        try:
            api_calls += 1
            out, usage = _gemini(text, images, model)
            _cooling.pop(model, None)
            break
        except Exception as e:  # quota, overloaded, model not available, network ...
            if _is_daily_quota(e):
                _out_of_quota.add(model)  # don't try it again until the process restarts
            else:  # temporary: skip it for a while instead of waiting on it again for the next page
                _cooling[model] = time.time() + config.GEMINI_COOLDOWN_S
            log.warning("%s failed (%s) -> trying the next model", model, str(e)[:120])
            if on_event:
                on_event("model_failed", {"model": model, "why": _why(e)})
            failed.append(f"{model}: {_why(e)}")
            errors.append(f"{model}: {str(e)[:80]}")
    else:  # no Gemini model worked
        if not config.GROQ_FALLBACK:
            raise RuntimeError("all Gemini models failed or are out of quota: " + " | ".join(errors))
        api_calls += 1
        out, usage = _groq(text, images)
        model = config.GROQ_VISION_MODEL
    if not isinstance(usage, dict):  # only a total was given
        usage = {"input": 0, "output": 0, "total": usage or 0}
    c = cost(model, usage)
    return dict(html=extract_html(out), model_used=model, api_calls=api_calls,
                fallback_used=model != config.GEMINI_MODELS[0], tokens=usage.get("total", 0),
                prompt_sent=text, images=what, usage=usage, cost=c, cost_usd=c["total"] if c else 0.0,
                models_failed=failed)
