
import json
from collections import deque
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from prometheus_client import Gauge
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parent.parent
REFERENCE = ROOT / "monitoring" / "reference.json"
WINDOW = 50            
MIN_SAMPLES = 20       
P_THRESHOLD = 0.001   

KS = Gauge("sketchops_drift_ks", "KS statistic, live window vs training reference", ["variable"])
PVALUE = Gauge("sketchops_drift_pvalue", "KS test p-value, live window vs training reference", ["variable"])
DETECTED = Gauge("sketchops_drift_detected", "1 if any monitored variable has drifted, else 0")
WINDOW_SIZE = Gauge("sketchops_drift_window_size", "Requests currently in the drift window")


def sketch_stats(data: bytes) -> dict:
    im = Image.open(BytesIO(data))
    w, h = im.size
    rgba = im.convert("RGBA")
    bg = Image.new("RGB", im.size, "white")
    bg.paste(rgba, mask=rgba.getchannel("A"))
    g = np.asarray(bg.convert("L").resize((256, max(1, round(256 * h / w)))), dtype=np.float64) / 255.0
    return dict(sk_brightness=float(g.mean()),         
                sk_contrast=float(g.std()),            
                sk_ink=float((g < 0.5).mean()),        
                sk_aspect=float(h / w))                

class DriftMonitor:
    def __init__(self, reference: dict, path: Path = None, window=WINDOW, min_samples=MIN_SAMPLES,
                 p_threshold=P_THRESHOLD):
        self.path, self.window, self.min_samples, self.p_threshold = path, window, min_samples, p_threshold
        self._set_reference(reference)

    @classmethod
    def load(cls, path: Path = REFERENCE):
        return cls(json.loads(path.read_text()) if path.exists() else {}, path)

    def _set_reference(self, reference: dict):
        self.ref = {k: np.asarray(v, dtype=float) for k, v in reference.items()
                    if isinstance(v, list) and len(v) >= 30}
        self.win = {k: deque(maxlen=self.window) for k in self.ref}
        self._update()

    @property
    def enabled(self) -> bool:
        return bool(self.ref)

    def reload(self):
        ref = json.loads(self.path.read_text()) if self.path and Path(self.path).exists() else {}
        self._set_reference(ref if ref else {k: v.tolist() for k, v in self.ref.items()})

    def reset(self):
        for w in self.win.values():
            w.clear()
        self._update()

    def observe(self, values: dict):
        for k, v in values.items():
            if k in self.win and v is not None and np.isfinite(v):
                self.win[k].append(float(v))
        self._update()

    def status(self) -> dict:
        rows = {}
        for k, w in self.win.items():
            if len(w) >= self.min_samples:
                r = ks_2samp(np.fromiter(w, dtype=float), self.ref[k])
                rows[k] = dict(ks=round(float(r.statistic), 4), p=float(r.pvalue), n=len(w),
                               drift=bool(r.pvalue < self.p_threshold))
            else:
                rows[k] = dict(ks=None, p=None, n=len(w), drift=False)
        return dict(enabled=self.enabled, detected=any(v["drift"] for v in rows.values()), window=self.window,
                    min_samples=self.min_samples, p_threshold=self.p_threshold, variables=rows)

    def _update(self):
        s = self.status()
        for k, v in s["variables"].items():
            KS.labels(k).set(v["ks"] or 0.0)
            PVALUE.labels(k).set(1.0 if v["p"] is None else v["p"])
        DETECTED.set(1 if s["detected"] else 0)
        WINDOW_SIZE.set(max((v["n"] for v in s["variables"].values()), default=0))
