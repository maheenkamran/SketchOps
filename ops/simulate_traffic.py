"""Send (sketch, page screenshot) pairs to the running API like real users would, then show the drift verdict.
    python -m ops.simulate_traffic --mode clean --n 40     # normal traffic: sketches as they are (test webpages)
    python -m ops.simulate_traffic --mode drift --n 40     # drifted traffic: bad-phone-photo versions of the same pairs
Needs the API running with the trained scorer:  SCORER=trained MOCK_MODE=0 uvicorn app.api:app --port 8000"""
import argparse
import os
import time

import pandas as pd
import requests

from shared import config

DATA = config.ROOT / "data"


def pairs(mode: str, n: int, seed: int) -> pd.DataFrame:
    if mode == "clean":
        df = pd.read_csv(DATA / "features" / "features.csv", dtype={"webpage_id": str})
        df = df[(df["kind"] == "agent") & (df["split"] == "test")]
    else:
        df = pd.read_csv(DATA / "drift" / "drift_features.csv", dtype={"webpage_id": str})
        df = df[(df["kind"] == "agent") & (df["drift_split"] == "drift_test")]
    return df.sample(n, replace=len(df) < n, random_state=seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["clean", "drift"], required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--api", default=os.getenv("API_URL", "http://localhost:8000"))
    a = ap.parse_args()
    for i, r in enumerate(pairs(a.mode, a.n, a.seed).itertuples(), 1):
        t = time.time()
        resp = requests.post(f"{a.api}/score", timeout=120, files={
            "sketch": ("sketch.png", (DATA / r.sketch_path).read_bytes()),
            "screenshot": ("shot.png", (DATA / r.render_path).read_bytes())})
        j = resp.json()
        print(f"{i:3d}/{a.n}  http {resp.status_code}  p(pass)={j.get('probability')}  true label={r.label}  "
              f"model v{j.get('model_version')}  {time.time() - t:.1f}s")
    d = requests.get(f"{a.api}/drift", timeout=10).json()
    print(f"\nDRIFT DETECTED: {d['detected']}")
    for k, v in d["variables"].items():
        if v["ks"] is not None:
            print(f"  {k:14s} KS={v['ks']:.2f}  p={v['p']:.1e}  {'<-- DRIFT' if v['drift'] else ''}")


if __name__ == "__main__":
    main()
