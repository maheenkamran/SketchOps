"""Simulate DATA DRIFT.
    python -m ops.make_drift_batch [--severity 1.0] [--seed 7]
Every sketch is replaced by a "bad phone photo" of itself: dim uneven light, low contrast, warm tint, blur, noise,
a slight tilt and JPEG artefacts. The screenshots and the pass/fail labels stay as they were (the page is the same,
only the photo got worse), so the new rows are labelled for free.
Writes data/drift/: sketches/*.jpg, drift_features.csv, drift_embeddings.npz
  drift_split = drift_train  (copies of pairs from train/val webpages: used to retrain the challenger)
              = drift_test   (copies of pairs from the TEST webpages: used only to compare champion and challenger)
Raise --severity until the champion clearly gets worse (check with: python -m ops.retrain --eval-only)."""
import argparse
import zlib

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageFilter

from monitoring.drift import sketch_stats
from pipeline.featurize import DATA, EMB, OUT, layout_features
from shared import config

DRIFT = DATA / "drift"


def distort(im: Image.Image, rng: np.random.Generator, severity: float) -> Image.Image:
    """A sketch photo -> a worse photo of the same sketch. severity 0 = unchanged, 1 = clearly bad, 2 = awful."""
    s = severity
    rgba = im.convert("RGBA")
    bg = Image.new("RGB", im.size, "white")
    bg.paste(rgba, mask=rgba.getchannel("A"))
    bg = bg.rotate(rng.uniform(-6, 6) * s, resample=Image.BILINEAR, expand=True, fillcolor=(235, 235, 235))
    a = np.asarray(bg, dtype=np.float64) / 255.0
    h, w = a.shape[:2]
    ang = rng.uniform(0, 2 * np.pi)  # uneven light: darker towards one side
    grad = np.cos(ang) * np.linspace(-1, 1, w)[None, :] + np.sin(ang) * np.linspace(-1, 1, h)[:, None]
    grad = (grad - grad.min()) / (np.ptp(grad) + 1e-8)
    a *= (1.0 - 0.35 * s * grad)[..., None]
    a = 0.5 + (a - 0.5) * max(0.25, 1.0 - 0.35 * s)              # lower contrast
    a *= (1.0 - 0.12 * s)                                          # dimmer
    a *= np.array([1.0, 1.0 - 0.04 * s, 1.0 - 0.14 * s])           # warm indoor light
    a += rng.normal(0, 0.03 * s, a.shape)                          # sensor noise
    out = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    return out.filter(ImageFilter.GaussianBlur(radius=0.7 * s)) if s > 0 else out


def main(severity: float = 1.0, seed: int = 7, embed_fn=None):
    if embed_fn is None:
        from scoring.clip_score import embed as embed_fn
    p = yaml.safe_load((config.ROOT / "params.yaml").read_text())["featurize"]
    df = pd.read_csv(OUT, dtype={"webpage_id": str})
    e = np.load(EMB, allow_pickle=True)
    assert (e["pair_id"] == df["pair_id"].to_numpy()).all()
    (DRIFT / "sketches").mkdir(parents=True, exist_ok=True)

    new_path, stats, vec = {}, {}, {}
    sketches = sorted(set(df["sketch_path"]))
    for i, sp in enumerate(sketches, 1):
        sid = df.loc[df["sketch_path"] == sp, "sketch_id"].iloc[0]
        rng = np.random.default_rng(seed + zlib.crc32(sid.encode()))
        rel = f"drift/sketches/{sid}.jpg"
        distort(Image.open(DATA / sp), rng, severity).save(DATA / rel, quality=int(max(35, 80 - 20 * severity)))
        new_path[sp] = rel
        stats[sp] = sketch_stats((DATA / rel).read_bytes())
        print(f"  distorted {i}/{len(sketches)} sketches", end="\r")
    print()
    for i in range(0, len(sketches), 16):  # SigLIP vectors of the new sketches
        chunk = sketches[i:i + 16]
        v = embed_fn([(DATA / new_path[x]).read_bytes() for x in chunk]).numpy().astype(np.float32)
        vec.update(zip(chunk, v))

    rows = []
    for i, r in enumerate(df.itertuples()):
        f = layout_features(DATA / new_path[r.sketch_path], DATA / r.render_path, p)
        f["siglip_sim"] = float(vec[r.sketch_path] @ e["render"][i])
        rows.append(f)
    out = pd.DataFrame(dict(
        pair_id="drift__" + df["pair_id"], webpage_id=df["webpage_id"], sketch_id=df["sketch_id"], kind=df["kind"],
        label=df["label"], orig_split=df["split"],
        drift_split=np.where(df["split"] == "test", "drift_test", "drift_train"),
        sketch_path=df["sketch_path"].map(new_path), render_path=df["render_path"]))
    out = pd.concat([out, pd.DataFrame(rows), pd.DataFrame([stats[x] for x in df["sketch_path"]])], axis=1)
    out.to_csv(DRIFT / "drift_features.csv", index=False)
    np.savez_compressed(DRIFT / "drift_embeddings.npz", pair_id=out["pair_id"].to_numpy(),
                        sketch=np.stack([vec[x] for x in df["sketch_path"]]), render=e["render"])
    print(out.groupby(["drift_split", "kind"])["label"].agg(["count", "mean"]).round(3).to_string())
    print(f"wrote {DRIFT}/  (now: python -m ops.retrain --eval-only)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--severity", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    main(a.severity, a.seed)
