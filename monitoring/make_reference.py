import xgboost  
import argparse
import json

import numpy as np
import pandas as pd

from monitoring.drift import REFERENCE, sketch_stats
from pipeline import train
from pipeline.featurize import FEATURES
from shared import config

DATA = config.ROOT / "data"
SK = ["sk_brightness", "sk_contrast", "sk_ink", "sk_aspect"]


def build(include_drift: bool = False) -> dict:
    from scoring import trained_score

    df, s, r = train.load()
    keep = ((df["kind"] == "agent") & df["split"].isin(["train", "val"])).to_numpy()
    parts = [(df[keep], s[keep], r[keep])]
    sketch_files = list(df.loc[keep, "sketch_path"].drop_duplicates())
    stats = [sketch_stats((DATA / p).read_bytes()) for p in sketch_files]

    if include_drift:
        from ops.retrain import load_drift

        ddf, ds, dr = load_drift()
        k = ((ddf["kind"] == "agent") & (ddf["drift_split"] == "drift_train")).to_numpy()
        parts = [(ddf[k], ds[k], dr[k])] 
        stats = [sketch_stats((DATA / p).read_bytes()) for p in ddf.loc[k, "sketch_path"].drop_duplicates()]
        
    m = trained_score.load()
    ref = {f: [] for f in FEATURES + ["probability"]}
    for d, se, re in parts:
        X = train.build_X(d, se, re, m["uses_embeddings"])
        ref["probability"] += m["model"].predict_proba(X)[:, 1].round(4).tolist()
        for f in FEATURES:
            ref[f] += d[f].round(4).tolist()
    for k in SK: 
        ref[k] = [round(x[k], 4) for x in stats]
    ref["_meta"] = dict(champion_version=int(m["version"]), n_requests=len(ref["probability"]),
                        n_sketches=len(stats), include_drift=include_drift)
    return ref


def main_build(include_drift: bool = False) -> dict:
    ref = build(include_drift)
    REFERENCE.write_text(json.dumps(ref))
    print(f"wrote {REFERENCE}: {ref['_meta']}")
    return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drift", action="store_true")
    main_build(ap.parse_args().drift)


if __name__ == "__main__":
    main()
