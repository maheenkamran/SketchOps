"""Stage 3: build pairs.csv = (sketch, screenshot, label) rows for the scorer to learn from.
    python -m pipeline.make_pairs
Three kinds of pair:
  reference  sketch + the real screenshot of its own webpage            label 1 (automatic)
  mismatch   sketch + the real screenshot of ANOTHER webpage            label 0 (automatic)
             the other webpage is picked from the SAME split, so no screenshot is shared between splits
  agent      sketch + a page our agent built                             label from data/labels/render_labels.csv:
             the human label if a person checked it, otherwise Claude's label (label_source says which);
             "unsure" rows are left out. Renders of every prompt version in config.RENDER_VERSIONS are used
             (data/renders for v1, data/renders_v2 for v2 ...); prompt_version says which prompt made the page
Paths are relative to data/. Writes data/pairs/pairs.csv and reports/pairs.json."""
import json
import random

import pandas as pd
import yaml

from shared import config

DATA = config.ROOT / "data"
MANIFEST = DATA / "validated" / "manifest.csv"
SPLIT = DATA / "split" / "webpages.csv"
LABELS = DATA / "labels" / "render_labels.csv"
OUT = DATA / "pairs" / "pairs.csv"
REPORT = config.ROOT / "reports" / "pairs.json"


def _row(s, kind, render_path, label, key, label_source="auto", prompt_version=""):
    return dict(pair_id=f"{s.sketch_id}__{kind}__{key}", webpage_id=s.webpage_id, sketch_id=s.sketch_id,
                sketch_path=f"raw/{s.sketch_path}", render_path=render_path, source=s.source,
                kind=kind, label=int(label), label_source=label_source, split=s.split,
                prompt_version=prompt_version)


def auto_pairs(m, seed, n_mismatch):
    rng = random.Random(seed)
    refs = m[m["reference_png"] != ""].drop_duplicates("webpage_id")
    rows = []
    for s in m.itertuples():
        if s.reference_png:
            rows.append(_row(s, "reference", f"raw/{s.reference_png}", 1, s.webpage_id))
        others = sorted(refs.loc[(refs["split"] == s.split) & (refs["webpage_id"] != s.webpage_id), "webpage_id"])
        for w in rng.sample(others, min(n_mismatch, len(others))):
            rows.append(_row(s, "mismatch", f"raw/{refs.set_index('webpage_id').at[w, 'reference_png']}", 0, w))
    return rows


def final_labels(lab):
    """Human label wins when there is one (including "unsure", which drops the row); otherwise Claude's."""
    human = lab["human_label"].fillna("")
    lab = lab.assign(label=human.where(human != "", lab["claude_label"].fillna("")),
                     label_source=(human != "").map({True: "human", False: "claude"}))
    return lab[lab["label"].isin(["0", "1"])]


def agreement(lab):
    """How often the human agreed with Claude, on renders both labelled pass/fail."""
    both = lab[lab["human_label"].isin(["0", "1"]) & lab["claude_label"].isin(["0", "1"])]
    return dict(n_checked=len(both), agreement=round(float((both["human_label"] == both["claude_label"]).mean()), 3)
                if len(both) else None)


def read_labels():
    """The labels file; rows from before prompt versions were tracked are v1."""
    lab = pd.read_csv(LABELS, dtype=str, keep_default_na=False)
    if "prompt_version" not in lab:
        lab["prompt_version"] = "v1"
    lab["prompt_version"] = lab["prompt_version"].replace("", "v1")
    return lab


def read_renders():
    """renders.csv of every prompt version, with the folder each render lives in (relative to data/)."""
    parts = []
    for v in config.RENDER_VERSIONS:
        f = DATA / config.render_dir(v) / "renders.csv"
        if f.exists():
            r = pd.read_csv(f, dtype=str)[["sketch_id", "round", "render_png"]]
            parts.append(r.assign(prompt_version=v, render_path=config.render_dir(v) + "/" + r["render_png"]))
    cols = ["sketch_id", "round", "render_png", "prompt_version", "render_path"]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)


def agent_pairs(m):
    if not LABELS.exists():
        return []
    lab = final_labels(read_labels())
    keys = ["sketch_id", "prompt_version", "round"]
    r = read_renders().merge(lab[keys + ["label", "label_source"]], on=keys).merge(m, on="sketch_id")
    # v1 keeps its old pair ids (r1, r2) so earlier runs stay comparable; other versions add theirs (v2r1 ...)
    return [_row(x, "agent", x.render_path, x.label,
                 f"r{x.round}" if x.prompt_version == "v1" else f"{x.prompt_version}r{x.round}",
                 x.label_source, x.prompt_version)
            for x in r.itertuples()]


def main():
    p = yaml.safe_load((config.ROOT / "params.yaml").read_text())["pairs"]
    m = pd.read_csv(MANIFEST, dtype=str, keep_default_na=False).merge(pd.read_csv(SPLIT, dtype=str), on="webpage_id")
    pairs = pd.DataFrame(auto_pairs(m, p["seed"], p["mismatches_per_sketch"]) + agent_pairs(m))

    assert pairs["pair_id"].is_unique
    # leakage check: a screenshot of a real webpage may only appear in that webpage's split
    ref = pairs[pairs["kind"] != "agent"].copy()
    ref["shot_split"] = ref["render_path"].map(
        pairs[pairs["kind"] == "reference"].drop_duplicates("render_path").set_index("render_path")["split"])
    assert (ref["shot_split"].isna() | (ref["shot_split"] == ref["split"])).all(), "screenshot shared across splits"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(OUT, index=False)
    report = pairs.groupby(["split", "kind"])["label"].agg(["count", "mean"]).round(3)
    out = {f"{s}/{k}": dict(n=int(r["count"]), pass_rate=r["mean"]) for (s, k), r in report.iterrows()}
    agent = pairs[pairs["kind"] == "agent"]
    for v, g in agent.groupby("prompt_version"):  # how many labelled renders each prompt version contributes
        out[f"agent_{v}"] = dict(n=len(g), pass_rate=round(float(g["label"].mean()), 3))
    if LABELS.exists():
        lab = read_labels()
        out["render_labels"] = agreement(lab)
        for v, g in lab.groupby("prompt_version"):
            out[f"render_labels_{v}"] = agreement(g)
    REPORT.write_text(json.dumps(out, indent=2))
    print(report)


if __name__ == "__main__":
    main()
