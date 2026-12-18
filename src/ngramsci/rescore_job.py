"""Batch jobs: tone scores (portrayal_all) after the chain fix, scoring again only the passages that changed.

  fetch  published scores of a corpus (with --relinked also the rebuilt entities made on another cluster; waits for them)
  prep   CPU: build the passages of the old and the new chains; a passage whose model input is the same keeps its score
  score  GPU: score the others, merge, put the result on the hub

The model input (portrayal.build_input) is the whole key: same text, same marks, same score. Controls: the old chains
must give back the published rows (an article where they do not is scored again in full), and CHECK kept passages per
shard are scored again and compared with the published score. The passages are article text: they stay under --root."""
import argparse
import json
import os
import random
import re
import sys
import time

import numpy as np
import pandas as pd

from .relink_job import FULL, retry, with_coref

PARAMS = {"exclude_possessive": True, "score_all": True, "min_mentions": 1}
REVISION = "678e23cc21ff9026f5a183ef7905ee5a0ac119d3"
P = ["p_pertinent", "p_journaliste"] + [f"p_{h}_{c}" for h in ("valence", "extremisme", "dynamique") for c in ("neg", "zero", "pos")]
CHECK = 50


class Ctx:
    def p(self, stage, key, default=None):
        return PARAMS.get(key, default)


class Capture:
    """Stands in for the scorer: keeps the passages portrayal.run builds, returns empty scores."""
    revision = None

    def __init__(self, surnames):
        self.surnames, self.rows = surnames, []

    def score(self, rows, batch=64):
        self.rows = rows; n = float("nan")
        return [{"pertinent": n, "journaliste": n, "valence": [n] * 3, "extremisme": [n] * 3, "dynamique": [n] * 3}] * len(rows)


def passages(k, text, mentions, entities, surnames, tmp):
    """(rows as in portrayal_all without the scores, passages, model inputs)"""
    from .portrayal import build_input
    from .stages import portrayal
    cap = Capture(surnames)
    portrayal.run(k, {"text": text, "mentions": mentions, "entities": entities}, {"portrayal": tmp}, cap, Ctx())
    df = pd.read_parquet(tmp); os.remove(tmp)
    return df, cap.rows, [build_input(r, re.compile(r["pattern"]))[0] for r in cap.rows]


def prep_shard(k, text, mentions, old_e, new_e, stored, out, surnames):
    st = pd.read_parquet(stored)
    o, _, oi = passages(k, text, mentions, old_e, surnames, out + ".o.tmp")
    n, rows, ni = passages(k, text, mentions, new_e, surnames, out + ".n.tmp")
    if not len(n):
        n.to_parquet(out, index=False); return {"rows": 0, "todo": 0}
    sig = lambda d: d.groupby("doc_id", sort=False)[["chain", "sent"]].apply(lambda g: tuple(map(tuple, g.to_numpy().tolist()))).to_dict() if len(d) else {}
    so, ss = sig(o), sig(st); bad = {d for d in set(so) | set(ss) if so.get(d) != ss.get(d)}
    known = {}                                                 # input -> row of the published file that has its score
    if len(o):
        good = ~o["doc_id"].isin(bad).to_numpy()
        # same articles, same order inside an article; articles are matched by id
        rank = lambda d: d.groupby("doc_id", sort=False).cumcount()
        v = o[["doc_id"]].assign(r=rank(o)).merge(st[["doc_id"]].assign(r=rank(st), old_row=range(len(st))), on=["doc_id", "r"], how="left")["old_row"].to_numpy()
        ok = st[P].notna().all(axis=1).to_numpy()
        known = {(d, t): int(v[i]) for i, (d, t) in enumerate(zip(o["doc_id"], oi)) if good[i] and ok[int(v[i])]}
    got = [known.get(x) for x in zip(n["doc_id"], ni)]
    todo = [i for i, g in enumerate(got) if g is None]; kept = [i for i, g in enumerate(got) if g is not None]
    sp = st[P].to_numpy(dtype=float) if len(st) else np.zeros((0, len(P)))
    n[P] = np.array([sp[g] if g is not None else [np.nan] * len(P) for g in got], dtype=float)
    n["old_row"] = [-1 if g is None else g for g in got]
    check = sorted(random.Random(k).sample(kept, min(CHECK, len(kept))))
    ix = todo + check
    pd.DataFrame({"row": ix, "check": [False] * len(todo) + [True] * len(check), **{c: [rows[i][c] for i in ix] for c in ("title", "passage", "pattern")}}
                 ).to_parquet(out + ".todo", index=False)
    n.to_parquet(out + ".tmp", index=False); os.replace(out + ".tmp", out)
    return {"rows": len(n), "old_rows": len(st), "todo": len(todo), "articles": len(ss), "articles_not_reproduced": len(bad)}


def score_shard(pre, out, scorer, batch=256):
    n = pd.read_parquet(pre); st = {"rows": len(n)}
    if len(n):
        t = pd.read_parquet(pre + ".todo")
        r = scorer.score(t[["title", "passage", "pattern"]].to_dict("records"), batch=batch) if len(t) else []
        v = np.array([[x["pertinent"], x["journaliste"], *x["valence"], *x["extremisme"], *x["dynamique"]] for x in r], dtype=float).reshape(-1, len(P))
        c = t["check"].to_numpy(dtype=bool); full = n[P].to_numpy(dtype=float, copy=True)
        if c.any():
            a, b = full[t["row"][c]], v[c]
            st.update(checked=int(c.sum()), check_max_diff=round(float(np.abs(a - b).max()), 4),
                      check_same_tone=round(float((a[:, 2:5].argmax(1) == b[:, 2:5].argmax(1)).mean()), 4))
        full[t["row"][~c]] = v[~c]; n[P] = full
        st.update(todo=int((~c).sum()), missing=int(np.isnan(full).any(1).sum()))
    os.makedirs(os.path.dirname(out), exist_ok=True); n.to_parquet(out + ".tmp", index=False); os.replace(out + ".tmp", out)
    return st


def publishable(full, out, corpus):
    """float32 (the scorer's precision). Outside FULL the kept scores are left empty: they are in the published
    portrayal_all of the corpus, row old_row."""
    n = pd.read_parquet(full); os.makedirs(os.path.dirname(out), exist_ok=True)
    if len(n):
        n[P] = n[P].astype("float32")
        if corpus not in FULL:
            n.loc[n["old_row"] >= 0, P] = np.nan
    n.to_parquet(out, index=False, compression="zstd", compression_level=12)
    return out


def text_file(d, k):
    return next(p for p in (os.path.join(d, f"shard_{k:05d}{x}") for x in (".jsonl.gz", ".parquet")) if os.path.exists(p))


def fetch(a):
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    from concurrent.futures import ThreadPoolExecutor

    from huggingface_hub import HfApi, hf_hub_download
    def pull(repo, want, dst, strip=""):
        info = retry(lambda: HfApi().repo_info(repo, repo_type="dataset", files_metadata=True), "listing")
        todo = {s.rfilename: s.size for s in info.siblings if s.rfilename.startswith(tuple(want))}
        have = lambda f: os.path.exists(os.path.join(dst, f)) and os.path.getsize(os.path.join(dst, f)) == todo[f]
        get = lambda f: have(f) or retry(lambda: hf_hub_download(repo, f, repo_type="dataset", revision=info.sha, local_dir=dst), f)
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(get, sorted(todo)))
        miss = [f for f in todo if not have(f)]
        print(f"FETCHED {repo} {want}: {len(todo) - len(miss)} / {len(todo)}", flush=True)
        if miss or not todo:
            sys.exit(f"missing: {miss[:5]}")
    src = os.path.join(a.root, "in", a.corpus)
    pull(f"regicid/qcoref-{a.corpus}-work", ["portrayal_all/"] + (["mentions/", "entities/"] if a.relinked else []), src)
    if a.relinked:
        while True:
            n = sum(s.rfilename.startswith(f"{a.corpus}/stats/") for s in
                    retry(lambda: HfApi().repo_info(a.out_repo, repo_type="dataset"), "listing").siblings)
            if n >= a.relinked:
                break
            print(f"{n} / {a.relinked} rebuilt shards on the hub, waiting", flush=True); time.sleep(600)
        pull(a.out_repo, [f"{a.corpus}/coref/"], os.path.join(a.root, "out")); new = os.path.join(a.root, "out", a.corpus)
        for f in sorted(os.listdir(os.path.join(new, "coref"))):
            with_coref(os.path.join(src, "entities", f), os.path.join(new, "coref", f), os.path.join(new, "entities", f))


def prep(a):
    from .stages.portrayal import Surnames
    sn = Surnames.from_json(os.path.join(os.path.dirname(__file__), "..", "..", "data", "surnames.json"))
    lo, hi = map(int, a.shards.split("-")); src, new = os.path.join(a.root, "in", a.corpus), os.path.join(a.root, "out", a.corpus)
    d = os.path.join(a.root, "prep", a.corpus); os.makedirs(d, exist_ok=True); failed = []
    for k in range(lo, hi + 1):
        s = f"shard_{k:05d}"
        if os.path.exists(os.path.join(d, s + ".json")):
            continue
        try:
            t = time.time()
            r = prep_shard(k, text_file(a.text, k), f"{src}/mentions/{s}.ner.parquet", f"{src}/entities/{s}.parquet", f"{new}/entities/{s}.parquet",
                           os.path.join(a.scores or f"{src}/portrayal_all", s + ".parquet"), os.path.join(d, s + ".parquet"), sn)
            r["prep_seconds"] = round(time.time() - t)
            with open(os.path.join(d, s + ".json"), "w") as f:
                json.dump(r, f)
            print(k, json.dumps(r), flush=True)
        except Exception as e:
            failed.append(k); print(f"shard {k} FAILED: {type(e).__name__}: {str(e)[:300]}", flush=True)
    if failed:
        sys.exit(f"failed shards: {failed}")


def score(a):
    from huggingface_hub import CommitOperationAdd, HfApi

    from .portrayal import HUB, Scorer
    sc = retry(lambda: Scorer.from_hub(HUB, seeds=[0], revision=REVISION), "model"); print("device", sc.dev, flush=True)
    lo, hi = map(int, a.shards.split("-")); d, new = os.path.join(a.root, "prep", a.corpus), os.path.join(a.root, "out", a.corpus); bad = []
    for b in range(lo, hi + 1, 32):
        ops = []
        for k in range(b, min(b + 31, hi) + 1):
            s = f"shard_{k:05d}"; out, js = f"{new}/portrayal_all/{s}.parquet", f"{new}/stats_portrayal/{s}.json"
            if not os.path.exists(js):
                try:
                    t = time.time(); st = {**json.load(open(f"{d}/{s}.json")), **score_shard(f"{d}/{s}.parquet", out, sc), "gpu_seconds": 0}
                    st["gpu_seconds"] = round(time.time() - t, 1); os.makedirs(os.path.dirname(js), exist_ok=True)
                    with open(js, "w") as f:
                        json.dump(st, f)
                    print(k, json.dumps(st), flush=True)
                except Exception as e:
                    bad.append(k); print(f"shard {k} FAILED: {type(e).__name__}: {str(e)[:300]}", flush=True); continue
            kind = "portrayal_all" if a.corpus in FULL else "portrayal_delta"
            ops += [CommitOperationAdd(f"{a.corpus}/{kind}/{s}.parquet", publishable(out, f"{new}/publish/{kind}/{s}.parquet", a.corpus)), CommitOperationAdd(f"{a.corpus}/stats_portrayal/{s}.json", js)]
        if ops:
            retry(lambda: HfApi().create_commit(a.out_repo, repo_type="dataset", operations=ops, commit_message=f"{a.corpus} tone {b}: {len(ops)} files"), "commit")
            print(f"PUBLISHED {a.corpus} tone from {b}: {len(ops)} files", flush=True)
    if bad:
        sys.exit(f"failed shards: {bad}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("what", choices=["fetch", "prep", "score"])
    p.add_argument("--corpus", required=True); p.add_argument("--root", required=True); p.add_argument("--shards"); p.add_argument("--text")
    p.add_argument("--scores"); p.add_argument("--relinked", type=int, default=0); p.add_argument("--out-repo", default="regicid/qcoref-relink-work")
    a = p.parse_args(); {"fetch": fetch, "prep": prep, "score": score}[a.what](a)
