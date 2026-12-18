"""Batch job: rebuild the chains of published shards (nlp.relink) and put the results on a private hub repo.

  python -m ngramsci.relink_job fetch  --corpus presse3 --root DIR
  python -m ngramsci.relink_job run    --corpus presse3 --root DIR --shards 0-15 --out-repo regicid/... [--text DIR]

Needs nothing but Slurm and the hub: inputs come from regicid/qcoref-<corpus>-work, results go to <out-repo>/<corpus>/
in one commit per job, so they can be read without access to the cluster. Nothing already published is touched.
Each shard carries its own check: the old order of the mentions must give back the published chains."""
import argparse
import collections
import json
import os
import random
import sys
import time

import pandas as pd

IN = {"mentions": "mentions/shard_{k:05d}.ner.parquet", "entities": "entities/shard_{k:05d}.parquet",
      "windows": "windows_k10/shard_{k:05d}.ner.jsonl.gz", "qwen": "qwen_k10/shard_{k:05d}.ner.jsonl.gz"}


KEYS = ["doc_id", "start_token", "end_token"]
FULL = {"lemonde"}                      # no private board on the hub: the whole files are published


def slim(entities, out):
    """The new chains only (same rows, same order as the published entities): 12% of the size, the account's private
    storage is limited. with_coref() gives the full table back."""
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pd.read_parquet(entities, columns=KEYS + ["COREF"]).to_parquet(out, index=False, compression="zstd", compression_level=12)
    return out


def with_coref(old_entities, coref, out):
    e, c = pd.read_parquet(old_entities), pd.read_parquet(coref)
    if len(e) != len(c) or not (e[KEYS].astype(str).to_numpy() == c[KEYS].astype(str).to_numpy()).all():
        raise ValueError(f"{coref}: not the rows of {old_entities}")
    e["COREF"] = c["COREF"].to_numpy(); os.makedirs(os.path.dirname(out), exist_ok=True)
    e.to_parquet(out + ".tmp", index=False); os.replace(out + ".tmp", out)


def retry(f, what, tries=10):
    for i in range(tries):
        try:
            return f()
        except Exception as e:
            if i == tries - 1:
                raise
            w = min(900, 30 * 2 ** i) * random.uniform(0.6, 1.4)
            print(f"{what}: {type(e).__name__} {str(e)[:160]}; retry in {w:.0f}s", flush=True); time.sleep(w)


def fetch(a):
    """Download the inputs and check every file against the repo listing (snapshot_download returns a partial folder
    without an error when the hub answers 429). Exits with an error when something is still missing."""
    os.environ["HF_HUB_DISABLE_XET"] = "1"                       # one API call less per file (1000 per 5 min per account)
    from concurrent.futures import ThreadPoolExecutor

    from huggingface_hub import HfApi, hf_hub_download
    repo, dst = f"regicid/qcoref-{a.corpus}-work", os.path.join(a.root, "in", a.corpus)
    info = retry(lambda: HfApi().repo_info(repo, repo_type="dataset", files_metadata=True), "listing")
    todo = {s.rfilename: s.size for s in info.siblings if s.rfilename.split("/")[0] in ("mentions", "entities", "windows_k10", "qwen_k10", "quotes")}
    have = lambda f: os.path.exists(os.path.join(dst, f)) and os.path.getsize(os.path.join(dst, f)) == todo[f]
    get = lambda f: have(f) or retry(lambda: hf_hub_download(repo, f, repo_type="dataset", revision=info.sha, local_dir=dst), f)
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(get, sorted(todo)))
    miss = [f for f in todo if not have(f)]
    print(f"FETCHED {a.corpus}: {len(todo) - len(miss)} / {len(todo)} files", flush=True)
    if miss:
        sys.exit(f"missing: {miss[:5]}")


def control(inp, extract):
    """Mentions whose published chain is not the one the old code gives (0: the inputs are those of the publication)."""
    from .nlp.coref import coref_ids
    from .nlp.windows import COREF_CATS
    from .textio import read_jsonl
    e = pd.read_parquet(inp["entities"], columns=["doc_id", "cat", "text", "prop", "COREF"])
    m = {d: g.sort_values("mid")["mid"].tolist() for d, g in pd.read_parquet(inp["mentions"], columns=["doc_id", "mid"]).groupby("doc_id")}
    wi, ou, bad = collections.defaultdict(list), collections.defaultdict(dict), 0
    for w in read_jsonl(inp["windows"]):
        wi[w["file"]].append(w)
    for r in read_jsonl(inp["qwen"]):
        if r.get("output") is not None:
            ou[r["file"]][r["w"]] = r["output"]
    for d, x in e.groupby("doc_id", sort=False):
        mids = m.get(d, [])
        if len(mids) != len(x):
            bad += len(x); continue
        rows = [(i, t, p, c) for i, k, t, p, c in zip(mids, x["cat"], x["text"], x["prop"], x["COREF"]) if k in COREF_CATS]
        cid, _ = coref_ids([r[0] for r in rows], wi[d], ou[d], {r[0]: r[1] for r in rows}, {r[0]: r[2] for r in rows}, extract)
        bad += sum(pd.isna(r[3]) or cid[r[0]] != int(r[3]) for r in rows)
    return bad


def run(a):
    from coreference import extract_predicted_COREF_ids_from_output as raw
    from huggingface_hub import CommitOperationAdd, HfApi

    from .gender import gendering
    from .gender.regender_book import regender_book
    from .nlp.relink import relink_shard
    from .stages import quote_links
    gendering.init_resources(os.path.join(a.root, "prenoms_clean.csv"), os.path.join(a.root, "occupations_clean.csv"))
    lo, hi = (int(x) for x in a.shards.split("-")); src = os.path.join(a.root, "in", a.corpus); dst = os.path.join(a.root, "out", a.corpus)
    failed = []
    for k in range(lo, hi + 1):
        stat = os.path.join(dst, f"stats/shard_{k:05d}.json")
        if os.path.exists(stat):
            continue
        memo = {}

        def extract(i, o):
            if (i, o) not in memo:
                memo[i, o] = raw(i, o)
            return memo[i, o]
        try:
            t0 = time.time(); inp = {n: os.path.join(src, p.format(k=k)) for n, p in IN.items()}
            out = {n: os.path.join(dst, f"{n}/shard_{k:05d}.parquet") for n in ("entities", "characters")}
            st = relink_shard(inp, out, extract, regender_book)
            st["control_mismatch"] = control(inp, extract)
            q = os.path.join(src, f"quotes/shard_{k:05d}.parquet")
            if a.text and os.path.exists(q):
                o = os.path.join(dst, f"quote_links/shard_{k:05d}.parquet"); os.makedirs(os.path.dirname(o), exist_ok=True)
                st["quotes"] = quote_links.run(k, {**inp, **out, "quotes": q, "text": os.path.join(a.text, f"shard_{k:05d}.jsonl.gz")},
                                               {"quote_links": o + ".tmp"}, gendering, None); os.replace(o + ".tmp", o)
            st["seconds"] = round(time.time() - t0)
            os.makedirs(os.path.dirname(stat), exist_ok=True)
            with open(stat, "w") as f:
                json.dump(st, f)
            print(k, json.dumps(st), flush=True)
        except Exception as e:
            failed.append(k); print(f"shard {k} FAILED: {type(e).__name__}: {str(e)[:300]}", flush=True)
    ent = "entities" if a.corpus in FULL else "coref"
    if ent == "coref":
        for k in range(lo, hi + 1):
            if k not in failed:
                slim(os.path.join(dst, f"entities/shard_{k:05d}.parquet"), os.path.join(dst, f"coref/shard_{k:05d}.parquet"))
    ops = [CommitOperationAdd(f"{a.corpus}/{d}/{f}", os.path.join(dst, d, f)) for k in range(lo, hi + 1) if k not in failed
           for d in (ent, "characters", "quote_links", "stats")
           for f in (f"shard_{k:05d}.parquet", f"shard_{k:05d}.json") if os.path.exists(os.path.join(dst, d, f))]
    if ops:
        time.sleep(random.uniform(0, a.jitter))
        retry(lambda: HfApi().create_commit(a.out_repo, repo_type="dataset", operations=ops,
                                            commit_message=f"{a.corpus} {a.shards}: {len(ops)} files"), "commit")
        print(f"PUBLISHED {a.corpus} {a.shards}: {len(ops)} files", flush=True)
    if failed:
        sys.exit(f"failed shards: {failed}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("what", choices=["fetch", "run"])
    p.add_argument("--corpus", required=True); p.add_argument("--root", required=True); p.add_argument("--shards")
    p.add_argument("--out-repo"); p.add_argument("--text"); p.add_argument("--jitter", type=float, default=60)
    a = p.parse_args(); {"fetch": fetch, "run": run}[a.what](a)
