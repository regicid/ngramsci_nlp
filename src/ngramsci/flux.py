"""Daily processing of the newest articles (press, radio, later TV): `ngramsci daily`.

Source: the Hugging Face buckets that saclay ("gallica") fills every 15-30 min with the new end of each scrape CSV
(`scripts/envoyer_lots.py` in stage-mids): <prefix>/<media>/<media>__<start>-<end>.csv.gz, a raw byte range of the
CSV (columns id,url,titre,auteur,date,section,free,contenu, no header), kept 7 days. Press: corto2corto/transfert-presse
(media = outlet); radio: corto2corto/transfert-radio (media = radio_<station>, one row per hour, no url).

One `daily` run, on the site that does the work (cca), idempotent, meant for a scheduler (scrontab, cron, or the
self-resubmitting Slurm job of `--resubmit`):
  1. ingest: every lot of the bucket not received yet -> rows not seen yet (doc_id), dated after --min-days ago, not
     from an excluded outlet -> a new *day dir* <flux>/<corpus>/<YYYY-MM-DD>/text/shard_*.jsonl.gz (private, on disk;
     the text never goes back to the hub);
  2. for every day dir of the last --catchup days that is not finished and has no job in the queue: submit the chain of
     Slurm jobs that runs the stages in fused mode (`ngramsci run`, no hub board, no claims), consecutive stages on the
     same partition in one job, each stage in its own env; the last job publishes the public outputs of the day to
     --publish-repo under <corpus>/<day>/ and writes PUBLISHED. A day is tried at most --max-tries times.
State (all under <flux>/<corpus>/): received.txt (bucket paths taken), seen_ids.txt, days/<day>/{text,...,tries,
PUBLISHED}, a mkdir lock against two runs at once."""
from __future__ import annotations

import csv
import datetime as dt
import gzip
import io
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from . import stage as S

csv.field_size_limit(sys.maxsize)
COLS = ["id", "url", "titre", "auteur", "date", "section", "free", "contenu"]
DEFAULT_STAGES = ["parse_ner", "quotes", "qwen", "assemble", "quote_links", "portrayal"]


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


# ---------------------------------------------------------------------------------------------------- ingest
def doc_id(media: str, i: str, strip: str) -> str:
    m = media[len(strip):] if strip and media.startswith(strip) else media
    return i if i.startswith(m + "_") else f"{m}_{i}"            # radio ids are already rtl_20261118_08


def rows_of_lot(path: str):
    with gzip.open(path, "rb") as g:
        for r in csv.reader(io.TextIOWrapper(g, encoding="utf-8", errors="replace", newline="")):
            if len(r) == len(COLS) and r[0] != "id":
                yield dict(zip(COLS, r))


def ingest(corpus, flux_dir: str, day: str, chunk: int, min_days: int, exclude: set[str], title: bool,
           cache: str, api=None) -> list[str]:
    """New lots -> rows -> shards of the day dir. Returns the shard paths written."""
    from huggingface_hub import HfApi
    api = api or HfApi()
    src = corpus.source
    bucket, prefix, strip = src["bucket"], src.get("prefix", "lots"), src.get("media_prefix", "")
    base = Path(flux_dir, corpus.name)
    received_f, seen_f = base / "received.txt", base / "seen_ids.txt"
    received = set(received_f.read_text().split()) if received_f.exists() else set()
    seen = set(seen_f.read_text().split()) if seen_f.exists() else set()
    lots = sorted((f for f in api.list_bucket_tree(bucket, prefix=f"{prefix}/", recursive=True)
                   if f.path.endswith(".csv.gz") and getattr(f, "size", None)), key=lambda f: f.path)
    new = [f for f in lots if f.path not in received]
    log(f"{corpus.name}: {len(lots)} lots in {bucket}, {len(new)} new")
    cut = (dt.date.fromisoformat(day) - dt.timedelta(days=min_days)).isoformat()
    rows, taken, stats = {}, [], {"rows": 0, "seen": 0, "old": 0, "excluded": 0, "empty": 0}
    os.makedirs(cache, exist_ok=True)
    want = []
    for f in new:
        media = f.path.split("/")[-2]
        if media in exclude or media[len(strip):] in exclude:
            stats["excluded"] += 1; taken.append(f.path)
        else:
            want.append(f)
    if want:                                                        # one call for all lots (one per lot: ~2 s each)
        t = time.time()
        api.download_bucket_files(bucket, [(f.path, os.path.join(cache, os.path.basename(f.path))) for f in want])
        log(f"downloaded {len(want)} lots ({sum(f.size for f in want) / 1e6:.0f} MB) in {time.time() - t:.0f}s")
    for f in want:
        media = f.path.split("/")[-2]
        local = os.path.join(cache, os.path.basename(f.path))
        if not os.path.exists(local) or os.path.getsize(local) != f.size:
            log(f"size mismatch for {f.path}: will retry next run"); continue
        for r in rows_of_lot(local):
            stats["rows"] += 1
            d = doc_id(media, r["id"], strip)
            date = (r["date"] or "")[:10]
            text = f"{r['titre']}///{r['contenu']}" if title else f"///{r['contenu']}"
            if d in seen or d in rows:
                stats["seen"] += 1
            elif not date or date < cut:
                stats["old"] += 1
            elif len(r["contenu"].strip()) < 4:
                stats["empty"] += 1
            else:
                m = media[len(strip):] if strip and media.startswith(strip) else media
                rows[d] = {"doc_id": d, "id": r["id"], "media": m, "url": r["url"], "date": r["date"],
                           "section": r["section"], "title": r["titre"], "text": text}
        os.remove(local); taken.append(f.path)
    log(f"{corpus.name}: {stats}, {len(rows)} new documents")
    out = []
    if rows:
        tdir = base / "days" / day / "text"; tdir.mkdir(parents=True, exist_ok=True)
        k0 = len(list(tdir.glob("shard_*.jsonl.gz")))              # a second run the same day adds shards
        docs = sorted(rows.values(), key=lambda r: (r["media"], r["date"]))
        for j in range(0, len(docs), chunk):
            p = tdir / f"shard_{k0 + j // chunk:05d}.jsonl.gz"
            with gzip.open(f"{p}.tmp", "wt", encoding="utf-8") as g:
                for r in docs[j:j + chunk]:
                    g.write(json.dumps(r, ensure_ascii=False) + "\n")
            os.replace(f"{p}.tmp", p); out.append(str(p))
        with open(base / "days" / day / "shards.tsv", "a") as t:
            for p in out:
                t.write(f"{Path(p).name}\t{time.strftime('%F %T')}\n")
    with open(seen_f, "a") as s:                                    # after the shards: a crash re-ingests, never loses
        s.writelines(d + "\n" for d in rows)
    with open(received_f, "a") as s:
        s.writelines(p + "\n" for p in taken)
    return out


# ---------------------------------------------------------------------------------------------------- chain
def day_shards(ddir: Path) -> list[int]:
    return sorted(int(p.name[6:11]) for p in (ddir / "text").glob("shard_*.jsonl.gz"))


def finished(ddir: Path, stages, layout) -> bool:
    from .store import DiskStore
    ks = set(day_shards(ddir))
    st = DiskStore(str(ddir), layout)
    return bool(ks) and all(ks <= st.done(S.get(n).done_output) for n in stages)


def groups(site, stages):
    """Consecutive stages on the same partition share a job: [(partition, [stage, ...]), ...]."""
    out = []
    for n in stages:
        pn = (site.stages.get(n) or [None])[0]
        if pn is None or pn not in site.partitions:
            raise SystemExit(f"site {site.name} has no partition for {n} (sites file: stages.{n})")
        if out and out[-1][0] == pn:
            out[-1][1].append(n)
        else:
            out.append((pn, [n]))
    return out


def render_job(site, corpus_file, sites_file, ddir: Path, part, stages, name, publish_cmd=None) -> str:
    from .launch import activation
    shards = ",".join(map(str, day_shards(ddir)))
    lines = ["#!/bin/bash", f"#SBATCH --job-name={name}", f"#SBATCH --output={site.logs}/%x_%j.out"]
    lines += [f"#SBATCH {o}" for o in part.sbatch]
    lines += ["set -eo pipefail", site.pre or "", f"cd {site.code}",
              'echo "node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"']
    for n in stages:
        lines += [f"echo \"== {n} $(date +%T)\"", "(",
                  activation(site, S.get(n).env),
                  f"export PYTHONPATH={site.code}/src:${{PYTHONPATH:-}} NGRAMSCI_SITE={site.name} NGRAMSCI_SITES={sites_file} PYTHONUNBUFFERED=1",
                  f"python -m ngramsci.cli run --corpus {corpus_file} --stages {n} --root {ddir} --shards {shards}",
                  ")"]
    if publish_cmd:
        lines += ['echo "== publish $(date +%T)"', publish_cmd]
    return "\n".join(lines) + "\n"


def queued_names(site) -> list[str]:
    r = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%j"], capture_output=True, text=True)
    return r.stdout.split()


def submit_chain(site, corpus, corpus_file, sites_file, ddir: Path, stages, publish_repo, env_publish, dry=False):
    tag = f"ngd-{corpus.name}-{ddir.name}"
    jobs = groups(site, stages)
    os.makedirs(site.logs, exist_ok=True)
    prev, ids = None, []
    for j, (pn, sts) in enumerate(jobs):
        pub = None
        if j == len(jobs) - 1 and publish_repo:
            pub = (f"( {env_publish}\n  export PYTHONPATH={site.code}/src:${{PYTHONPATH:-}}\n"
                   f"  python -m ngramsci.cli daily-publish --corpus {corpus_file} --day-dir {ddir} --repo {publish_repo} )")
        script = render_job(site, corpus_file, sites_file, ddir, site.partitions[pn], sts, f"{tag}-{j}", pub)
        path = ddir / f"job_{j}.sh"; path.write_text(script)
        if dry:
            print(f"----- {path}\n{script}"); continue
        cmd = ["sbatch", "--parsable"] + ([f"--dependency=afterok:{prev}", "--kill-on-invalid-dep=yes"] if prev else []) + [str(path)]
        prev = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip().split(";")[0]
        ids.append(prev)
    if ids:
        log(f"{ddir.name}: submitted {' -> '.join(f'{i}({pn})' for i, (pn, _) in zip(ids, jobs))}")
    return ids


def publish_day(corpus, ddir: Path, repo: str):
    """Public outputs of the day -> <repo>/<corpus>/<day>/... (never text or tokens)."""
    from huggingface_hub import HfApi
    S.load_all()
    pats = sorted({os.path.dirname(o.path(0, corpus.layout)) for st in S.REGISTRY.values() for o in st.outputs if not o.private})
    allow = [f"{d}/*" for d in pats if (ddir / d).is_dir()]
    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(ddir), path_in_repo=f"{corpus.name}/{ddir.name}",
                      allow_patterns=allow, commit_message=f"{corpus.name} {ddir.name}")
    (ddir / "PUBLISHED").write_text(time.strftime("%F %T\n") + ",".join(map(str, day_shards(ddir))) + "\n")
    log(f"published {allow} -> {repo}/{corpus.name}/{ddir.name}")


def resubmit(site, argv: list[str], at: str, partition: str):
    """Submit this same `daily` command as a small Slurm job that starts tomorrow at `at` (HH:MM): a scheduler for
    clusters without cron. The job resubmits itself again at its end."""
    from .launch import activation
    part = site.partitions[partition]
    when = (dt.datetime.combine(dt.date.today() + dt.timedelta(days=1), dt.time.fromisoformat(at))).strftime("%Y-%m-%dT%H:%M")
    s = ["#!/bin/bash", "#SBATCH --job-name=ngd-scheduler", f"#SBATCH --output={site.logs}/%x_%j.out"]
    s += [f"#SBATCH {o}" for o in part.sbatch if not o.startswith("--time")] + ["#SBATCH --time=02:00:00"]
    s += [site.pre or "", activation(site, "flux"), f"export PYTHONPATH={site.code}/src:${{PYTHONPATH:-}}", f"cd {site.code}",
          "python -m ngramsci.cli " + " ".join(shlex.quote(a) for a in argv)]
    path = Path(site.work, "launch", "ngd-scheduler.sh"); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(s) + "\n")
    if "ngd-scheduler" in queued_names(site):
        log("a scheduler job is already queued: not adding another"); return
    out = subprocess.run(["sbatch", "--parsable", f"--begin={when}", str(path)], capture_output=True, text=True, check=True)
    log(f"next run: job {out.stdout.strip()} at {when}")


def daily(corpus, corpus_file, site, sites_file, flux_dir, stages=None, day=None, chunk=5000, min_days=10,
          exclude=(), title=True, catchup=7, max_tries=3, publish_repo=None, env_publish="", dry=False, no_ingest=False):
    S.load_all()
    stages = stages or DEFAULT_STAGES
    day = day or dt.date.today().isoformat()
    base = Path(flux_dir, corpus.name); (base / "days").mkdir(parents=True, exist_ok=True)
    lock = base / "lock"
    try:
        lock.mkdir()
    except FileExistsError:
        if time.time() - lock.stat().st_mtime < 6 * 3600:
            log(f"another run holds {lock}: exiting"); return
        log(f"stale lock {lock}: taking it")
    try:
        if not no_ingest:
            ingest(corpus, flux_dir, day, chunk, min_days, set(exclude), title, os.path.join(site.work, "cache", "flux"))
        q = queued_names(site) if not dry else []
        cut = (dt.date.fromisoformat(day) - dt.timedelta(days=catchup)).isoformat()
        for ddir in sorted(p for p in (base / "days").iterdir() if p.is_dir() and p.name >= cut):
            ks = day_shards(ddir)
            pub = ddir / "PUBLISHED"
            if not ks or (pub.exists() and pub.read_text().split("\n")[1:2] == [",".join(map(str, ks))]):
                continue                                              # published with every shard it has now
            if any(n.startswith(f"ngd-{corpus.name}-{ddir.name}-") for n in q):
                log(f"{ddir.name}: jobs in the queue"); continue
            tries = int((ddir / "tries").read_text()) if (ddir / "tries").exists() else 0
            if tries >= max_tries:
                log(f"{ddir.name}: NOT FINISHED after {tries} tries, giving up (see {site.logs}/ngd-{corpus.name}-{ddir.name}-*)"); continue
            if submit_chain(site, corpus, corpus_file, sites_file, ddir, stages, publish_repo, env_publish, dry) and not dry:
                (ddir / "tries").write_text(str(tries + 1))
    finally:
        lock.rmdir()
