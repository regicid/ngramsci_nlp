"""Add the articles we classified with regicid/bert-rubriques outside n-gramsci/rubriques-presse (the 30/06/2026 cut) to
that dataset, on cca:
  python explorer/rubriques_update.py build    -> <W>/rubriques_update/rubriques_presse.parquet (+ added.parquet, report)
  python explorer/rubriques_update.py upload   one commit to n-gramsci/rubriques-presse (parquet + README)
Sources, in priority order: the 22 Nov run on every web outlet after the cut (rubriques_new2026), the politique
extension (recent2026), <W>/{lemonde,presse3..6}_rub/classified.parquet (articles the rubriques-presse join did not find). Key (media, id): presse corpora from the text shards (media, id, date fields),
Le Monde through the saclay id<->url table (lemonde_rub/url_id.tsv.gz). Rows whose key is already in the dataset are
dropped (the existing row wins). Same schema, probabilities rounded to 3 decimals like the existing rows; date is the
day (YYYY-MM-DD) from our text shards, not the outlet's timestamp."""
import glob, gzip, json, os, sys
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq

W = "/sps/humanum/home/bdecourson/ngramsci_work"; O = f"{W}/rubriques_update"
REPO = "n-gramsci/rubriques-presse"
DEST = os.environ.get("RUB_DEST", "regicid/rubriques-presse")   # n-gramsci is at its private storage limit (2026-11-30)
LABELS = ["culture", "international", "politique", "société", "sport", "économie"]
PRESSE = ["presse3", "presse4", "presse5", "presse6"]
REC = "/sps/humanum/home/bdecourson/qcoref/student/pol/recent2026"
NEW = "/sps/humanum/home/bdecourson/rubriques_new2026"


def loaders(c):
    """new2026: every article of the 32 web outlets, 1 Jul - 23 Nov 2026 (cca run of 22 Nov, in_/out_*.parquet);
    recent2026: the politique-corpus extension of 21 Nov (1 Jul - 21 Nov). doc_id = media_id."""
    if c == "new2026":
        cl = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{NEW}/out_*.parquet"))])
        k = pd.concat([pd.read_parquet(f, columns=["doc_id", "media", "date"]) for f in sorted(glob.glob(f"{NEW}/in_*.parquet"))])
    else:
        cl = pd.read_parquet(f"{REC}_rubriques.parquet")
        k = pd.read_parquet(f"{REC}.parquet", columns=["doc_id", "media", "date"])
    k["id"] = [d[len(m) + 1:] for d, m in zip(k.doc_id, k.media)]
    k["date"] = k.date.astype(str).str[:10]
    return cl, k


def keys_presse(c, ids):
    rows = []
    for f in sorted(glob.glob(f"{W}/private/{c}/text/shard_*.jsonl.gz")):
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                if d["doc_id"] in ids:
                    rows.append((d["doc_id"], str(d["id"]), d["media"], (d.get("date") or "")[:10]))
    return pd.DataFrame(rows, columns=["doc_id", "id", "media", "date"])


def keys_lemonde(ids):
    t = pd.concat([pd.read_parquet(f, columns=["doc_id", "url"])
                   for f in glob.glob("/sps/humanum/home/bdecourson/qcoref/lemonde/text/shard_*.parquet")])
    u = pd.read_csv(f"{W}/lemonde_rub/url_id.tsv.gz", sep="\t", names=["id", "url", "date"], dtype={"id": str}, quoting=3)
    m = t[t.doc_id.isin(ids)].merge(u.drop_duplicates("url"), on="url").drop_duplicates("doc_id")
    return m.assign(media="le_monde")[["doc_id", "id", "media", "date"]]


def build():
    from huggingface_hub import hf_hub_download
    os.makedirs(O, exist_ok=True)
    src = hf_hub_download(REPO, "rubriques_presse.parquet", repo_type="dataset")
    old = pq.read_table(src)
    have = set(zip(old.column("media").to_pylist(), old.column("id").to_pylist()))
    print("existing rows", old.num_rows, flush=True)
    parts = []
    for c in ["new2026", "recent2026", "lemonde"] + PRESSE:     # first source wins on a duplicate key
        if c in ("new2026", "recent2026"):
            cl, k = loaders(c)
        else:
            cl = pd.read_parquet(f"{W}/{c}_rub/classified.parquet")
            k = keys_lemonde(set(cl.doc_id)) if c == "lemonde" else keys_presse(c, set(cl.doc_id))
        d = cl.merge(k, on="doc_id")
        new = ~pd.Series([(m, i) in have for m, i in zip(d.media, d.id)], index=d.index)
        print(c, "classified", len(cl), "with a key", len(d), "already in the dataset", int((~new).sum()), flush=True)
        parts.append(d[new].assign(run=c))
    a = pd.concat(parts).drop_duplicates(["media", "id"])
    junk = (a.date != "") & ~a.date.str.match(r"\d{4}-\d{2}-\d{2}")       # CSV header lines read as articles (date « date_publi »)
    print("dropped (not an article):", a[junk][["media", "id", "date"]].to_dict("records"), flush=True)
    a = a[~junk]
    p = a[[f"p_{l}" for l in LABELS]].to_numpy(np.float32)
    a["rubrique"] = [LABELS[i] for i in p.argmax(1)]
    a["score"] = p.max(1).round(3)
    for l in LABELS:
        a[f"p_{l}"] = a[f"p_{l}"].astype(np.float32).round(3)
    a.to_parquet(f"{O}/added.parquet", index=False)
    print("added", len(a), "\nby media x year:\n",
          a.groupby(["media", a.date.str[:4]]).size().unstack(0).fillna(0).astype(int).to_string(), flush=True)
    new = pa.Table.from_pandas(a[old.schema.names], schema=old.schema, preserve_index=False)
    t = pa.concat_tables([old, new])
    t = t.take(pa.compute.sort_indices(t, [("media", "ascending")]))   # stable: existing order kept within an outlet
    pq.write_table(t, f"{O}/rubriques_presse.parquet", compression="zstd", row_group_size=1_000_000)
    chk = pq.ParquetFile(f"{O}/rubriques_presse.parquet")
    assert chk.metadata.num_rows == old.num_rows + len(a) and chk.schema_arrow.equals(old.schema)
    print("BUILD DONE", chk.metadata.num_rows, "rows", flush=True)


def readme_note(a):
    late = a.date >= "2026-07-01"
    full = a[a.run == "new2026"].date.max()                      # the run on every web outlet ends here
    early = a[~late & (a.date != "")].groupby("media").agg(n=("date", "size"), y0=("date", "min"), y1=("date", "max"))
    early = early.sort_values("n", ascending=False)
    top = ", ".join(f"{m} {r.n:,} ({r.y0[:4]}-{r.y1[:4]})" for m, r in early.head(4).iterrows())
    return f"""
## Additions of 30 November 2026

{len(a):,} rows added, classified with the same model while building `regicid/propp-press`:

- {int(late.sum()):,} articles published after 30 June 2026, from {a[late].media.nunique()} outlets: every article of 32
  web outlets from 1 July to {full}, plus Le Monde and Télérama, so the dataset now runs to {full} for all outlets but
  Gala, Voici, Society, Agence API, Le Marin and Voiles et Voiliers
  (a few later articles of CNews, Sud Ouest and L'Opinion, to {a[late].date.max()}, are in too);
- {int((~late).sum()):,} older (or undated) articles the first run did not have, mostly {top}.

For these rows `date` is the day (`YYYY-MM-DD`; empty for the {int((a.date == "").sum()):,} articles our copy has no
date for) and the model read the first 3,000 characters of the title and text (then 512 tokens).
"""


def readme_preview():
    from huggingface_hub import hf_hub_download
    return readme_note(pd.read_parquet(f"{O}/added.parquet", columns=["media", "date", "run"]))


def upload():
    from huggingface_hub import HfApi, hf_hub_download
    a = pd.read_parquet(f"{O}/added.parquet", columns=["media", "date", "run"]); n = len(a)
    tot = pq.ParquetFile(f"{O}/rubriques_presse.parquet").metadata.num_rows
    end = a[a.run == "new2026"].date.max()
    d, m, y = end[8:], end[5:7], end[:4]
    r = open(hf_hub_download(REPO, "README.md", repo_type="dataset")).read()
    if "## Additions of 30 November 2026" not in r:
        r = r.replace("## Load", readme_note(a).lstrip() + "\n## Load")
        if DEST != REPO:
            r = r.replace("## Columns", f"Extends [`{REPO}`](https://huggingface.co/datasets/{REPO}) (first run, to 30 June 2026) "
                                        "with the additions described below.\n\n## Columns", 1)
            r = r.replace(f"datasets/{REPO}/rubriques_presse.parquet", f"datasets/{DEST}/rubriques_presse.parquet")
            r = r.replace(f"url       = {{https://huggingface.co/datasets/{REPO}}}", f"url       = {{https://huggingface.co/datasets/{DEST}}}")
        for old, new in [("Topic of **31.8 million articles**", f"Topic of **{tot / 1e6:.1f} million articles**"),
                         ("up to **30 June 2026**", f"up to **{int(d)} {['', 'January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'][int(m)]} {y}**"),
                         ("Rubrique de 31,8 millions", f"Rubrique de {tot / 1e6:.1f} millions".replace(".", ",")),
                         ("jusqu'au 30/06/2026 inclus", f"jusqu'au {d}/{m}/{y} inclus")]:
            assert old in r, old
            r = r.replace(old, new)
    open(f"{O}/README.md", "w").write(r)
    a = HfApi()
    a.create_repo(DEST, repo_type="dataset", private=True, exist_ok=True)
    print(a.upload_folder(repo_id=DEST, repo_type="dataset", folder_path=O,
                          allow_patterns=["rubriques_presse.parquet", "README.md"],
                          commit_message=f"+{n:,} articles classified by regicid/bert-rubriques: 1 July - {end}, and older "
                                         f"articles the first run missed (Sud Ouest, Mediapart...)"), flush=True)
    print("UPLOAD DONE", flush=True)


if __name__ == "__main__":
    {"build": build, "upload": upload, "readme": lambda: print(readme_preview())}[sys.argv[1]]()
