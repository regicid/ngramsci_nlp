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


README_NOTE = """
## Additions of 30 November 2026

{n:,} rows added for articles the first run did not cover (mostly published after 30 June 2026, and Sud Ouest years
missing from the first run: 2010-2012, 2021-2026), classified with the same model while building the propp-press
corpora: Le Monde, Le Figaro, Libération, JDD, La Croix, Le Parisien, Les Échos, Mediapart, Paris Match, Télérama,
Valeurs Actuelles, CNews, L'Opinion, Sud Ouest, 20 Minutes, BFMTV, Le Nouvel Obs, Atlantico, Challenges, Capital,
La Tribune, France-Soir, Marianne, Blast. For these rows `date` is the day (`YYYY-MM-DD`) and the model read the first
3,000 characters (then 512 tokens). Coverage after 30 June 2026 is therefore partial: only these outlets, and for most
of them not their political articles (those were classified in a separate run, not included here).
"""


def upload():
    from huggingface_hub import HfApi, hf_hub_download
    n = pq.ParquetFile(f"{O}/added.parquet").metadata.num_rows
    tot = pq.ParquetFile(f"{O}/rubriques_presse.parquet").metadata.num_rows
    r = open(hf_hub_download(REPO, "README.md", repo_type="dataset")).read()
    if "## Additions of 30 November 2026" not in r:
        r = r.replace("## Load", README_NOTE.format(n=n).lstrip() + "\n## Load")
        r = r.replace("Topic of **31.8 million articles**", f"Topic of **{tot / 1e6:.1f} million articles**")
    open(f"{O}/README.md", "w").write(r)
    a = HfApi()
    print(a.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=O,
                          allow_patterns=["rubriques_presse.parquet", "README.md"],
                          commit_message=f"+{n:,} articles classified by regicid/bert-rubriques for the propp-press corpora "
                                         f"(mostly after 30/06/2026; Sud Ouest gaps)"), flush=True)
    print("UPLOAD DONE", flush=True)


if __name__ == "__main__":
    {"build": build, "upload": upload}[sys.argv[1]]()
