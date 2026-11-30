"""regicid/propp-press by newspaper x section: the six Qwen-coreference releases (politique, Le Monde, presse3-6) regrouped
into data/qwen4b/{characters,entities}/newspaper=<outlet>/section=<section>/<year>.parquet, the original propp run moved
to data/propp/. On cca (htc), after the releases and the section tables:
  python explorer/repartition.py schema           one schema per table (union of the corpora's columns) -> STAGE
  python explorer/repartition.py split I N        task I of N over the source files -> STAGE/<table>/<n>/<s>/<y>/<src>.parquet
  python explorer/repartition.py merge I N        task I of N over the (table, newspaper, section, year) cells -> OUT
  python explorer/repartition.py check            rows in OUT == rows in the sources, per table
  python explorer/repartition.py publish          upload OUT, move data/{characters,entities} to data/propp/, delete
                                                  data/*_qwen4b/, new README (configs per newspaper)
Sections (ASCII): culture, international, politique, societe, sport, economie, inconnue (no section found). politique
corpus = section politique (rubriques-presse; parts 305-310 bert-rubriques); Le Monde by lemonde_rub/, presse3-6 by
presse<N>_rub/ (rubriques-presse join, then bert-rubriques). section_source says which. Columns a corpus does not have are
null (politique and Le Monde: no per-mention scores in entities; presse3-6: no passage list in characters)."""
import glob, json, os, re, shutil, sys
import pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq

W = os.environ.get("NGRAMSCI_WORK", "/sps/humanum/home/bdecourson/ngramsci_work")
R_ = os.environ.get("REPART_DIR", f"{W}/repart"); STAGE, OUT = f"{R_}/stage", f"{R_}/out"
REPO = "regicid/propp-press"
CORPORA = ["politique", "lemonde", "presse3", "presse4", "presse5", "presse6"]
TABLES = ["characters", "entities"]
ASCII = {"société": "societe", "économie": "economie"}
LEMONDE_TEXT = "/sps/humanum/home/bdecourson/qcoref/lemonde/text"


def sources(table, corpus):
    if table == "entities" and corpus == "lemonde":
        return sorted(glob.glob(f"{W}/board/lemonde/entities/shard_*.parquet"))
    rel = {"politique": "release", "lemonde": "release_lemonde"}.get(corpus, f"release_{corpus}")
    return sorted(glob.glob(f"{W}/{rel}/data/{table}_qwen4b/{corpus}/part-*.parquet"))


def all_sources():
    return [(t, c, f) for t in TABLES for c in CORPORA for f in sources(t, c)]


def schema_path(table):
    return f"{STAGE}/schema_{table}.arrow"


def schema():
    for d in [f"{STAGE}/{t}" for t in TABLES] + [f"{OUT}/data"]:      # a fresh run: no cells of an earlier one
        shutil.rmtree(d, ignore_errors=True)
    os.makedirs(STAGE, exist_ok=True)
    for t in TABLES:
        ss = {}
        for c in CORPORA:
            for f in sources(t, c):                                     # every file: a column only some parts have
                s = pq.read_schema(f).remove_metadata()
                if "date" not in s.names:
                    s = s.append(pa.field("date", pa.string()))
                ss[str(s)] = s
        u = pa.unify_schemas(list(ss.values()), promote_options="permissive")
        for name in ("newspaper", "date"):
            u = u.set(u.get_field_index(name), pa.field(name, pa.string()))
        u = u.append(pa.field("section", pa.string())).append(pa.field("section_source", pa.string()))
        with open(schema_path(t), "wb") as fh:
            fh.write(u.serialize().to_pybytes())
        print(t, len(u.names), "columns", flush=True)
    srcs = all_sources()
    json.dump({t: sum(pq.ParquetFile(f).metadata.num_rows for tt, _, f in srcs if tt == t) for t in TABLES},
              open(f"{STAGE}/source_rows.json", "w"))
    print("SCHEMA DONE", {t: sum(1 for x in srcs if x[0] == t) for t in TABLES}, "files", flush=True)


def load_schema(t):
    return pa.ipc.read_schema(pa.py_buffer(open(schema_path(t), "rb").read()))


_SEC = {}
def sections(corpus):
    """doc_id -> (section, source) of a corpus (Le Monde, presse3-6)."""
    if corpus not in _SEC:
        r = pq.read_table(f"{W}/{corpus}_rub/rubriques.parquet", columns=["doc_id", "rubrique", "source"]).to_pandas()
        r = r.drop_duplicates("doc_id").set_index("doc_id")
        _SEC[corpus] = (r["rubrique"].map(lambda x: ASCII.get(x, x)), r["source"])
    return _SEC[corpus]


_LMD = []
def lemonde_dates():
    if not _LMD:
        import pandas as pd                    # string / large_string across the text shards: concat in pandas
        d = pd.concat([pq.read_table(f, columns=["doc_id", "date"]).to_pandas() for f in sorted(glob.glob(f"{LEMONDE_TEXT}/*.parquet"))])
        d = d.drop_duplicates("doc_id").set_index("doc_id")["date"].astype(str).str[:10]
        _LMD.append(d)
    return _LMD[0]


def conform(t, s):
    cols = []
    for fld in s:
        if fld.name in t.column_names:
            col = t.column(fld.name)
            cols.append(col if col.type == fld.type else col.cast(fld.type))
        else:
            cols.append(pa.nulls(t.num_rows, fld.type))
    return pa.Table.from_arrays(cols, schema=s)


def prepare(table, corpus, f):
    t = pq.read_table(f)
    doc = t.column("doc_id").to_pandas().astype(str)
    if corpus == "lemonde":
        t = t.drop_columns([c for c in ("newspaper",) if c in t.column_names])
        t = t.append_column("newspaper", pa.array(["lemonde"] * t.num_rows, pa.string()))
        if "date" not in t.column_names:
            t = t.append_column("date", pa.array(doc.map(lemonde_dates()).tolist(), pa.string()))
    if corpus == "politique":
        k = int(re.search(r"part-(\d+)", f).group(1))
        sec = ["politique"] * t.num_rows
        src = ["bert-rubriques" if k >= 305 else "rubriques-presse"] * t.num_rows
    else:
        s, so = sections(corpus)
        sec = doc.map(s).fillna("inconnue").tolist(); src = doc.map(so).tolist()
    t = t.append_column("section", pa.array(sec, pa.string())).append_column("section_source", pa.array(src, pa.string()))
    return conform(t, load_schema(table))


def year_of(dates):
    y = pc.utf8_slice_codeunits(pc.fill_null(dates, ""), 0, 4)
    return pc.if_else(pc.match_substring_regex(y, r"^\d{4}$"), y, "undated")


def split(i, n):
    srcs = all_sources()
    for j, (table, corpus, f) in enumerate(srcs):
        if j % n != i:
            continue
        t = prepare(table, corpus, f)
        key = pc.binary_join_element_wise(t.column("newspaper"), t.column("section"), year_of(t.column("date")), "/")
        name = f"{corpus}-{os.path.basename(f).rsplit('.', 1)[0]}"
        for u in pc.unique(key).to_pylist():
            d = f"{STAGE}/{table}/{u}"
            os.makedirs(d, exist_ok=True)
            pq.write_table(t.filter(pc.equal(key, u)), f"{d}/{name}.parquet.tmp")
            os.replace(f"{d}/{name}.parquet.tmp", f"{d}/{name}.parquet")
        print(j, table, corpus, os.path.basename(f), t.num_rows, flush=True)
    print("SPLIT DONE", flush=True)


def cells():
    return sorted(d for d in glob.glob(f"{STAGE}/*/*/*/*") if os.path.isdir(d))


def merge(i, n):
    for j, d in enumerate(cells()):
        if j % n != i:
            continue
        table, news, sec, year = d[len(STAGE) + 1:].split("/")
        s = load_schema(table)
        out = f"{OUT}/data/qwen4b/{table}/newspaper={news}/section={sec}/{year}.parquet"
        os.makedirs(os.path.dirname(out), exist_ok=True)
        rows = 0
        with pq.ParquetWriter(out + ".tmp", s, compression="zstd") as w:
            for f in sorted(glob.glob(f"{d}/*.parquet")):
                t = pq.read_table(f, schema=s)
                t = t.take(pc.sort_indices(t, [("date", "ascending"), ("doc_id", "ascending")]))
                w.write_table(t, row_group_size=200_000); rows += t.num_rows
        os.replace(out + ".tmp", out)
        print(j, table, news, sec, year, rows, flush=True)
    print("MERGE DONE", flush=True)


def check():
    want = json.load(open(f"{STAGE}/source_rows.json"))
    bad = []
    for t in TABLES:
        fs = glob.glob(f"{OUT}/data/qwen4b/{t}/newspaper=*/section=*/*.parquet")
        got = sum(pq.ParquetFile(f).metadata.num_rows for f in fs)
        tmp = glob.glob(f"{OUT}/data/qwen4b/{t}/**/*.tmp", recursive=True)
        print(t, "files", len(fs), "rows", got, "sources", want[t], "tmp left", len(tmp), flush=True)
        if got != want[t] or tmp:
            bad.append(t)
    if bad:
        sys.exit(f"CHECK FAILED {bad}")
    print("CHECK OK", flush=True)


README_LAYOUT = """## Qwen coreference (`qwen4b_*`), by newspaper and section

Same annotations with propp_fr's coreference replaced by an inline-coreference Qwen3.5-4B model
(`lattice-nlp/Qwen3.5-4B_inline_coreference_resolution`), NER and attributes unchanged, on {n_news} outlets: Le Monde
(1944 to November 2026) and the French news sites of `n-gramsci/corpus-presse` (every article to November 2026 for the
national titles; regional dailies to come).

Files: `data/qwen4b/{{characters,entities}}/newspaper=<outlet>/section=<section>/<year>.parquet` (`undated.parquet`: no
date), rows sorted by `date`. Configs `qwen4b_characters` and `qwen4b_entities`, one split per newspaper. The folder
names are also columns (`newspaper`, `section`), so pyarrow / DuckDB / pandas filters on them read only the files needed:

```python
import pandas as pd
df = pd.read_parquet("hf://datasets/regicid/propp-press/data/qwen4b/characters/newspaper=le_figaro/section=politique/")
```

- `newspaper`: the outlet (`lemonde` = the Le Monde archive; the other names are `n-gramsci/corpus-presse` media codes).
- `section`: `culture`, `international`, `politique`, `societe`, `sport`, `economie`, or `inconnue` (no section found).
  `section_source`: `rubriques-presse` (the article's row in `n-gramsci/rubriques-presse`) or `bert-rubriques`
  (classified with `regicid/bert-rubriques` for this release, for articles that dataset did not have).
- `date`: publication date (YYYY-MM-DD).
- Political articles of the web outlets (until 30 June 2026: the `politique` rubrique of `n-gramsci/rubriques-presse`)
  were processed first, with an earlier release layout: their characters carry the `portrayal` passage list and their
  entities no per-mention scores (null); likewise Le Monde. The other articles have per-mention scores in entities and
  no passage list (null). The per-character means (`portrayal_*` in characters) exist for every article.

## Original propp_fr run (`propp_*`)

The first run, with propp_fr's own coreference, on {n_propp} outlets: `data/propp/{{characters,entities}}/<outlet>/`, configs
`propp_characters` and `propp_entities` (one split per outlet). Unchanged, only moved (it was `data/characters/` and
`data/entities/`).
"""


def readme(old, news, propp_outlets):
    body = old.split("\n---\n", 1)[1] if old.startswith("---") else old
    head, rest = body.split("## Qwen coreference", 1)
    rest = rest[rest.index("### Portrayal columns"):]
    rest = rest.replace("### Portrayal columns (`characters_qwen4b`)", "### Portrayal columns (`qwen4b_characters`)")
    rest = rest.replace("### Per-mention portrayal columns (`entities_qwen4b`, `presse3`)",
                        "### Per-mention portrayal columns (`qwen4b_entities`, outside the political articles of the web outlets and Le Monde)")
    head = head.replace("one split per newspaper", "one split per newspaper, in two runs (below)")
    cfg = ["configs:"]
    for name, path in [("qwen4b_characters", "data/qwen4b/characters/newspaper={n}/**/*.parquet"),
                       ("qwen4b_entities", "data/qwen4b/entities/newspaper={n}/**/*.parquet")]:
        cfg += [f"- config_name: {name}", "  data_files:"] + \
               [x for n in news for x in (f"  - split: {re.sub(r'[^0-9A-Za-z_]', '_', n)}", f"    path: {path.format(n=n)}")]
    for name, d in [("propp_characters", "characters"), ("propp_entities", "entities")]:
        cfg += [f"- config_name: {name}", "  data_files:"] + \
               [x for o in propp_outlets for x in (f"  - split: {o}", f"    path: data/propp/{d}/{o}/*.parquet")]
    front = old.split("\n---\n", 1)[0] if old.startswith("---") else "---"
    front = re.sub(r"configs:\n(?:[ -].*\n?)*", "", front + "\n").rstrip("\n")
    return f"{front}\n" + "\n".join(cfg) + "\n---\n" + head + README_LAYOUT.format(n_news=len(news), n_propp=len(propp_outlets)) + "\n" + rest


def publish():
    from huggingface_hub import HfApi, CommitOperationAdd, CommitOperationCopy, CommitOperationDelete, hf_hub_download
    a = HfApi()
    news = sorted({os.path.basename(p)[len("newspaper="):] for p in glob.glob(f"{OUT}/data/qwen4b/characters/newspaper=*")})
    print("uploading", len(news), "newspapers", flush=True)
    a.upload_large_folder(repo_id=REPO, repo_type="dataset", folder_path=OUT, allow_patterns=["data/qwen4b/**/*.parquet"])
    up = [f for f in a.list_repo_files(REPO, repo_type="dataset") if f.startswith("data/qwen4b/")]
    local = [os.path.relpath(f, OUT) for f in glob.glob(f"{OUT}/data/qwen4b/**/*.parquet", recursive=True)]
    missing = set(local) - set(up)
    if missing:
        sys.exit(f"{len(missing)} files not on the hub, e.g. {sorted(missing)[:3]}: re-run publish (resumes)")
    files = a.list_repo_files(REPO, repo_type="dataset")
    old = [f for f in files if re.match(r"data/(characters|entities)/", f)]
    propp_outlets = sorted({f.split("/")[2] for f in old})
    ops = [CommitOperationCopy(src_path_in_repo=f, path_in_repo="data/propp/" + f[len("data/"):]) for f in old]
    ops += [CommitOperationDelete(path_in_repo=f) for f in old]
    ops += [CommitOperationDelete(path_in_repo=f) for f in files if re.match(r"data/(characters|entities)_qwen4b/", f)]
    text = readme(open(hf_hub_download(REPO, "README.md", repo_type="dataset")).read(), news, propp_outlets)
    open(f"{OUT}/README.md", "w").write(text)
    ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=f"{OUT}/README.md"))
    print(a.create_commit(REPO, ops, repo_type="dataset",
                          commit_message="By newspaper x section: data/qwen4b/{characters,entities}/newspaper=X/section=Y/<year>.parquet "
                                         "(politique, Le Monde, presse3-6 regrouped; presse5 and presse6 added); original propp run moved to data/propp/"),
          flush=True)
    print("PUBLISH DONE", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd in ("split", "merge"):
        {"split": split, "merge": merge}[cmd](int(sys.argv[2]), int(sys.argv[3]))
    else:
        {"schema": schema, "check": check, "publish": publish}[cmd]()
