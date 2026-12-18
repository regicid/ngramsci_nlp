"""Characters rebuilt from a published entities table and a new chain id per mention, without the tokens.

propp's attributes are found per mention head, before the chains are used, and entities keeps them per mention
(att_*, att2_*): when only the chains change, nothing has to be parsed again. Same rows as stages.assemble."""
import pandas as pd

from .tables import char_row

SLOTS = ("agent", "patient", "mod", "poss")


def _words(per_head):
    """The attributes of a chain's distinct heads, in text order (propp reads them off the token table)."""
    return sorted(({"w": a["w"], "i": int(a["i"])} for at in per_head.values() for a in at), key=lambda a: a["i"])


def characters(e, doc_id, paper, regender):
    """e: the article's entities in table order, COREF filled in for the PER mentions. Returns the character rows."""
    from propp_fr.propp_fr_generate_characters_dict import gender_inference, get_mentions, number_inference
    per = e[(e["cat"] == "PER") & e["COREF"].notna()]
    n_per = int((e["cat"] == "PER").sum())
    chars, extra = [], []
    for cid, g in per.groupby(per["COREF"].astype(int)):
        s = g.sort_values("start_token", kind="stable")
        c = {"id": cid, "count": {"occurrence": len(g), "mention_ratio": round(len(g) / n_per, 4)},
             "gender": gender_inference(s["gender"].tolist()), "number": number_inference(s["number"].tolist()),
             "mentions": get_mentions(s)}
        heads = [None if pd.isna(h) else int(h) for h in g["head_id"]]
        for slot in SLOTS:
            c[slot] = _words({h: a for h, a in zip(heads, g[f"att_{slot}"]) if h is not None})
        x = {f"{slot}2": [dict(a) for at in g[f"att2_{slot}"] for a in at] for slot in (*SLOTS, "obl")}
        x["agent_drop"] = [dict(a) for at in g["att2_agent_drop"] for a in at]
        chars.append(c); extra.append(x)
    return [{**char_row(c, paper, doc_id), **x} for c, x in zip(regender(chars), extra)]


def relink_doc(m, e, wins, outs, extract, regender):
    """One article: mentions m (with mid), its published entities e, its windows and {w: Qwen output}.
    Returns (COREF per row of e, character rows, n_bad_windows)."""
    from .coref import check_order, coref_ids, propp_order
    from .windows import COREF_CATS
    m = propp_order(m); e = e.reset_index(drop=True)
    check_order(m, e)
    mids = m["mid"].tolist()
    rows = [i for i, c in enumerate(e["cat"]) if c in COREF_CATS]
    cid, bad = coref_ids([mids[i] for i in rows], wins, outs, {mids[i]: e.at[i, "text"] for i in rows},
                         {mids[i]: e.at[i, "prop"] for i in rows}, extract)
    coref = [cid.get(x) for x in mids]
    e = e.assign(COREF=pd.array(coref, dtype="Int32"))
    return coref, characters(e, e.at[0, "doc_id"], e.at[0, "newspaper"], regender), bad


def relink_shard(inp, out, extract, regender):
    """inp: paths of mentions, entities, windows, qwen; out: paths of entities, characters (never the input files)."""
    import os
    from collections import Counter, defaultdict

    import pyarrow as pa
    import pyarrow.parquet as pq

    from ..stages.assemble import schemas
    from ..textio import read_jsonl
    if {os.path.realpath(p) for p in out.values()} & {os.path.realpath(p) for p in inp.values()}:
        raise ValueError("relink would overwrite its input")
    table = pq.read_table(inp["entities"]); ents = table.to_pandas()
    ment_by = {d: g for d, g in pd.read_parquet(inp["mentions"]).groupby("doc_id", sort=False)}
    win_by, out_by = defaultdict(list), defaultdict(dict)
    for w in read_jsonl(inp["windows"]):
        win_by[w["file"]].append(w)
    for r in read_jsonl(inp["qwen"]):
        if r.get("output") is not None:
            out_by[r["file"]][r["w"]] = r["output"]
    coref, chars, st = pd.Series(pd.NA, index=ents.index, dtype="Int32"), [], Counter()
    for d, e in ents.groupby("doc_id", sort=False):
        c, rows, bad = relink_doc(ment_by[d], e, win_by.get(d, []), out_by.get(d, {}), extract, regender)
        coref.loc[e.index] = pd.array(c, dtype="Int32"); chars += rows
        st["docs"] += 1; st["bad_windows"] += bad
    st["mentions"] = len(ents); st["changed"] = int((coref.fillna(-1) != ents["COREF"].fillna(-1)).sum())
    i = table.schema.get_field_index("COREF")
    for p in out.values():
        os.makedirs(os.path.dirname(p), exist_ok=True)
    for p, t in ((out["entities"], table.set_column(i, table.schema.field(i), pa.array(coref, type=table.schema.field(i).type, from_pandas=True))),
                 (out["characters"], pa.Table.from_pylist(chars, schema=schemas()))):
        pq.write_table(t, p + ".tmp", compression="zstd"); os.replace(p + ".tmp", p)
    return dict(st, characters=len(chars))
