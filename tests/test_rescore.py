import numpy as np
import pandas as pd

from ngramsci import rescore_job as R


def test_kept_passages_keep_their_score_and_changed_ones_are_scored(tmp_path, monkeypatch):
    """One chain unchanged (renumbered), one changed: only the second is scored again."""
    meta = lambda ch: pd.DataFrame({"doc_id": ["a", "a"], "chain": ch, "sent": [1, 2], **{c: [np.nan] * 2 for c in R.P}})
    row = lambda t: {"title": "T", "passage": t, "pattern": "X"}
    built = {"old": (meta([0, 1]), [row("[[X]] parle."), row("[[Son père]] écoute.")], ["i1", "i2"]),
             "new": (meta([5, 7]), [row("[[X]] parle."), row("Son père [[écoute]].")], ["i1", "i3"])}
    monkeypatch.setattr(R, "passages", lambda k, t, m, e, s, tmp: built[e])
    st = meta([0, 1]); st[R.P] = [[0.25] * len(R.P), [0.5] * len(R.P)]; st.to_parquet(tmp_path / "st.parquet")
    out = str(tmp_path / "shard.parquet")
    s = R.prep_shard(0, "", "", "old", "new", tmp_path / "st.parquet", out, None)
    assert (s["todo"], s["articles_not_reproduced"]) == (1, 0)

    class Fake:
        def score(self, rows, batch=0):
            return [{"pertinent": .75, "journaliste": .75, **{h: [.75] * 3 for h in ("valence", "extremisme", "dynamique")}} for _ in rows]
    r = R.score_shard(out, str(tmp_path / "o" / "f.parquet"), Fake()); d = pd.read_parquet(tmp_path / "o" / "f.parquet")
    assert d["chain"].tolist() == [5, 7] and d["p_pertinent"].tolist() == [0.25, 0.75]
    assert r["missing"] == 0 and r["checked"] == 1 and r["check_max_diff"] == 0.5
    assert d["old_row"].tolist() == [0, -1]
    p = pd.read_parquet(R.publishable(str(tmp_path / "o" / "f.parquet"), str(tmp_path / "p" / "f.parquet"), "presse3"))
    assert np.isnan(p["p_pertinent"][0]) and p["p_pertinent"][1] == 0.75
    # published rows that the old chains do not give back: the whole article is scored again
    st["sent"] = [1, 3]; st.to_parquet(tmp_path / "st.parquet")
    assert R.prep_shard(0, "", "", "old", "new", tmp_path / "st.parquet", out, None)["todo"] == 2


def test_slim_chains_give_the_entities_back(tmp_path):
    from ngramsci.relink_job import slim, with_coref
    e = pd.DataFrame({"doc_id": ["a", "a"], "start_token": [0, 1], "end_token": [0, 2], "text": ["x", "y"], "COREF": [0.0, 1.0]})
    e.to_parquet(tmp_path / "old.parquet"); n = e.assign(COREF=[1.0, 0.0]); n.to_parquet(tmp_path / "new.parquet")
    with_coref(tmp_path / "old.parquet", slim(str(tmp_path / "new.parquet"), str(tmp_path / "c" / "c.parquet")), str(tmp_path / "back.parquet"))
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "back.parquet"), n)
