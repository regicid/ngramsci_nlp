"""First-name cues: short names and « Marine »."""
import pytest

from ngramsci.gender import gendering as g


@pytest.fixture(autouse=True)
def names(monkeypatch):
    monkeypatch.setattr(g, "_NAMES_DICT", {"marine": 0.0, "alice": 0.0, "jean": 0.99, "dominique": 0.5, "rachida": 0.0, "line": 0.0, "renaud": 1.0,
                                              "marie": 0.01, "catherine": 0.0, "rene": 0.98, "wilfried": 1.0})
    monkeypatch.setattr(g, "_JOBS_DICT", {})


@pytest.mark.parametrize("text, expected", [
    ("Léa Salamé", "Female"), ("Eva Joly", "Female"), ("la députée Léa Balage", "Female"),
    ("Luc Ferry", "Male"), ("Guy Bedos", "Male"), ("Jean-Luc Mélenchon", "Male"),
    ("Line Renaud", "Female"), ("Jean-Marie Le Pen", "Male"), ("Marie-Jean", "Female"),
    ("Jo-Wilfried Tsonga", "Male"), ("Catherine et René", None), ("Catherine, René", None), ("Alice Guy", "Female"), ("Dominique Guy", None), ("Van Gogh", None), ("Ben Laden", None), ("Kim Jong-un", None), ("La Roche-sur-Yon", None),
    ("Marine Le Pen", "Female"), ("Marine", "Female"), ("une Marine Le Pen", "Female"),
    ("la candidate Marine Tondelier", "Female"), ("sa fille Marine", "Female"),
    ("la marine nationale", None), ("Marine nationale", None), ("la Marine", None), ("un ancien marine", None),
    ("un officier de marine", None), ("les jeunes bleu marine", None), ("plongée sous-marine", None),
])
def test_firstname(text, expected):
    assert g._firstname_gender(text) == expected
    assert (g._firstname_score(text) is None) == (expected is None and "Dominique" not in text and "Catherine" not in text)


def test_chain():
    assert g.genderize_chain(["Léa Salamé", "vous", "je"])["gender_firm"] == "Female"
    assert g.genderize_chain(["Marine Le Pen", "elle"])["gender_firm"] == "Female"
    assert g.genderize_chain(["Marine Le Pen", "son père"])["gender_firm"] == "Unknown"  # conflict
