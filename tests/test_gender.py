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


@pytest.fixture
def jobs(monkeypatch):
    m = ["constructeur", "hotelier", "religieux", "associe", "president", "ouvrier", "retraite", "prefet", "policier"]
    f = ["sportive", "associee", "policiere", "ouvriere", "presidente", "soignante", "retraitee", "chanteuse", "fondee", "dirigeante"]
    monkeypatch.setattr(g, "_JOBS_DICT", {**{w: 1 for w in m}, **{w: 0 for w in f}})


@pytest.mark.parametrize("text, expected", [
    # 1. the mention is an institution
    ("du groupe hôtelier One & Only", None), ("la chaîne sportive pan européenne", None), ("l' équipe scientifique associée au projet", None),
    ("l'équipe de la présidente", None), ("les équipes de la présidente", None), ("le président du groupe", "Male"), ("le préfet", "Male"),
    # 2. company nouns
    ("autre constructeur nippon", None), ("le constructeur", None),
    # adjectives: only as the head of the mention
    ("les chefs religieux", None), ("un religieux", "Male"), ("la jeune sportive", "Female"), ("une source policière", None),
    ("la policière", "Female"), ("son associé", "Male"), ("une aide-soignante", "Female"), ("société fondée en 1990", None),
    ("Force ouvrière", None), ("Dupont, ancien ouvrier", "Male"), ("la chanteuse sportive", "Female"),
    ("la retraite", None), ("la maison de retraite", None), ("un retraité", "Male"), ("une retraitée", "Female"),
    ("un fonctionnaire retraité", "Male"), ("une enseignante retraitée", "Female"), ("un club de retraités", None),
    # … or right after the noun of one person
    ("un chef religieux", "Male"), ("une cadre dirigeante", "Female"), ("un responsable policier", "Male"),
    ("la classe dirigeante", None), ("une compétition sportive", None), ("la personne associée", None),
])
def test_job(jobs, text, expected):
    assert g._job_gender(text) == expected
    assert (g._job_score(text) is None) == (expected is None)


def test_parent_company(jobs):
    for t in ("maison mère de Google", "la maison-mère", "sa société mère"):
        assert g._honorific_gender(t) is None and g._mention_score(t) is None
    assert g._honorific_gender("sa mère") == "Female" and g._honorific_gender("la mère de la société") == "Female"
    assert g.genderize_chain(["Mazda", "autre constructeur nippon"])["gender_firm"] == "Unknown"
