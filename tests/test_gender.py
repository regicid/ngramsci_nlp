"""First-name cues: short names and « Marine »."""
import pytest

from ngramsci.gender import gendering as g


@pytest.fixture(autouse=True)
def names(monkeypatch):
    monkeypatch.setattr(g, "_NAMES_DICT", {"marine": 0.0, "alice": 0.0, "jean": 0.99, "dominique": 0.5, "rachida": 0.0, "line": 0.0, "renaud": 1.0, "leon": 1.0, "robert": 1.0, "laure": 0.0, "bella": 0.0, "camille": 0.27, "olive": 0.0, "aurore": 0.0, "zola": 0.16, "emile": 1.0, "george": 1.0, "joy": 0.0, "warren": 1.0, "faye": 0.0, "carol": 0.0, "andrea": 0.0, "pierre": 1.0, "florence": 0.0, "peguy": 0.15,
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


@pytest.mark.parametrize("text, expected", [
    ("Mme Léon Brasseur", "Female"), ("mme veuve pierre", "Female"), ("M. Laure", "Male"), ("m. camille laurens", "Male"),
    ("Mlle Camille X", "Female"), ("le père Marie-Dominique", "Male"), ("Florence Prince", "Female"), ("M. et Mme Léon X", None),
    ("M'Bida", None), ("M. Ben Bella", "Male"), ("Ben Bella", None), ("Camille Mauclair", None), ("Émile Zola", "Male"), ("Zola", None), ("Péguy", None),
    # the complement names someone else
    ("la mère de Robert", "Female"), ("l'amoureux transi de Marie", None), ("l'amant en titre de Mme Seguy", None),
    ("les lecteurs de Mme Marguerite Duras", None), ("Marie de Hennezel", "Female"), ("Mme de Staël", "Female"),
    ("le ministre de l'intérieur Robert X", "Male"), ("Robert, frère de Marie", "Male"),
    # capitals, when the source has some
    ("Des producteurs d'olive", None), ("Aurore Dupont", "Female"), ("l'Aurore", None),
])
def test_strong(text, expected):
    found = g._firstname_genders(text) | g._honorific_genders(text)
    assert (next(iter(found)) if len(found) == 1 else None) == expected


@pytest.mark.parametrize("text, expected", [
    ("une vieille femme", "Female"), ("une fort jolie femme", "Female"), ("sa petite fille", "Female"), ("un homme d'affaires", "Male"),
    ("la femme du président", "Female"), ("le mari de la présidente", "Male"), ("son fils", "Male"), ("ses fils", None),
    ("les femmes", None), ("le magazine de la femme", None), ("le président", "Male"),
])
def test_person_noun(jobs, text, expected):
    assert g._job_gender(text) == expected


def test_chain_mentions():
    assert g.genderize_chain(["les producteurs d'huile d'olive"], [False])["gender_firm"] == "Unknown"
    assert g.genderize_chain(["alice guy", "guy et jean", "elle"])["gender_firm"] == "Female"
    assert g.genderize_chain(["catherine et rené"])["gender_firm"] == "Unknown"
    assert g.genderize("Mme Léon Brasseur")["gender_firm"] == "Female" and g.genderize("Mme Léon Brasseur")["gender_score"] == 0.0


def test_mention_types():
    from ngramsci.gender.regender_book import character_mentions, mention_types
    c = {"mentions": {"proper": [{"n": "Alice", "c": 2}], "common": [{"n": "la chanteuse", "c": 1}], "pronoun": [{"n": "elle", "c": 3}]}}
    assert len(character_mentions(c)) == len(mention_types(c)) == 6 and mention_types(c)[:3] == [True, True, False]


@pytest.mark.parametrize("text, expected", [
    # « M.R.P. » holds no « M. »
    ("du m.r.p.", None), ("M.R.P.", None), ("la fédération m.r.p. de la Seine", None), ("l'a.n.e.m.f.", None), ("la c.b.m.", None),
    ("m. j. r. hanan", "Male"), ("m.s.a. borisov", "Male"), ("M.P.-H. Teitgen", "Male"), ("s.m. bao daï", None),
    # organisations
    ("la commission Warren", None), ("la banque Robert", None), ("l'équipe Alice", None), ("Robert, directeur de la banque", "Male"),
    # an initial, then a surname
    ("j.-p. faye", None), ("R. Faye", None), ("M. Faye", "Male"),
    # ranks
    ("l'amiral Joy", None), ("le sergent Alice X", None), ("le colonel Laure", None), ("M. le colonel Laure", "Male"), ("le roi Carol", "Male"), ("la capitaine Alice X", "Female"), ("le colonel Robert", "Male"),
    ("le président Alice X", "Female"), ("Andrea X", None), ("George Sand", "Female"), ("George Orwell", "Male"),
])
def test_contradictions(text, expected):
    found = g._firstname_genders(text) | g._honorific_genders(text)
    assert (next(iter(found)) if len(found) == 1 else None) == expected


def test_rank_abstains(jobs):
    assert g.genderize_chain(["le sergent alice garcia", "elle"])["gender_firm"] == "Unknown"
    assert g.genderize("le sergent Alice Garcia")["gender_firm"] == "Unknown"
    assert g.genderize_chain(["l'amiral joy", "m. joy"])["gender_firm"] == "Unknown"
