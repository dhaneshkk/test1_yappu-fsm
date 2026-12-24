"""ICD-10-CM Alphabetic Index -> lexicon: phrases, alternatives, laterality from the Tabular,
'see' synonyms, history keys, 'with' combinations, exact-only matching, code-level gold sets."""
import io
import json

import pytest

from yappu_fsm import data_path
from yappu_fsm.clinical import ClinicalLinker, load_lexicon
from yappu_fsm.clinical.metrics import evaluate_codes
from yappu_fsm.ontology import load_default
from yappu_fsm.ontology.index import (build_lexicon, combination_rules, index_linker, load_default_index,
                                      load_lexicon_file, merge, parse_index, resolve_code, save_lexicon)

INDEX = """<?xml version="1.0" encoding="utf-8"?>
<ICD10CM.index><version>2099</version><title>Index</title>
<letter><title>D</title>
 <mainTerm><title>Diabetes, diabetic<nemod>(mellitus) (sugar)</nemod></title><code>E11.9</code>
  <term level="1"><title>with</title>
   <term level="2"><title>chronic kidney disease</title><code>E11.22</code></term></term>
  <term level="1"><title>type 2</title><code>E11.9</code></term>
 </mainTerm>
 <mainTerm><title>Disease, diseased</title>
  <term level="1"><title>kidney<nemod>(functional) (pelvis)</nemod></title>
   <term level="2"><title>chronic</title><code>N18.9</code></term></term>
 </mainTerm>
 <mainTerm><title>Dependence<nemod>(on) (syndrome)</nemod></title>
  <term level="1"><title>drug NEC</title>
   <term level="2"><title>nicotine</title><code>F17.210</code></term></term>
 </mainTerm>
</letter>
<letter><title>H</title>
 <mainTerm><title>Hanot's cirrhosis or disease</title><code>J18.9</code></mainTerm>
 <mainTerm><title>History</title>
  <term level="1"><title>personal<nemod>(of)</nemod></title>
   <term level="2"><title>nicotine dependence</title><code>Z87.891</code></term></term>
 </mainTerm>
 <mainTerm><title>Hypertension, hypertensive</title><code>I10</code></mainTerm>
</letter>
<letter><title>I</title>
 <mainTerm><title>Infection, infected</title>
  <term level="1"><title>urinary (tract)</title><code>N39.0</code></term></mainTerm>
</letter>
<letter><title>P</title>
 <mainTerm><title>Pain</title>
  <term level="1"><title>joint</title>
   <term level="2"><title>knee</title><code>M25.56-</code></term></term>
  <term level="1"><title>chest</title><code>R07.9</code></term>
 </mainTerm>
 <mainTerm><title>Pneumonia<nemod>(acute)</nemod></title><code>J18.9</code></mainTerm>
</letter>
<letter><title>S</title>
 <mainTerm><title>Smoker</title><see>Dependence, drug, nicotine</see></mainTerm>
</letter>
<letter><title>T</title>
 <mainTerm><title>Transgender</title><code>J18.9</code></mainTerm>
 <mainTerm><title>Transient<nemod>(meaning homeless)</nemod></title><code>J18.9</code></mainTerm>
</letter>
</ICD10CM.index>"""


@pytest.fixture(scope="module")
def tab():
    return load_default()


@pytest.fixture(scope="module")
def lex(tab):
    return build_lexicon(parse_index(io.BytesIO(INDEX.encode())), tab)


def test_phrases(lex):
    e = lex.entries
    assert e["chronic kidney disease"] == {"PRESENT_UNSPECIFIED": "N18.9"}          # modifiers in front
    assert e["type 2 diabetes"]["PRESENT_UNSPECIFIED"] == "E11.9" and "type 2 diabetic" in e
    assert e["diabetes mellitus"]["PRESENT_UNSPECIFIED"] == "E11.9"                  # short nonessential modifier
    assert e["urinary tract infection"]["PRESENT_UNSPECIFIED"] == "N39.0"            # "(tract)" in the title
    assert "hanot's disease" in e and "disease" not in e                            # eponym alternative, no bare word
    assert "chest pain" in e and "pain of chest" in e


def test_laterality_from_tabular(lex):
    assert lex.entries["knee joint pain"] == {"PRESENT_RIGHT": "M25.561", "PRESENT_LEFT": "M25.562",
                                              "PRESENT_UNSPECIFIED": "M25.569"} or \
        set(lex.entries["knee joint pain"]) >= {"PRESENT_RIGHT", "PRESENT_LEFT", "PRESENT_UNSPECIFIED"}


def test_resolve_code(tab):
    assert resolve_code(tab, "E11.22") == ({"PRESENT_UNSPECIFIED": "E11.22"}, "ok")
    assert resolve_code(tab, "E11")[0] is None                                         # category, not billable
    assert resolve_code(tab, "Q99.99")[1] == "unknown"


def test_see_history_and_exclusions(lex):
    assert lex.entries["smoker"]["PRESENT_UNSPECIFIED"] == "F17.210"
    assert lex.synonyms["smoker"] == "Dependence, drug, nicotine"
    assert lex.entries["nicotine drug dependence"].get("PRESENT_UNSPECIFIED") == "F17.210"
    assert "transgender" not in lex.entries and "transient" not in lex.entries         # not auto-coded


def test_combination_rules(lex, tab):
    curated = load_lexicon(data_path("icd10cm_example_lexicon.json"))
    rules = combination_rules(lex.combinations, merge(curated, lex.entries), tab)
    assert rules == ["IDX1: If the patient has a diabetes and the patient has a chronic-kidney-disease then the code "
                     "E11.22 is assigned and the code E11.9 is not assigned and the code E11.22 precedes the code N18.9."]


def test_merge_and_exact_only(lex):
    curated = load_lexicon(data_path("icd10cm_example_lexicon.json"))
    m = merge(curated, lex.entries)
    assert m["hypertension"]["PRESENT_UNSPECIFIED"] == "I10" and "FAMILY_HISTORY_UNSPECIFIED" in m["hypertension"]
    L = index_linker(curated, lex.entries)
    assert "nicotine drug dependence" in L.process("Nicotine drug dependence.")[0].entity
    assert all(f.entity != "nicotine drug dependence" for f in L.process("Nicotine drug dependance."))  # exact only
    assert [f.codes for f in L.process("Chronic kidney disease.")] == [["N18.9"]]


def test_save_load(lex, tmp_path):
    save_lexicon(lex, tmp_path / "x.json.gz")
    back = load_lexicon_file(tmp_path / "x.json.gz")
    assert back.entries == lex.entries and back.combinations == [tuple(c) for c in lex.combinations]


@pytest.mark.skipif(load_default_index() is None, reason="Index lexicon not built (yappu ontology fetch)")
@pytest.mark.parametrize("gold,min_f1", [("gold_codes_index.jsonl", 0.85), ("gold_codes_index_heldout.jsonl", 0.78),
                                         ("gold_codes_index_heldout2.jsonl", 0.6)])
def test_full_index_lexicon_on_code_gold(gold, min_f1):
    curated = load_lexicon(data_path("icd10cm_example_lexicon.json"))
    L = index_linker(curated, load_default_index().entries)
    r = evaluate_codes(lambda n: ClinicalLinker.allowed_codes(L.process(n)), data_path(gold))
    assert r["f1"] >= min_f1, r


def test_code_gold_sets_are_billable(tab):
    from yappu_fsm.ontology.tabular import default_path, Tabular
    full = Tabular.load(default_path()) if default_path().exists() else None
    for g in ("gold_codes_index.jsonl", "gold_codes_index_heldout.jsonl", "gold_codes_index_heldout2.jsonl"):
        for l in open(data_path(g), encoding="utf-8"):
            r = json.loads(l)
            assert isinstance(r["codes"], list)
            if full is not None:
                assert all(full.billable(c) for c in r["codes"]), r



def test_in_paths_manifestation_and_see(tab):
    xml = INDEX.replace("</letter>\n<letter><title>H</title>", """</letter>
<letter><title>A</title>
 <mainTerm><title>Anemia</title><code>D64.9</code>
  <term level="1"><title>in<nemod>(due to)</nemod></title>
   <term level="2"><title>neoplastic disease</title><code>D63.0</code></term>
   <term level="2"><title>chronic kidney disease</title><see>Diabetes, type 2</see></term></term>
 </mainTerm>
 <mainTerm><title>Dementia</title><code>F03.90</code>
  <term level="1"><title>in</title>
   <term level="2"><title>Alzheimer's disease</title><code>G30.9</code><manif>F02.80</manif></term></term>
 </mainTerm>
</letter>
<letter><title>H</title>""")
    lex = build_lexicon(parse_index(io.BytesIO(xml.encode())), tab).entries
    assert lex["anemia in neoplastic disease"] == {"PRESENT_UNSPECIFIED": "D63.0"}
    assert lex["dementia in alzheimer's disease"] == {"PRESENT_UNSPECIFIED": ["G30.9", "F02.80"]}
    assert lex["anemia in chronic kidney disease"]["PRESENT_UNSPECIFIED"] == "E11.9"      # 'see' resolved later
