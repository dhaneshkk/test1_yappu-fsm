"""ICD-10-CM Tabular List ontology: parsing, 7th characters, note references, Datalog facts,
code families in the rule language, CLI and fetch (against a local server, no network)."""
import io
import json
import re
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from yappu_fsm import data_path
from yappu_fsm.clinical import ClinicalLinker, load_lexicon
from yappu_fsm.ontology import Tabular, check_lexicon, fetch, load_default, refs
from yappu_fsm.ontology.tabular import default_path, in_range
from yappu_fsm.rules import RuleCoder
from yappu_fsm.rules.ace import parse_rule

LEX = load_lexicon(data_path("icd10cm_example_lexicon.json"))
TINY = """<?xml version="1.0" encoding="utf-8"?>
<ICD10CM.tabular><version>2099</version>
<chapter><name>4</name><desc>Endocrine (E00-E89)</desc>
 <excludes1><note>transitory disorders of newborn (P70-P74)</note></excludes1>
 <section id="E08-E13"><desc>Diabetes mellitus (E08-E13)</desc>
  <diag><name>E10</name><desc>Type 1 diabetes mellitus</desc>
   <excludes1><note>type 2 diabetes mellitus (E11.-)</note></excludes1>
   <diag><name>E10.9</name><desc>Type 1 diabetes mellitus without complications</desc></diag>
  </diag>
  <diag><name>E11</name><desc>Type 2 diabetes mellitus</desc>
   <useAdditionalCode><note>insulin (Z79.4)</note></useAdditionalCode>
   <excludes1><note>type 1 diabetes mellitus (E10.-)</note></excludes1>
   <diag><name>E11.3</name><desc>Type 2 diabetes mellitus with ophthalmic complications</desc>
    <diag><name>E11.329</name><desc>Type 2 DM with mild NPDR without macular edema</desc>
     <sevenChrDef><extension char="1">right eye</extension><extension char="9">unspecified eye</extension></sevenChrDef>
    </diag>
   </diag>
   <diag><name>E11.9</name><desc>Type 2 diabetes mellitus without complications</desc></diag>
  </diag>
 </section>
</chapter>
<chapter><name>18</name><desc>Symptoms</desc><section id="R50-R69"><desc>General</desc>
  <diag><name>R65</name><desc>SIRS</desc><diag><name>R65.2</name><desc>Severe sepsis</desc>
   <codeFirst><note>sepsis NOS (A41.9)</note></codeFirst>
   <diag><name>R65.20</name><desc>Severe sepsis without septic shock</desc></diag></diag></diag>
</section></chapter>
</ICD10CM.tabular>"""


@pytest.fixture(scope="module")
def tiny():
    return Tabular.from_xml(io.BytesIO(TINY.encode()))


def test_refs_and_ranges():
    assert refs("type 1 diabetes mellitus (E10.-)") == [("E10", "E10")]
    assert refs("(E08-E13)") == [("E08", "E13")]
    assert refs("stage of chronic kidney disease (N18.1-N18.6)") == [("N18.1", "N18.6")]
    assert refs("hypertension (I10-I1A)") == [("I10", "I1A")]
    assert refs("diabetic CKD (E08.22, E09.22, E11.22)") == [("E08.22", "E08.22"), ("E09.22", "E09.22"), ("E11.22", "E11.22")]
    assert in_range("N18.30", "N18.1", "N18.6") and not in_range("N18.9", "N18.1", "N18.6")
    assert in_range("I12.9", "I10", "I1A") and in_range("E11.9", "E08", "E13")


def test_parse_hierarchy_and_seventh(tiny):
    assert tiny.year == 2099 and tiny.ancestors("E11.329") == ["E11.3", "E11"]
    assert tiny.billable("E11.9") and not tiny.billable("E11") and not tiny.billable("E11.329")
    assert tiny.billable("E11.3291") and tiny.desc("E11.3291").endswith("right eye")
    assert "E11.3292" not in tiny and not tiny.billable("E11.3292")       # 2 is not defined here
    assert tiny.ancestors("E11.3291") == ["E11.329", "E11.3", "E11"]
    assert tiny.kind("R65.20") == "symptom" and tiny.kind("E11.9") == "diagnosis"
    assert tiny.in_family("E11.3291", "E11.3") and not tiny.in_family("E11.9", "E11.3")
    owners = [o for o, _ in tiny.notes("E11.9", "excludes1")]
    assert owners == ["E11", "ch4"]                                         # inherited from category and chapter


def test_pairs(tiny):
    u = ["E10.9", "E11.9", "E11.3291", "Z79.4", "A41.9", "R65.20"]
    ex = {(a, b) for a, b, _ in tiny.excludes1_pairs(u)}
    assert ex == {("E10.9", "E11.9"), ("E10.9", "E11.3291"), ("E11.9", "E10.9"), ("E11.3291", "E10.9")}
    seq = {(a, b) for a, b, _ in tiny.sequence_pairs(u)}
    assert ("E11.9", "Z79.4") in seq and ("A41.9", "R65.20") in seq and ("E10.9", "Z79.4") not in seq


def test_save_load_roundtrip(tiny, tmp_path):
    for name in ("t.json", "t.json.gz"):
        tiny.save(tmp_path / name)
        t2 = Tabular.load(tmp_path / name)
        assert t2.nodes.keys() == tiny.nodes.keys() and t2.desc("E11.3291") == tiny.desc("E11.3291")
        assert t2.excludes1_pairs(["E10.9", "E11.9"]) == tiny.excludes1_pairs(["E10.9", "E11.9"])


def test_bundled_subset_validates_lexicon():
    tab = load_default()
    assert tab is not None and tab.year == 2027
    assert check_lexicon(tab, LEX) == []
    assert check_lexicon(tab, {"x": {"PRESENT": "E11.3"}, "y": {"PRESENT": "Q99.99"}}) == [
        "x [PRESENT]: E11.3 is not billable (Type 2 diabetes mellitus with ophthalmic complications)",
        "y [PRESENT]: Q99.99 is not in the FY2027 Tabular List"]


@pytest.fixture(scope="module")
def tab():
    return load_default()


def test_coder_with_ontology_reports_excludes1_with_note(tab):
    coder = RuleCoder(ClinicalLinker(LEX), data_path("icd10cm_rules.ace"), ontology=tab)
    res = coder.code("T1DM and T2DM both listed. Mild NPDR OD.")
    pairs = {frozenset((a, b)) for a, b, _ in res.conflicts}
    assert frozenset(("E10.9", "E11.3291")) in pairs                       # the hand rules miss this one
    proof = next(p for a, b, p in res.conflicts if {a, b} == {"E10.9", "E11.3291"})
    assert any("Excludes1 at E1" in l for l in proof) and any("TAB_EXCL1" in l for l in proof)
    assert len(res.conflicts) == len(pairs)                                 # each pair once


def test_ontology_sequencing(tab):
    coder = RuleCoder(ClinicalLinker(LEX), "If the code A41.9 is assigned then the code R65.21 is not assigned.", ontology=tab)
    res = coder.code("Long term insulin use. Severe sepsis. T2DM. Sepsis.")
    c = res.codes
    assert c.index("A41.9") < c.index("R65.20")                             # Code first at R65.2
    assert c.index("E11.9") < c.index("Z79.4")                              # Use additional code at E11


FAMILY_RULES = re.sub(r"(?m)^(E11_9_\w+|EXCL_E10_E11):.*\n", "", open(data_path("icd10cm_rules.ace"), encoding="utf-8").read()) + """
E11_9_FAM2: If a code C is assigned and the code C is in E11.2 then the code E11.9 is not assigned.
E11_9_FAM3: If a code C is assigned and the code C is in E11.3 then the code E11.9 is not assigned.
"""
NOTES = ["Pt with T2DM and CKD. Also HTN. Probable CAP. Cough for three days.", "T2DM with diabetic nephropathy.",
         "T2DM. Mild NPDR OU.", "T2DM, diabetic retinopathy, fever.", "T1DM. T2DM.", "Probable pneumonia with fever.",
         "HTN and CKD, T2DM.", "Denies T2DM. Rt CTS. Family history of HTN."]


@pytest.mark.parametrize("setting", ["outpatient", "inpatient"])
def test_two_family_rules_replace_eight_hand_rules(tab, setting):
    linker = ClinicalLinker(LEX)
    hand = RuleCoder(linker, data_path("icd10cm_rules.ace"))
    fam = RuleCoder(linker, FAMILY_RULES, ontology=tab)
    assert len(fam.rules) == len(hand.rules) - 6
    for n in NOTES:
        assert fam.code(n, setting).codes == hand.code(n, setting).codes, n


def test_family_without_ontology_uses_prefix():
    coder = RuleCoder(ClinicalLinker(LEX), "If a code C is assigned and the code C is in E11.3 then the code E11.9 is not assigned.")
    assert "E11.9" not in coder.code("T2DM. Mild NPDR OD.").codes


def test_family_in_language():
    r = parse_rule("If a code C is assigned and the code C is in E11.3 then the code E11.9 is not assigned.", "F")
    assert "code C is in E11.3" in r.paraphrase()
    assert any("in_family(P, C, \"E11.3\")" in str(x) for x in r.to_datalog())


# ------------------------------------------------------------------ fetch and CLI

def test_fetch_from_local_server(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("icd10cm-table-and-index-2099/icd10cm-tabular_-2099.xml", TINY)
    data = buf.getvalue()

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        p = fetch(2099, tmp_path / "tab.json.gz", url=f"http://127.0.0.1:{srv.server_address[1]}/x.zip")
    finally:
        srv.shutdown()
    t = Tabular.load(p)
    assert t.year == 2099 and t.billable("E11.3291")


def test_cli(capsys):
    from yappu_fsm.cli import main
    assert main(["ontology", "show", "E11.3291"]) == 0
    out = capsys.readouterr().out
    assert "right eye" in out and "E11 > E11.3 > E11.32 > E11.329 > E11.3291" in out
    assert main(["ontology", "show", "Q99.99"]) == 1
    capsys.readouterr()
    assert main(["ontology", "check"]) == 0
    assert main(["ontology", "facts"]) == 0
    assert "Excludes1 at E10: type 2 diabetes mellitus (E11.-)" in capsys.readouterr().out
    main(["code", "T1DM and T2DM both listed. Mild NPDR OD.", "--ontology", "--json"])
    res = json.loads(capsys.readouterr().out)
    assert ["E10.9", "E11.3291"] in res["conflicts"] or ["E11.3291", "E10.9"] in res["conflicts"]


def test_server_ontology_flag():
    from yappu_fsm.server import complete
    body = {"model": "yappu-icd-rules", "ontology": True,
            "messages": [{"role": "user", "content": "T1DM and T2DM both listed. Mild NPDR OD."}]}
    out = json.loads(complete(body, ClinicalLinker(LEX))["choices"][0]["message"]["content"])
    assert any(set(p) == {"E10.9", "E11.3291"} for p in out["conflicts"])


@pytest.mark.skipif(not default_path().exists(), reason="full Tabular cache not present (yappu ontology fetch)")
def test_full_tabular():
    t = Tabular.load(default_path())
    assert len(t.nodes) > 40000 and t.billable("S72.001A") and not t.billable("S72.001")
    assert check_lexicon(t, LEX) == []


def test_synonym_suggestions(tab):
    from yappu_fsm.ontology import synonym_suggestions
    sug = synonym_suggestions(tab, LEX)
    assert "pyrexia" in sug["fever"] and "septicemia" in sug["sepsis"]
    assert all("nos" not in t.split() for terms in sug.values() for t in terms)


def test_official_rows_implemented_by_the_ontology(tab):
    """Guideline rows marked implemented_by are carried out by the Tabular facts, not by a rule."""
    rows = [json.loads(l) for l in open(data_path("gold_guidelines_official.jsonl"), encoding="utf-8")]
    marked = {r["implemented_by"] for r in rows if r.get("implemented_by")}
    assert marked == {"tabular:billable", "tabular:excludes1", "tabular:code_first", "tabular:use_additional",
                      "tabular:excludes2", "tabular:manifestation", "tabular:code_also", "linker:acute_chronic",
                      "lexicon:bilateral"}
    assert all(r["ace"] is None for r in rows if r.get("implemented_by"))
    coder = RuleCoder(ClinicalLinker(LEX), "If the code A41.9 is assigned then the code R65.20 is not assigned.", ontology=tab)
    checks = {
        "tabular:billable": not tab.billable("E11.329") and not tab.billable("E11") and tab.billable("E11.3291"),
        "tabular:excludes1": bool(coder.code("T1DM. T2DM.").conflicts),
        "tabular:code_first": coder.code("Septic shock. Sepsis.").codes == ["A41.9", "R65.21"],
        "tabular:use_additional": coder.code("Long term insulin use. T2DM.").codes == ["E11.9", "Z79.4"],
    }
    assert all(checks.values()), checks



# ------------------------------------------------------------------ remaining Tabular notes as facts and hints

def _lx(extra):
    lex = dict(LEX)
    lex.update(extra)
    return lex


def test_manifestation_never_first(tab):
    assert tab.is_manifestation("F02.80") and not tab.is_manifestation("G30.9")
    lex = _lx({"dementia": {"PRESENT_UNSPECIFIED": "F02.80"}, "alzheimer's disease": {"PRESENT_UNSPECIFIED": "G30.9"}})
    c = RuleCoder(ClinicalLinker(lex), "If the code G30.9 is assigned then the code F02.80 is assigned.", ontology=tab)
    r = c.code("Dementia. Alzheimer's disease.")
    assert r.codes == ["G30.9", "F02.80"]                     # Code first at F02 and TAB_MANIF
    m = c.program.run(c.facts_for(c.linker.process("Dementia. Alzheimer's disease."), "outpatient",
                                  "Dementia. Alzheimer's disease."))
    nf = {f[2] for f in m.query("not_first")}
    assert "F02.80" in nf and "G30.9" not in nf


def test_code_also_hint(tab):
    lex = _lx({"hypertensive urgency": {"PRESENT_UNSPECIFIED": "I16.0"}})
    c = RuleCoder(ClinicalLinker(lex), data_path("icd10cm_rules.ace"), ontology=tab)
    r = c.code("Hypertensive urgency.")
    assert any("Code also at I16" in h for h in r.hints) and "REVIEW I16.0: Code also" in r.report()
    assert not any("Code also at I16" in h for h in c.code("Hypertensive urgency. HTN.").hints)


def test_excludes2_on_a_rule_conflict(tab):
    lex = _lx({"acute sinusitis": {"PRESENT_UNSPECIFIED": "J01.90"}, "chronic sinusitis": {"PRESENT_UNSPECIFIED": "J32.9"}})
    c = RuleCoder(ClinicalLinker(lex), "If the code J01.90 is assigned and the code J32.9 is assigned then the codes "
                                       "J01.90 and J32.9 conflict.", ontology=tab)
    r = c.code("Acute sinusitis. Chronic sinusitis.")
    assert r.conflicts and any("Tabular also allows both" in h and "Excludes2" in h for h in r.hints)


def test_acute_on_chronic_split_and_combination():
    lex = _lx({"acute bronchitis": {"PRESENT_UNSPECIFIED": "J20.9"}, "chronic bronchitis": {"PRESENT_UNSPECIFIED": "J42"},
               "acute systolic heart failure": {"PRESENT_UNSPECIFIED": "I50.21"},
               "chronic systolic heart failure": {"PRESENT_UNSPECIFIED": "I50.22"},
               "acute on chronic systolic heart failure": {"PRESENT_UNSPECIFIED": "I50.23"}})
    L = ClinicalLinker(lex)
    assert [f.codes for f in L.process("Acute on chronic bronchitis.")] == [["J20.9"], ["J42"]]   # acute first
    assert [f.codes for f in L.process("Acute and chronic bronchitis.")] == [["J20.9"], ["J42"]]
    assert [f.codes for f in L.process("Acute on chronic systolic heart failure.")] == [["I50.23"]]  # combination


def test_index_bilateral_fallback(tab):
    from yappu_fsm.ontology.index import resolve_code
    m, why = resolve_code(tab, "M25.56-")
    assert why == "laterality" and m["PRESENT_BILATERAL"] in ("M25.563", ["M25.561", "M25.562"])
