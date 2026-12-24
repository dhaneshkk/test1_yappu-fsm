"""Coder review workflow: PHI warnings, export / import / score, and the broader-concept facts
that let rules fire on more specific Index findings."""
import csv
import json

from yappu_fsm import data_path
from yappu_fsm.clinical import ClinicalLinker, load_lexicon
from yappu_fsm.ontology import load_default
from yappu_fsm.review import coder_codes, export, import_review, phi_scan, read_notes, score
from yappu_fsm.rules import RuleCoder

LEX = load_lexicon(data_path("icd10cm_example_lexicon.json"))


def test_phi_scan():
    kinds = {k for k, _ in phi_scan("Seen 03/14/2026 by Dr. Smith, MRN 4455321, call 555-123-4567, "
                                    "jo@example.org, 94-year-old, ZIP 02139, SSN 123-45-6789.")}
    assert kinds >= {"date", "name", "record number", "phone", "email", "age over 89", "zip code", "ssn"}
    assert phi_scan("Pt with T2DM and CKD stage 3a. HTN.") == []


def test_coder_codes_forms():
    row = {"suggested_codes": "E11.9 I10"}
    assert coder_codes({**row, "coder_codes": ""}) is None
    assert coder_codes({**row, "coder_codes": "="}) == ["E11.9", "I10"]
    assert coder_codes({**row, "coder_codes": "none"}) == []
    assert coder_codes({**row, "coder_codes": "-I10 +I12.9"}) == ["E11.9", "I12.9"]
    assert coder_codes({**row, "coder_codes": "e11.22; n18.31, I12.9"}) == ["E11.22", "N18.31", "I12.9"]


def test_export_import_score(tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("T2DM and CKD. HTN.\n\nCough. Fever.\n\nSeen by Dr. Smith on 03/14/2026. Gout.\n", encoding="utf-8")
    tab = load_default()
    coder = RuleCoder(ClinicalLinker(LEX), data_path("icd10cm_rules.ace"), ontology=tab)
    out = tmp_path / "review.csv"
    rows = export(read_notes(notes), coder, out, ontology=tab)
    assert [r["suggested_codes"] for r in rows][:2] == ["E11.22 I12.9 N18.9", "R05.9 R50.9"]
    assert "rule DM_CKD" in rows[0]["suggestions"] and "Type 2 diabetes mellitus with diabetic chronic kidney disease" in rows[0]["suggestions"]
    assert "name: Dr. Smith" in rows[2]["phi_warnings"]
    assert (tmp_path / "review.proofs.jsonl").exists()
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    rows[0]["coder_codes"], rows[1]["coder_codes"] = "=", "-R50.9 +Q99.99"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    gold, problems = import_review(out, tmp_path / "gold.jsonl", tab)
    assert [g["codes"] for g in gold] == [["E11.22", "I12.9", "N18.9"], ["R05.9", "Q99.99"]]
    assert any("Q99.99 is not a billable" in p for p in problems)
    r = score(out)
    assert r["reviewed"] == 2 and r["exact_notes"] == 1 and r["coder_added"] == [("Q99.99", 1)]
    assert json.loads((tmp_path / "gold.jsonl").read_text().splitlines()[0])["suggested"] == ["E11.22", "I12.9", "N18.9"]


def test_specific_finding_counts_as_rule_concept():
    lex = dict(LEX)
    lex["chronic kidney disease stage 3a"] = {"PRESENT_UNSPECIFIED": "N18.31"}
    linker = ClinicalLinker(lex, exact_only=["chronic kidney disease stage 3a"])
    plain = RuleCoder(linker, data_path("icd10cm_rules.ace"))
    assert sorted(plain.code("T2DM and CKD stage 3a. HTN.").codes) == ["E11.22", "I12.9", "N18.31"]
    tab = RuleCoder(linker, data_path("icd10cm_rules.ace"), ontology=load_default())
    assert tab.code("T2DM and CKD stage 3a. HTN.").codes == ["E11.22", "I12.9", "N18.31"]   # N18: code first E11.22, I12


def test_cli(tmp_path, capsys):
    from yappu_fsm.cli import main
    notes = tmp_path / "n.jsonl"
    notes.write_text(json.dumps({"id": "a1", "note": "T2DM. Rt CTS."}) + "\n", encoding="utf-8")
    assert main(["review", "export", str(notes), "--out", str(tmp_path / "r.csv")]) == 0
    assert main(["review", "score", str(tmp_path / "r.csv")]) == 0
    assert "reviewed 0 notes" in capsys.readouterr().out
