"""Coder review: turn real (de-identified) notes into a gold set a certified coder has checked.

    yappu review export notes.txt --out review.csv     # suggestions + proofs + PHI warnings
    (a coder fills in coder_codes in Excel / Sheets / LibreOffice)
    yappu review import review.csv --out gold.jsonl    # coder decisions -> code-level gold set
    yappu review score review.csv                      # how the system did against the coder

The export shows each suggestion with its Tabular description and the rule behind it, so the
coder judges the reasoning as well as the code. The coder's column is the gold. Write "=" to
accept the suggestions as they are, "none" for a note that gets no code, or the codes
separated by spaces, commas or semicolons. The coder can also add "+CODE" or "-CODE" to edit the
suggestions.

``phi_scan`` flags text that looks like protected health information (dates, phone numbers,
e-mail, record numbers, ages over 89, names after titles, ZIP codes). It is a warning, not a
de-identifier: notes must be de-identified before they are exported, and a person checks.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

CODE = re.compile(r"\b[A-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?\b")
FIELDS = ["note_id", "note", "suggested_codes", "suggestions", "review_hints", "phi_warnings",
          "coder_codes", "coder_comment", "reviewer"]

PHI_PATTERNS: List[Tuple[str, str]] = [
    ("date", r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b\d{4}-\d{2}-\d{2}\b|"
             r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.? \d{1,2}(?:st|nd|rd|th)?,? \d{4}\b"),
    ("phone", r"(?:\+?\d{1,3}[ .-]?)?\(?\b\d{3}\)?[ .-]\d{3}[ .-]\d{4}\b"),
    ("email", r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"),
    ("record number", r"\b(?:mrn|medical record|account|acct|ssn|patient id|pt id)\b\W{0,3}[#:]?\s*[A-Z0-9-]{4,}"),
    ("ssn", r"\b\d{3}-\d{2}-\d{4}\b"),
    ("age over 89", r"\b(?:9\d|1[0-2]\d)[- ](?:year|yr)s?[- ]old\b|\bage[ :]+(?:9\d|1[0-2]\d)\b"),
    ("name", r"\b(?:[Mm]r|[Mm]rs|[Mm]s|[Mm]iss|[Dd]r)\.? [A-Z][a-z]+|\b[Pp]atient name\s*:\s*\S+"),
    ("zip code", r"\b\d{5}(?:-\d{4})?\b"),
    ("url or ip", r"\bhttps?://\S+|\b\d{1,3}(?:\.\d{1,3}){3}\b"),
]


def phi_scan(text: str) -> List[Tuple[str, str]]:
    """``(kind, matched text)`` for text that looks like PHI. Heuristic; a warning only."""
    out = []
    for kind, pat in PHI_PATTERNS:
        flags = re.IGNORECASE if kind not in ("name",) else 0
        for m in re.finditer(pat, text, flags):
            out.append((kind, m.group(0)))
    return out


def read_notes(path) -> List[Tuple[str, str]]:
    """``(note_id, text)`` from a .jsonl file ({"id"?, "note"}) or a text file with notes separated
    by blank lines."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix == ".jsonl":
        rows = [json.loads(l) for l in text.splitlines() if l.strip()]
        return [(str(r.get("id", i + 1)), r["note"]) for i, r in enumerate(rows)]
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    return [(str(i + 1), b) for i, b in enumerate(blocks)]


def export(notes: Sequence[Tuple[str, str]], coder, out, setting: str = "outpatient", ontology=None,
           block_phi: bool = False) -> List[dict]:
    """Write the review sheet (CSV) and a JSONL with the full proofs next to it."""
    rows, full = [], []
    for nid, text in notes:
        phi = phi_scan(text)
        if phi and block_phi:
            raise ValueError(f"note {nid} looks like it contains PHI: {phi[:3]} (de-identify it first)")
        res = coder.code(text, setting)
        desc = (lambda c: ontology.desc(c) if ontology is not None and c in ontology else "")
        sugg = []
        for c in res.codes:
            rules = sorted({m.group(1).split(".")[0] for l in res.proofs.get(c, []) for m in [re.search(r"\[([A-Z][A-Z0-9_]*(?:\.\d+)?)\]", l)] if m})
            src = next((f for f in res.findings if c in f.codes or c in (f.candidates if hasattr(f, "candidates") else [])), None)
            why = []
            if src is not None:
                why.append(f"from '{src.raw_mention}'" + ("" if src.assertion == "PRESENT" else f" ({src.assertion.lower()})"))
            if rules:
                why.append("rule " + ", ".join(rules))
            sugg.append(f"{c} {desc(c)}".strip() + (f"  [{'; '.join(why)}]" if why else ""))
        hints = list(res.hints) + [f"{c}: needs a 7th character" for c in res.incomplete] + \
            [f"conflict {a}/{b}" for a, b, _ in res.conflicts]
        rows.append({"note_id": nid, "note": text, "suggested_codes": " ".join(res.codes),
                     "suggestions": "\n".join(sugg), "review_hints": "\n".join(hints),
                     "phi_warnings": "; ".join(f"{k}: {v}" for k, v in phi), "coder_codes": "",
                     "coder_comment": "", "reviewer": ""})
        full.append({"note_id": nid, "note": text, "codes": res.codes, "blocked": sorted(res.blocked),
                     "report": res.report(), "phi_warnings": phi})
    out = Path(out)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    out.with_suffix(".proofs.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in full),
                                                encoding="utf-8")
    return rows


def coder_codes(row: dict) -> Optional[List[str]]:
    """The coder's codes for one row, or None if the row was not reviewed yet."""
    raw = (row.get("coder_codes") or "").strip()
    if not raw:
        return None
    sugg = (row.get("suggested_codes") or "").split()
    if raw in ("=", "same", "accept"):
        return sugg
    if raw.lower() in ("none", "-", "no code", "0"):
        return []
    if re.fullmatch(r"(?:[+-][A-Z0-9.]+[\s,;]*)+", raw):       # edits to the suggestions
        codes = list(sugg)
        for sign, c in re.findall(r"([+-])([A-Z0-9.]+)", raw):
            if sign == "+" and c not in codes:
                codes.append(c)
            if sign == "-" and c in codes:
                codes.remove(c)
        return codes
    return [c for c in re.split(r"[\s,;]+", raw.upper()) if c]


def read_review(path) -> List[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def import_review(path, out=None, ontology=None) -> Tuple[List[dict], List[str]]:
    """Reviewed rows -> gold rows {"note", "codes", "reviewer", "suggested"}; plus problems such
    as codes that are not billable FY codes."""
    gold, problems = [], []
    for r in read_review(path):
        codes = coder_codes(r)
        if codes is None:
            continue
        for c in codes:
            if not CODE.fullmatch(c):
                problems.append(f"note {r['note_id']}: '{c}' is not a code")
            elif ontology is not None and not ontology.billable(c):
                problems.append(f"note {r['note_id']}: {c} is not a billable FY{ontology.year} code")
        if r.get("phi_warnings"):
            problems.append(f"note {r['note_id']}: PHI warnings were not cleared ({r['phi_warnings'][:60]})")
        gold.append({"note": r["note"], "codes": codes, "reviewer": r.get("reviewer", ""),
                     "suggested": (r.get("suggested_codes") or "").split(), "comment": r.get("coder_comment", "")})
    if out:
        Path(out).write_text("".join(json.dumps(g, ensure_ascii=False) + "\n" for g in gold), encoding="utf-8")
    return gold, problems


def score(path) -> dict:
    """Suggestions vs the coder, on the reviewed rows of a sheet: precision / recall / F1 / MCC
    over (note, code) pairs, plus the codes most often added or removed by the coder."""
    from collections import Counter

    from .clinical.metrics import mcc

    rows = [r for r in read_review(path) if coder_codes(r) is not None]
    sugg = [set((r.get("suggested_codes") or "").split()) for r in rows]
    gold = [set(coder_codes(r)) for r in rows]
    universe = sorted(set().union(*sugg, *gold)) if rows else []
    tp = sum(len(s & g) for s, g in zip(sugg, gold))
    fp = sum(len(s - g) for s, g in zip(sugg, gold))
    fn = sum(len(g - s) for s, g in zip(sugg, gold))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    added = Counter(c for s, g in zip(sugg, gold) for c in g - s)
    removed = Counter(c for s, g in zip(sugg, gold) for c in s - g)
    return {"reviewed": len(rows), "exact_notes": sum(s == g for s, g in zip(sugg, gold)),
            "precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
            "mcc": round(mcc([str(c in g) for g in gold for c in universe],
                             [str(c in s) for s in sugg for c in universe]), 4) if universe else 0.0,
            "coder_added": added.most_common(10), "coder_removed": removed.most_common(10)}
