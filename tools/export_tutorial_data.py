"""Export real traces from the package for docs/tutorial.html."""
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from yappu_fsm import data_path  # noqa: E402
from yappu_fsm.clinical import ClinicalLinker, evaluate, load_lexicon  # noqa: E402
from yappu_fsm.clinical.metrics import align  # noqa: E402
from yappu_fsm.lexicon import VenbaLexicon  # noqa: E402

LEX = load_lexicon(data_path("icd10cm_example_lexicon.json"))
NOTES = [
    "Pt has lt knee osteoarthritus and mild NPDR OD. Denies SOB, but has uncontrolled HTN. R/O CAP.",
    "No fever aside from mild cough. Return if headache worsens.",
    "Pneumonia in the left lower lobe was ruled out. No history of MI.",
    "Denies SOB, history of MI. Father had colon cancer.",
    "Probable pneumonia, start antibiotics. Rt CTS confirmed on EMG.",
    "No change in hypertension since last visit. Bilateral hip pain worse on stairs.",
]
RULE_NOTES = [
    "Pt with T2DM and CKD. Also HTN. Probable CAP. Cough for three days.",
    "Pneumonia confirmed on imaging. Cough and fever for three days.",
    "T1DM noted; also T2DM per old records.",
    "Cough for three days. Family history of HTN. Probable CAP. Pt with T2DM and CKD.",
    "History of CVA. Headache. Left knee osteoarthritis.",
    "HTN. CKD not related to hypertension. T2DM.",
    "Severe sepsis. Sepsis.",
    "Rt femoral neck fracture, initial encounter. Cough.",
    "Femoral neck fracture, routine healing.",
    "T1DM and T2DM both listed. Mild NPDR OD.",
    "Septic shock. Sepsis. Long term insulin use. T2DM.",
]


def trace(linker, note):
    expanded = linker.expand_abbreviations(note)
    clauses = []
    for clause in linker.split_clauses(expanded):
        cl = clause.lower()
        toks = linker._tokens(cl)
        if not toks:
            continue
        trig = linker._triggers(cl)
        lats = linker._laterality_mentions(cl, toks)
        lat_spans = [{"label": m["label"], "c0": toks[m["t0"]][1], "c1": toks[m["t1"]][2]} for m in lats]
        ents = []
        post = linker._post_hits(cl)
        for e in linker.match_entities(toks):
            a = linker._assertion(cl, trig, e["c0"], e["c1"])
            scope = None
            pre = [t for t in trig if t[1] <= e["c0"]]
            if pre:
                t = max(pre, key=lambda t: t[1])
                n = linker._ntok(cl[t[1]:e["c0"]])
                scope = {"dir": "pre", "c0": t[0], "c1": t[1], "state": t[2], "dist": n,
                         "conj": linker._conj_between(cl, t[1], e["c0"]), "used": n <= linker.max_scope and not linker._conj_between(cl, t[1], e["c0"])}
            po = [t for t in post if t[0] >= e["c1"]]
            if po:
                t = min(po, key=lambda t: t[0])
                n = linker._ntok(cl[e["c1"]:t[0]])
                ok = n <= linker.max_scope and not linker._conj_between(cl, e["c1"], t[0])
                if ok or scope is None or not scope["used"]:
                    scope = {"dir": "post", "c0": t[0], "c1": t[1], "state": t[2], "dist": n,
                             "conj": linker._conj_between(cl, e["c1"], t[0]), "used": ok}
            lat, dist = linker._bind_laterality(e["t0"], e["t1"], lats)
            ents.append({"raw": e["raw"], "entity": e["entry"]["canonical"], "match": e["match_type"],
                         "score": e["score"], "c0": e["c0"], "c1": e["c1"], "assertion": a,
                         "laterality": lat, "dist": dist, "scope": scope})
        conj = [{"c0": m.start(), "c1": m.end()} for p in linker.CONJ for m in re.finditer(p, cl)]
        clauses.append({"text": clause, "conj": conj, "post": [{"c0": a, "c1": b, "state": s} for a, b, s in post],
                        "triggers": [{"c0": a, "c1": b, "state": s} for a, b, s in trig],
                        "lats": lat_spans, "entities": ents})
    findings = {s: [f.to_dict() for f in ClinicalLinker(LEX, setting=s).process(note)]
                for s in ("outpatient", "inpatient")}
    return {"note": note, "expanded": expanded, "clauses": clauses, "findings": findings}


def tokenization():
    from yappu_fsm.decoding import token_bytes_table
    from yappu_fsm.demo import build_tiny_model
    from yappu_fsm.lexicon import SAMPLE_WORDS
    codes = [c for v in LEX.values() for vv in v.values() for c in ([vv] if isinstance(vv, str) else vv)]
    tok, _ = build_tiny_model([" ".join(SAMPLE_WORDS)] * 4 + ["CODES: " + "; ".join(codes)] * 4)
    table = token_bytes_table(tok)
    out = []
    for text in ["வண்ண நிலவொளி", "கூடினால்", "CODES: E11.3291; I10"]:
        ids = tok(text, add_special_tokens=False)["input_ids"]
        out.append({"text": text, "tokens": [{"id": i, "hex": table[i].hex(" "),
                    "text": table[i].decode("utf-8", errors="replace")} for i in ids],
                    "utf8": text.encode().hex(" ")})
    return out, len(tok)


def confusion():
    r = evaluate(ClinicalLinker(LEX), data_path("gold_assertions.jsonl"))
    t, p = [], []
    for line in pathlib.Path(data_path("gold_assertions.jsonl")).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        pred = [(f.entity, f.assertion, f.laterality) for f in ClinicalLinker(LEX).process(row["note"])]
        for g, q in align([tuple(x) for x in row["gold"]], pred):
            t.append(g[1] if g else "NONE")
            p.append(q[1] if q else "MISSED")
    labels = sorted(set(t) | set(p), key=["PRESENT", "NEGATED", "UNCERTAIN", "HISTORICAL", "FAMILY_HISTORY", "MISSED", "NONE"].index)
    m = [[sum(1 for a, b in zip(t, p) if a == x and b == y) for y in labels] for x in labels]
    return {"labels": labels, "matrix": m, "summary": {k: v for k, v in r.items() if k != "errors"},
            "errors": r["errors"]}


def rules_data():
    """The rule workbench runs the Datalog coder *with* the Tabular List (bundled subset), so
    the browser engine sees TAB_EXCL1 / TAB_SEQ / TAB_MANIF and the Tabular facts, and computes
    the same Code also / Excludes2 review hints."""
    from yappu_fsm.ontology import load_default
    from yappu_fsm.ontology.tabular import refs as tab_refs
    from yappu_fsm.rules import RuleCoder
    from yappu_fsm.rules.datalog import Var
    tab = load_default(allow_subset=True)
    coder = RuleCoder(ClinicalLinker(LEX), data_path("icd10cm_rules.ace"), ontology=tab)
    strata = coder.program.strata()
    level = {id(r): i for i, st in enumerate(strata) for r in st}
    enc = lambda a: {"v": a.name} if isinstance(a, Var) else a
    lit = lambda l: {"pred": l.pred, "args": [enc(a) for a in l.args], "neg": l.negated}
    clauses = [{"rid": r.rid, "base": r.rid.split(".")[0], "head": lit(r.head), "body": [lit(b) for b in r.body],
                "stratum": level[id(r)], "text": str(r)} for r in coder.program.rules]
    rules = [{"rid": r.rid, "text": r.text, "paraphrase": r.paraphrase()} for r in coder.rules]
    notes = []
    for n in RULE_NOTES:
        entry = {"note": n, "findings": [], "facts": {}, "expected": {}}
        for setting in ("outpatient", "inpatient"):
            res = coder.code(n, setting)
            entry["facts"][setting] = [list(f) for f in res.facts]
            entry["expected"][setting] = {"codes": res.codes, "blocked": sorted(res.blocked),
                                          "conflicts": [[a, b] for a, b, _ in res.conflicts]}
            if res.incomplete:
                entry["expected"][setting]["incomplete"] = res.incomplete
            if res.hints:
                entry["expected"][setting]["hints"] = res.hints
            entry["findings"] = [{"entity": f.entity, "assertion": f.assertion, "codes": f.codes} for f in res.findings]
        notes.append(entry)
    # expected results with each rule disabled (for the JS port test)
    ablation = {}
    from yappu_fsm.rules import RuleCoder as RC
    for r in coder.rules:
        sub = RC(ClinicalLinker(LEX), [x for x in coder.rules if x.rid != r.rid], ontology=tab)
        ablation[r.rid] = {n: sub.code(n, "inpatient").codes for n in RULE_NOTES}
    # the Tabular notes the browser needs for review hints, for every code that can come up
    codes = set(coder.rule_codes)
    for n in notes:
        for setting in ("outpatient", "inpatient"):
            codes |= {f[2] for f in n["facts"][setting] if f[0] == "code"}
            codes |= {f[3] for f in n["facts"][setting] if f[0] == "candidate"}
            codes |= set(n["expected"][setting]["codes"])
    for v in ablation.values():
        for cs in v.values():
            codes |= set(cs)
    code_also = {c: [[o, t, [list(r) for r in tab_refs(t)]] for o, t in tab.notes(c, "codeAlso")]
                 for c in sorted(codes) if c in tab and tab.notes(c, "codeAlso")}
    excl2 = {}
    for a, b, note in tab.excludes2_pairs(sorted(c for c in codes if c in tab)):
        excl2.setdefault(f"{a}|{b}", []).append(note)
    return {"rules": rules, "clauses": clauses, "notes": notes, "ablation": ablation,
            "datalog": coder.program.to_text(), "tabular": {"year": tab.year, "codeAlso": code_also, "excl2": excl2}}


def grammar_spec():
    """Everything the JS port of AceGrammar needs (docs/src/acegrammar.js)."""
    from yappu_fsm.rules.ace import KINDS
    from yappu_fsm.rules.translate import (ENCOUNTER_WORDS, SETTING_WORDS, SEVENTH_CHARS, VAR_NAMES, AceGrammar,
                                           known_codes)
    rules_text = pathlib.Path(data_path("icd10cm_rules.ace")).read_text(encoding="utf-8")
    g = AceGrammar(LEX, known_codes(LEX, rules_text))
    return {"cond": g.cond, "conseq": g.conseq, "concepts": g.concepts, "codes": g.codes, "families": g.families,
            "kinds": list(KINDS), "settings": list(SETTING_WORDS), "encounters": list(ENCOUNTER_WORDS),
            "chars": list(SEVENTH_CHARS), "varNames": list(VAR_NAMES)}


def translator_data():
    """Pattern scores on every guideline gold set, and the LLM results committed under docs/eval/."""
    from yappu_fsm.rules.translate import PatternTranslator, evaluate_translator
    tr = PatternTranslator(ClinicalLinker(LEX), LEX)
    sets = ["gold_guidelines.jsonl", "gold_guidelines_heldout.jsonl", "gold_guidelines_wild.jsonl",
            "gold_guidelines_official.jsonl"]
    pat = {}
    for g in sets:
        r = evaluate_translator(tr, data_path(g), LEX)
        pat[g] = {k: r[k] for k in ("n", "parse_rate", "precision", "equivalence", "decision_mcc", "flagged",
                                    "auto_precision")}
        if r["by_why"]:
            pat[g]["by_why"] = r["by_why"]
    llm = []
    for f in sorted((ROOT / "docs" / "eval").glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        llm.append({"model": d["model"], "samples": d.get("samples", 1),
                    "results": {k: {m: v[m] for m in ("n", "parse_rate", "precision", "equivalence", "decision_mcc",
                                                      "flagged", "auto_precision") if m in v}
                                for k, v in d["results"].items()},
                    "traces": d.get("traces", [])})
    return {"patterns": pat, "llm": llm}


def ontology_data():
    """Code explorer and Tabular-aware coding examples (bundled subset, so it builds offline)."""
    from yappu_fsm.ontology import load_default
    from yappu_fsm.rules import RuleCoder
    tab = load_default(allow_subset=True)
    codes = ["E11.3291", "E11.22", "N18.9", "I12.9", "I11.0", "R65.21", "Z79.4", "Z87.891", "F17.210", "S72.001"]
    show = {c: tab.show(c) for c in codes if c in tab}
    coder = RuleCoder(ClinicalLinker(LEX), data_path("icd10cm_rules.ace"), ontology=tab)
    examples = []
    for n in ["T1DM and T2DM both listed. Mild NPDR OD.", "Septic shock. Sepsis. Long term insulin use. T2DM.",
              "Former smoker, current smoker. HTN and heart failure.", "Hypertensive urgency.",
              "Acute sinusitis. Chronic sinusitis."]:
        r = coder.code(n)
        examples.append({"note": n, "codes": r.codes, "conflicts": [[a, b] for a, b, _ in r.conflicts],
                         "hints": r.hints, "report": r.report()})
    return {"year": tab.year, "show": show, "examples": examples}


def index_data(sample=2500, seed=5):
    """A sample of the Index lexicon for the in-browser lookup, plus the code-level scores."""
    import random

    from yappu_fsm.clinical.metrics import evaluate_codes
    from yappu_fsm.ontology.index import index_linker, load_default_index
    idx = load_default_index()
    if idx is None:
        return None
    L = index_linker(LEX, idx.entries)
    curated = ClinicalLinker(LEX)
    scores = {}
    for g in ("gold_codes_index.jsonl", "gold_codes_index_heldout.jsonl", "gold_codes_index_heldout2.jsonl",
              "gold_codes_index_heldout3.jsonl"):
        scores[g] = {}
        for name, lk in (("curated", curated), ("index", L)):
            r = evaluate_codes(lambda n: ClinicalLinker.allowed_codes(lk.process(n)), data_path(g))
            scores[g][name] = {k: r[k] for k in ("n", "precision", "recall", "f1", "mcc")}
            if name == "index":
                scores[g]["errors"] = r["errors"]
    rng = random.Random(seed)
    keys = sorted(k for k in idx.entries if " " in k and len(k) < 48)
    pick = set(rng.sample(keys, min(sample, len(keys))))
    for g in ("gold_codes_index.jsonl", "gold_codes_index_heldout.jsonl", "gold_codes_index_heldout2.jsonl",
              "gold_codes_index_heldout3.jsonl"):
        for line in pathlib.Path(data_path(g)).read_text(encoding="utf-8").splitlines():
            for f in L.process(json.loads(line)["note"]):
                pick.add(f.entity)
    pick |= {"chronic kidney disease", "acute appendicitis", "iron deficiency anemia", "kidney stone", "smoker",
             "chronic kidney disease stage 3a", "acute on chronic systolic heart failure",
             "dementia in alzheimer's disease", "anemia in neoplastic disease", "sickle-cell anemia"}
    entries = {k: idx.entries[k] for k in sorted(pick) if k in idx.entries}
    return {"n_entries": len(idx.entries), "n_combinations": len(idx.combinations), "sample": entries,
            "stats": dict(idx.stats), "scores": scores}


def vision_data(video=None, model=None, frames=300):
    """Run the real monochrome pipeline on a clip; skipped when model or video are missing."""
    import base64
    import os
    import time

    video = pathlib.Path(video or os.environ.get("YAPPU_TEST_VIDEO", "/home/claude/vision_assets/vtest.avi"))
    model = pathlib.Path(model or os.environ.get("YAPPU_YOLOX_NANO", pathlib.Path.home() / ".cache/yappu/yolox_nano.onnx"))
    if not (video.exists() and model.exists()):
        return None
    import cv2

    from yappu_fsm.vision.detector import YoloxNano
    from yappu_fsm.vision.events import EventEngine, parse_vision_rules, parse_zone
    from yappu_fsm.vision.pipeline import VisionPipeline, draw
    from yappu_fsm.vision.tracker import BotSortLite

    zones = [parse_zone("restricted=0,0,0.4,1")]
    rules = parse_vision_rules(pathlib.Path(data_path("vision_rules.ace")).read_text(encoding="utf-8"))
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 10
    pipe = VisionPipeline(YoloxNano(str(model), classes=["person", "cell phone", "cup", "bottle", "laptop", "book"]),
                          BotSortLite(frame_rate=fps), EventEngine(rules, zones))
    snaps, alerts, ms, ndet = [], [], {"detect": [], "track": [], "rules": []}, []
    for i in range(frames):
        ok, frame = cap.read()
        if not ok:
            break
        res = pipe.process(frame, i / fps)
        for k in ms:
            ms[k].append(res.ms[k])
        ndet.append(len([d for d in res.detections if d.score >= 0.5]))
        for e in res.events:
            alerts.append({"t": round(e.t, 2), "kind": e.kind, "subject": e.subject, "event": e.event, "proof": e.proof})
        if i in (90, 190):
            img = draw(res, zones, pipe.engine.alerts.active())
            ok, buf = cv2.imencode(".jpg", cv2.resize(img, (576, 432)), [cv2.IMWRITE_JPEG_QUALITY, 72])
            snaps.append({"frame": i, "t": round(i / fps, 1), "jpg": base64.b64encode(buf.tobytes()).decode(),
                          "dets": [{"label": d.label, "score": round(d.score, 2)} for d in res.detections if d.score >= 0.3][:12]})
    tracks = []
    for tr in pipe.tracker.removed + pipe.tracker.tracks:
        if not any("CONFIRMED" in h for h in tr.history):
            continue
        segs, cur, start = [], None, None
        for h in tr.history:
            f, change = h.split(":")
            new = change.split("->")[1]
            if cur is not None:
                segs.append([cur, start, int(f)])
            cur, start = new, int(f)
        segs.append([cur, start, pipe.tracker.frame if cur != "REMOVED" else start])
        tracks.append({"id": tr.tid, "segs": [s for s in segs if s[0] != "REMOVED" and s[2] > s[1]]})
    tracks.sort(key=lambda t: t["id"])
    avg = {k: round(sum(v) / len(v), 2) for k, v in ms.items()}
    return {"fps": fps, "frames": len(ndet), "snaps": snaps, "alerts": alerts, "tracks": tracks, "ms": avg,
            "ndet": ndet, "rules": [r.text for r in rules]}


def timer_reference():
    """Deterministic presence pattern + Python Timer/AlertMachine output, to test the JS port."""
    import random

    from yappu_fsm.vision.events import AlertMachine, Timer
    rng = random.Random(3)
    fps, seen = 10, []
    for i in range(300):
        t = i / fps
        seen.append(bool(5 <= t < 17 and rng.random() > 0.25) or bool(22 <= t < 22.8 and rng.random() > 0.25))
    out = {}
    for grace, thr in [(0.7, 2.0), (0.0, 2.0), (1.5, 1.0)]:
        timer, alerts, active = Timer(grace), AlertMachine(0.0), []
        for i, s in enumerate(seen):
            t = i / fps
            timer.observe(("in", "1", "z"), s, t)
            derived = {("1", "x")} if timer.duration(("in", "1", "z"), t) >= thr else set()
            alerts.step(derived, t, {})
            active.append(bool(alerts.active()))
        out[f"{grace}|{thr}"] = active
    return {"seen": seen, "fps": fps, "expected": out}


def gold_summary():
    out = []
    for name, label in [("gold_assertions.jsonl", "original synthetic set"), ("gold_negex.jsonl", "NegEx tuning set"),
                        ("gold_negex_heldout.jsonl", "NegEx second set")]:
        r = evaluate(ClinicalLinker(LEX), data_path(name))
        out.append({"name": name, "label": label, "assertion_mcc": r["assertion_mcc"], "codable_mcc": r["codable_mcc"],
                    "n": r["n_pairs"]})
    return out


def main():
    lex = VenbaLexicon.sample()
    toks, vocab = tokenization()
    data = {
        "traces": [trace(ClinicalLinker(LEX), n) for n in NOTES],
        "tokenization": toks, "vocab_size": vocab,
        "confusion": confusion(),
        "lexicon": [{"w": e.word, "a": e.asai, "c": e.category, "f": e.final_ok, "e": e.ethukai, "m": e.monai}
                    for e in lex.entries],
        "icd_lexicon_size": len(LEX),
        "rules": rules_data(),
        "grammar": grammar_spec(),
        "translator": translator_data(),
        "ontology": ontology_data(),
        "index": index_data(),
    "vision": vision_data(),
    "timer_ref": timer_reference(),
        "gold_sets": gold_summary(),
        # measured in this repo's sandbox (Python 3.13, CPU), see README "Performance"
        "heldout_before_after": {"before": {"assertion_mcc": 0.619, "codable_mcc": 0.539},
                                 "after_first_run": {"assertion_mcc": 0.861, "codable_mcc": 0.811}},
        "bench": {"sizes": [32, 1000, 5000, 20000, 100000], "full_scan_ms": [3.14, 125.49, 691.32, 2434.94, None],
                  "indexed_ms": [0.19, 0.19, None, 0.35, 0.42], "rules_ms": 0.30, "linker_ms": 0.14},
    }
    out = ROOT / "docs" / "tutorial_data.json"
    out.parent.mkdir(exist_ok=True)
    if out.exists():                       # keep sections whose inputs are not available here
        old = json.loads(out.read_text(encoding="utf-8"))
        for k in ("vision", "index"):
            if data.get(k) is None and old.get(k) is not None:
                data[k] = old[k]
                print(f"kept the previously exported '{k}' data (its inputs are not available)")
    out.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
