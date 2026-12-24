"""Command-line interface: ``yappu <command> ...``"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import data_path
from .prosody import SEER, eetrucheer_vaipadu, format_venba, validate_nerisai_venba
from .tamil import encode, ethukai_key, monai_key, split_display


def cmd_asai(a):
    for w in a.words:
        code = encode(w)
        vp, cat = SEER.get(code, (eetrucheer_vaipadu(w), "Orasai/final" if eetrucheer_vaipadu(w) else None))
        print(f"{w:<16} {split_display(w):<18} {code:<4} {(vp or '-'):<14} {(cat or '-'):<12} "
              f"ethukai={ethukai_key(w)} monai={monai_key(w)}")


def cmd_validate(a):
    text = sys.stdin.read() if a.poem in (None, "-") else a.poem
    rep = validate_nerisai_venba(text, strict_ethukai=a.strict)
    print("\n".join(rep.lines()))
    return 0 if rep.valid else 1


def _linker(path, setting="outpatient", index=False):
    """index=True: curated lexicon + the lexicon built from the ICD-10-CM Alphabetic Index."""
    from .clinical import ClinicalLinker, load_lexicon
    lex = load_lexicon(path or data_path("icd10cm_example_lexicon.json"))
    if index:
        from .ontology.index import index_linker, load_default_index
        idx = load_default_index()
        if idx is None:
            raise SystemExit("no Index lexicon found: run `yappu ontology fetch`")
        return index_linker(lex, idx.entries, setting=setting)
    return ClinicalLinker(lex, setting=setting)


def _ontology(arg):
    """--ontology [PATH]: a Tabular cache/XML/zip, or the default (full cache, else bundled subset)."""
    if arg is None:
        return None
    from .ontology import Tabular, load_default
    tab = load_default() if arg == "default" else Tabular.load(arg)
    if tab is None:
        raise SystemExit("no Tabular List found: run `yappu ontology fetch` or pass --ontology PATH")
    return tab


def _coder(lexicon, rules, backend="datalog", ontology=None, index=False):
    from .rules import RuleCoder
    rules = data_path("icd10cm_rules.ace") if rules in (None, "default") else rules
    if index:
        from pathlib import Path as _P
        from .ontology.index import combination_rules, load_default_index, merge
        from .clinical import load_lexicon
        idx = load_default_index()
        tab = ontology or _ontology("default")
        cur = load_lexicon(lexicon or data_path("icd10cm_example_lexicon.json"))
        text = _P(rules).read_text(encoding="utf-8") if _P(str(rules)).exists() else rules
        text += "\n" + "\n".join(combination_rules(idx.combinations, merge(cur, idx.entries), tab))
        return RuleCoder(_linker(lexicon, index=True), text, ontology=ontology)
    if backend == "asp":
        if ontology is not None:
            raise SystemExit("--ontology is supported by the Datalog backend only")
        from .rules.asp import AspRuleCoder
        return AspRuleCoder(_linker(lexicon), rules)
    return RuleCoder(_linker(lexicon), rules, ontology=ontology)


def cmd_code(a):
    text = sys.stdin.read() if a.note in (None, "-") else a.note
    if a.alternatives and a.rules is None:
        a.rules = "default"
    if a.ontology is not None and a.rules is None:
        a.rules = "default"
    if a.rules is not None:
        coder = _coder(a.lexicon, a.rules, "asp" if a.alternatives else a.backend, _ontology(a.ontology), a.index)
        res = coder.code(text, a.setting)
        alts = coder.alternatives(text, a.setting) if a.alternatives else None
        if a.json:
            out = {"codes": res.codes, "blocked": list(res.blocked),
                   "conflicts": [[x, y] for x, y, _ in res.conflicts], "proofs": res.proofs}
            if alts is not None:
                out["alternatives"] = alts
            print(json.dumps(out, ensure_ascii=False, indent=2))
        else:
            print(res.report())
            if alts is not None:
                print("\nvalid code sets (Excludes1 resolved, fewest codes dropped):")
                for i, c in enumerate(alts, 1):
                    print(f"  {i}. {', '.join(c) or '(none)'}")
        return
    L = _linker(a.lexicon, a.setting, a.index)
    findings = L.process(text)
    if a.json:
        print(json.dumps([f.to_dict() for f in findings], ensure_ascii=False, indent=2))
    else:
        for f in findings:
            print(f"{f.raw_mention:<28} -> {f.entity:<42} {f.match_type:<15} {f.assertion:<15} "
                  f"{f.laterality:<11} {','.join(f.codes) or '-':<18} {f.status}")
        print("allowed codes:", ", ".join(L.allowed_codes(findings)) or "(none)")


def cmd_rules(a):
    from .rules import compile_rules, parse_rules
    from .clinical import load_lexicon
    path = a.file or data_path("icd10cm_rules.ace")
    lex = load_lexicon(a.lexicon or data_path("icd10cm_example_lexicon.json"))
    rules = parse_rules(open(path, encoding="utf-8").read(), concepts=lex.keys())
    prog = compile_rules(rules)
    if a.datalog:
        print(prog.to_text())
        return
    if a.asp:
        from .rules.asp import AspProgram
        print(AspProgram(prog).to_text())
        return
    for r in rules:
        print(f"{r.rid}: {r.paraphrase()}")
    print(f"\n{len(rules)} rules OK, {len(prog.rules)} Datalog clauses, {len(prog.strata())} strata")


def cmd_eval(a):
    from .clinical import evaluate
    r = evaluate(_linker(a.lexicon), a.gold or data_path("gold_assertions.jsonl"))
    for k, v in r.items():
        if k != "errors":
            print(f"{k:<20} {v}")
    for e in r["errors"]:
        print("ERROR:", e["note"], "| gold:", e["gold"], "| pred:", e["pred"])


def cmd_serve(a):
    from .server import serve
    srv = serve(a.host, a.port, a.lexicon)
    print(f"OpenAI-compatible endpoint on http://{a.host}:{a.port}/v1/chat/completions")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


def cmd_vision(a):
    from .vision.pipeline import DEFAULT_MODEL, download_model, run
    if a.download:
        download_model()
        if a.source is None:
            return
    events = run(a.source if a.source is not None else "0", a.model or DEFAULT_MODEL, a.zone or ["restricted=0,0,0.4,1"],
                 a.rules, [c.strip() for c in a.classes.split(",")], a.clahe, not a.no_show, a.max_frames, a.gmc,
                 a.log, a.save)
    print(f"{sum(e.kind == 'raised' for e in events)} alerts raised")


def cmd_ace(a):
    import json as _json

    from . import data_path
    from .clinical import load_lexicon
    from .rules.translate import (AceGrammar, evaluate_translator, known_codes, make_translator, review,
                                  split_guidelines, write_rules)

    lex = load_lexicon(a.lexicon or data_path("icd10cm_example_lexicon.json"))
    rules_path = a.rules or data_path("icd10cm_rules.ace")
    rules_text = open(rules_path, encoding="utf-8").read()
    if a.action == "suggest":
        g = AceGrammar(lex, known_codes(lex, rules_text))
        words = g.words_of(a.text or "")
        nxt = g.next_words(words)
        if not nxt and not g.is_complete(words):
            print(f"'{a.text}' is not the start of a rule in the language")
            return 1
        print("complete rule" if g.is_complete(words) else "next: " + "  ".join(nxt[: a.limit]) +
              (f"  ... (+{len(nxt) - a.limit})" if len(nxt) > a.limit else ""))
        return 0
    tr = make_translator(lex, a.backend, a.base_url, a.model, a.api_key or "unused", rules_text, a.attempts,
                         samples=a.samples, sample_temperature=a.temperature, min_agreement=a.min_agreement)
    if a.action == "eval":
        for gold in a.gold or [data_path("gold_guidelines.jsonl"), data_path("gold_guidelines_heldout.jsonl"),
                               data_path("gold_guidelines_wild.jsonl"), data_path("gold_guidelines_official.jsonl")]:
            r = evaluate_translator(tr, gold, lex)
            print(f"{gold.split('/')[-1]:32s} n={r['n']:3d}  parse={r['parse_rate']:.2f}  precision={r['precision']:.2f}"
                  f"  equivalence={r['equivalence']:.2f}  decision MCC={r['decision_mcc']:.2f}"
                  f"  flagged={r['flagged']:.2f}  auto precision={r['auto_precision']:.2f}  flag MCC={r['flag_mcc']:.2f}")
            if a.verbose and r["by_why"]:
                for why, b in sorted(r["by_why"].items()):
                    print(f"   {why:16s} n={b['n']:3d}  rules written={b['ok']:3d}  equivalent={b['equivalent']:3d}")
            if a.verbose:
                for d in r["details"]:
                    if d["flags"] or (d["status"] == "ok" and not d["equivalent"]):
                        print(f"   {'ok ' if d['equivalent'] else 'BAD'} {d['english'][:70]}  {'; '.join(d['flags'])}")
        return 0
    text = a.text if a.text is not None else sys.stdin.read()
    if a.file:
        text = open(a.file, encoding="utf-8").read()
    cands = [tr.translate(g) for g in split_guidelines(text)]
    if a.json:
        print(_json.dumps([c.to_dict() for c in cands], indent=2, ensure_ascii=False))
        return 0
    kept = review(cands, accept_all=a.yes or not a.out, concepts=lex)
    if a.out:
        import os
        existing = open(a.out, encoding="utf-8").read() if os.path.exists(a.out) else ""
        write_rules(kept, a.out, prefix=a.prefix, existing=existing, concepts=lex)
        print(f"\nwrote {len(kept)} rule(s) to {a.out}")
    return 0 if all(c.status != "invalid" for c in cands) else 2


def cmd_ontology(a):
    from .clinical import load_lexicon
    from .ontology import Tabular, check_lexicon, fetch
    from .ontology.tabular import default_path

    if a.action == "fetch":
        p = fetch(a.year, a.dest)
        t = Tabular.load(p)
        print(f"FY{t.year} Tabular List: {len(t.nodes)} nodes, "
              f"{sum(t.billable(c) for c in t.nodes)} billable codes without 7th character -> {p}")
        from .ontology.index import default_index_path, load_lexicon_file
        ip = default_index_path(a.year)
        if ip.exists():
            il = load_lexicon_file(ip)
            print(f"Alphabetic Index lexicon: {len(il.entries)} entries, {len(il.combinations)} 'with' combinations -> {ip}")
        return 0
    tab = _ontology(a.path or "default")
    note = "" if a.path or default_path().exists() else "  (bundled demo subset; run `yappu ontology fetch` for all codes)"
    if a.action == "show":
        for c in a.codes:
            print(tab.show(c) + "\n")
        print(note.strip()) if note else None
        return 0 if all(c in tab for c in a.codes) else 1
    lex = load_lexicon(a.lexicon or data_path("icd10cm_example_lexicon.json"))
    if a.action == "check":
        probs = check_lexicon(tab, lex)
        print("\n".join(probs) or f"all lexicon codes are billable FY{tab.year} codes" + note)
        return 1 if probs else 0
    if a.action == "lookup":
        from .ontology.index import index_linker, load_default_index
        idx = load_default_index()
        if idx is None:
            raise SystemExit("no Index lexicon found: run `yappu ontology fetch`")
        L = index_linker(lex, idx.entries)
        for phrase in a.codes:
            fs = L.process(phrase)
            print(f"{phrase}: " + ("; ".join(f"{f.entity} -> {','.join(f.codes) or '(no code: ' + f.assertion.lower() + ')'}"
                                            for f in fs) or "no entry"))
        return 0
    if a.action == "synonyms":
        from .ontology import synonym_suggestions
        from .clinical import ClinicalLinker
        L = ClinicalLinker(lex)
        for entity, terms in synonym_suggestions(tab, lex).items():
            new = [t for t in terms if not any(f.entity == entity for f in L.process(t))]
            if new:
                print(f"{entity}: " + "; ".join(new))
        return 0
    if a.action == "facts":
        from .rules import RuleCoder
        coder = RuleCoder(_linker(a.lexicon), data_path("icd10cm_rules.ace") if a.rules is None else a.rules,
                          ontology=tab)
        for f in coder.kind_facts:
            if f[0] in ("excl1", "seq"):
                rel = "Excludes1" if f[0] == "excl1" else "before"
                print(f"{f[2]:9s} {rel:9s} {f[3]:9s} | {f[4]}")
        return 0


def cmd_review(a):
    from . import review as R

    tab = _ontology(a.ontology) if a.ontology else None
    if a.action == "export":
        notes = R.read_notes(a.path)
        coder = _coder(a.lexicon, a.rules or "default", "datalog", tab, a.index)
        rows = R.export(notes, coder, a.out, a.setting, tab, block_phi=a.block_phi)
        warn = sum(1 for r in rows if r["phi_warnings"])
        print(f"wrote {len(rows)} notes to {a.out} (+ {Path(a.out).with_suffix('.proofs.jsonl').name})"
              + (f"; {warn} note(s) have PHI warnings: de-identify before sharing" if warn else ""))
        return 0
    if a.action == "import":
        gold, problems = R.import_review(a.path, a.out, tab or _ontology("default"))
        print(f"{len(gold)} reviewed note(s)" + (f" -> {a.out}" if a.out else ""))
        for p in problems:
            print("  problem:", p)
        return 1 if problems else 0
    r = R.score(a.path)
    print(f"reviewed {r['reviewed']} notes, {r['exact_notes']} exactly right; precision {r['precision']:.2f} "
          f"recall {r['recall']:.2f} F1 {r['f1']:.2f} MCC {r['mcc']:.2f}")
    if r["coder_added"]:
        print("  coder added:  ", ", ".join(f"{c} x{n}" for c, n in r["coder_added"]))
    if r["coder_removed"]:
        print("  coder removed:", ", ".join(f"{c} x{n}" for c, n in r["coder_removed"]))
    return 0


def cmd_demo_decode(a):
    from .demo import run_demo
    run_demo(seed=a.seed)


def main(argv=None):
    p = argparse.ArgumentParser(prog="yappu", description="Tamil prosody FSM + clinical ICD-10 linker")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("asai", help="show asai split / seer / ethukai / monai for words")
    s.add_argument("words", nargs="+")
    s.set_defaults(fn=cmd_asai)
    s = sub.add_parser("validate", help="validate a Nerisai Venba (text arg or stdin)")
    s.add_argument("poem", nargs="?")
    s.add_argument("--strict", action="store_true", help="exact 2nd-letter Ethukai")
    s.set_defaults(fn=cmd_validate)
    s = sub.add_parser("code", help="extract entities and ICD-10 codes from a note")
    s.add_argument("note", nargs="?")
    s.add_argument("--lexicon")
    s.add_argument("--json", action="store_true")
    s.add_argument("--setting", choices=["outpatient", "inpatient"], default="outpatient",
                   help="ICD-10-CM guideline for uncertain diagnoses (default: outpatient)")
    s.add_argument("--backend", choices=["datalog", "asp"], default="datalog",
                   help="rule engine for --rules: built-in Datalog (default) or clingo ASP (pip install 'yappu-fsm[asp]')")
    s.add_argument("--alternatives", action="store_true",
                   help="ASP: list every valid code set when Excludes1 conflicts occur (implies --rules --backend asp)")
    s.add_argument("--rules", nargs="?", const="default",
                   help="apply controlled-English coding rules (default rule set, or a .ace file)")
    s.add_argument("--index", action="store_true",
                   help="add the lexicon built from the ICD-10-CM Alphabetic Index (and, with --rules, its "
                        "'with' combinations as rules); needs `yappu ontology fetch`")
    s.add_argument("--ontology", nargs="?", const="default",
                   help="add ICD-10-CM Tabular List facts (Excludes1, code first / use additional code, "
                        "families, chapter kinds); implies --rules. PATH or the default cache")
    s.set_defaults(fn=cmd_code)
    s = sub.add_parser("rules", help="check a controlled-English rules file: paraphrases or Datalog")
    s.add_argument("file", nargs="?")
    s.add_argument("--lexicon")
    s.add_argument("--datalog", action="store_true", help="print the compiled Datalog program")
    s.add_argument("--asp", action="store_true", help="print the same program as clingo ASP")
    s.set_defaults(fn=cmd_rules)
    s = sub.add_parser("eval", help="MCC evaluation on a gold JSONL file")
    s.add_argument("--gold")
    s.add_argument("--lexicon")
    s.set_defaults(fn=cmd_eval)
    s = sub.add_parser("serve", help="run the OpenAI-compatible /v1/chat/completions server")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--lexicon")
    s.set_defaults(fn=cmd_serve)
    s = sub.add_parser("vision", help="monochrome YOLOX-Nano + BoT-SORT-style tracking + rule alerts (camera or video)")
    s.add_argument("--source", help="camera index (default 0) or a video file")
    s.add_argument("--model", help="path to yolox_nano.onnx (default ~/.cache/yappu/yolox_nano.onnx)")
    s.add_argument("--download", action="store_true", help="download yolox_nano.onnx to the default path")
    s.add_argument("--zone", action="append", help="name=x1,y1,x2,y2 as frame fractions; repeatable")
    s.add_argument("--rules", help="vision rules file (default: bundled vision_rules.ace)")
    s.add_argument("--classes", default="person,cell phone,cup,bottle,laptop,book")
    s.add_argument("--clahe", action="store_true", help="contrast equalisation for dim monochrome frames")
    s.add_argument("--gmc", action="store_true", help="camera-motion compensation (moving camera)")
    s.add_argument("--no-show", action="store_true")
    s.add_argument("--max-frames", type=int)
    s.add_argument("--log", help="append alerts as JSON lines")
    s.add_argument("--save", help="write the annotated video (mp4)")
    s.set_defaults(fn=cmd_vision)
    s = sub.add_parser("ace", help="plain English guidelines -> controlled-English coding rules")
    s.add_argument("action", choices=["translate", "suggest", "eval"])
    s.add_argument("text", nargs="?", help="guideline text (translate) or a rule prefix (suggest); stdin if omitted")
    s.add_argument("--file", help="read guidelines from a file, one per line or sentence")
    s.add_argument("--backend", choices=["pattern", "chat", "auto"], default="pattern",
                   help="pattern (offline), chat (OpenAI-compatible endpoint), auto (pattern, then chat)")
    s.add_argument("--base-url", help="e.g. http://localhost:8001/v1 (vLLM, llama.cpp, Ollama, OpenAI)")
    s.add_argument("--model")
    s.add_argument("--api-key")
    s.add_argument("--attempts", type=int, default=3, help="repair attempts per guideline")
    s.add_argument("--samples", type=int, default=1, help="chat: independent runs that vote (e.g. 5)")
    s.add_argument("--temperature", type=float, default=0.7, help="chat: sampling temperature when voting")
    s.add_argument("--min-agreement", type=float, default=0.75,
                   help="chat: rules with less agreement are flagged for review")
    s.add_argument("-v", "--verbose", action="store_true", help="eval: list flagged and wrong rules")
    s.add_argument("--out", help="review each rule and append the accepted ones to this .ace file")
    s.add_argument("--yes", action="store_true", help="accept every valid rule without asking")
    s.add_argument("--prefix", default="G", help="rule id prefix for --out")
    s.add_argument("--json", action="store_true")
    s.add_argument("--gold", action="append", help="gold JSONL for eval (repeatable)")
    s.add_argument("--rules", help="existing rules file (codes it mentions are allowed)")
    s.add_argument("--lexicon")
    s.add_argument("--limit", type=int, default=25)
    s.set_defaults(fn=cmd_ace)
    s = sub.add_parser("ontology", help="ICD-10-CM Tabular List: fetch from CDC, show codes, check the lexicon")
    s.add_argument("action", choices=["fetch", "show", "check", "facts", "synonyms", "lookup"],
                   help="synonyms: Tabular inclusion terms the linker does not yet map to the lexicon entry")
    s.add_argument("codes", nargs="*", help="codes for show; phrases for lookup")
    s.add_argument("--path", help="Tabular XML, CDC zip or JSON cache (default: cache, else bundled subset)")
    s.add_argument("--year", type=int, default=2027)
    s.add_argument("--dest", help="fetch: where to write the JSON cache")
    s.add_argument("--lexicon")
    s.add_argument("--rules")
    s.set_defaults(fn=cmd_ontology)
    s = sub.add_parser("review", help="coder review: export suggestions, import coder decisions, score")
    s.add_argument("action", choices=["export", "import", "score"])
    s.add_argument("path", help="export: notes (.txt, blank-line separated, or .jsonl); import/score: review CSV")
    s.add_argument("--out", help="export: review CSV to write; import: gold JSONL to write")
    s.add_argument("--setting", choices=["outpatient", "inpatient"], default="outpatient")
    s.add_argument("--rules")
    s.add_argument("--lexicon")
    s.add_argument("--ontology", nargs="?", const="default")
    s.add_argument("--index", action="store_true")
    s.add_argument("--block-phi", action="store_true", help="refuse notes with PHI warnings")
    s.set_defaults(fn=cmd_review)
    s = sub.add_parser("demo-decode", help="offline constrained-decoding demo (needs torch + transformers)")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_demo_decode)
    a = p.parse_args(argv)
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
