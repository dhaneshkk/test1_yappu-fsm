"""Turn a run of tools/eval_llm.py-style results (/tmp/eval_*.json) into docs/eval/<model>.json,
adding "patterns first, then the model" (the `--backend auto` chain) computed by replaying the
model's saved answers, so it needs no second run."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yappu_fsm import data_path  # noqa: E402
from yappu_fsm.clinical import ClinicalLinker, load_lexicon  # noqa: E402
from yappu_fsm.rules.translate import (Candidate, ChainTranslator, PatternTranslator,  # noqa: E402
                                       evaluate_translator, finish)


class Replay:
    def __init__(self, details, concepts, name):
        self.by, self.concepts, self.name = {d["english"]: d for d in details}, concepts, name

    def translate(self, english):
        d = self.by[english]
        c = Candidate(english, d["ace"] if d["status"] != "declined" else None, "", backend=self.name,
                      reason=d.get("reason", ""), errors=list(d.get("errors", [])))
        finish(c, self.concepts)
        if c.status == "ok":
            c.flags = list(d.get("flags") or [])
        elif d["status"] == "invalid":
            c.status = "invalid"
        return c


def main(src, out):
    d = json.loads(Path(src).read_text(encoding="utf-8"))
    lex = load_lexicon(data_path("icd10cm_example_lexicon.json"))
    pat = PatternTranslator(ClinicalLinker(lex), lex)
    res, traces = {}, []
    for key, r in d["results"].items():
        backend, gold = key.split(":")
        res[key] = {k: v for k, v in r.items() if k != "details"}
        chain = ChainTranslator([pat, Replay(r["details"], list(lex), d["model"])])
        a = evaluate_translator(chain, data_path(gold), lex)
        res[f"auto:{gold}"] = {k: v for k, v in a.items() if k != "details"}
        for x in r["details"]:
            if len(x.get("errors", [])) >= 1 and len(traces) < 6 and x["why"] == "rule":
                traces.append({"english": x["english"], "errors": x["errors"], "final": x["ace"], "status": x["status"]})
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"model": d["model"], "samples": d.get("samples", 1), "runtime":
                                     "llama.cpp server (llama-cpp-python), Q4_K_M GGUF, 2 CPU threads, temperature 0",
                                     "results": res, "traces": traces}, indent=1), encoding="utf-8")
    for k, v in res.items():
        print(f"{k:42s}", {m: v.get(m) for m in ("n", "parse_rate", "precision", "equivalence", "decision_mcc", "flagged", "auto_precision")})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
