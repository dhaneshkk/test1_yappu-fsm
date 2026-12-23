"""Score a local Hugging Face instruct model as the guideline translator.

    python tools/eval_llm.py MODEL_ID_OR_PATH [--mode free|constrained] [--gold FILE ...] [--samples N]
                             [--limit N] [--out results.json]

free:        chat prompt -> parser -> error fed back (repair loop); the model may DECLINE.
constrained: AceLogitsProcessor; every answer parses, the model cannot decline.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yappu_fsm import data_path  # noqa: E402
from yappu_fsm.clinical import ClinicalLinker, load_lexicon  # noqa: E402
from yappu_fsm.rules.translate import (AceGrammar, HFBackend, LLMTranslator, evaluate_translator,  # noqa: E402
                                       known_codes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--mode", choices=["free", "constrained"], default="free")
    ap.add_argument("--gold", action="append")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--out")
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if a.threads:
        torch.set_num_threads(a.threads)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval()
    lex = load_lexicon(data_path("icd10cm_example_lexicon.json"))
    rules = open(data_path("icd10cm_rules.ace"), encoding="utf-8").read()
    codes = known_codes(lex, rules)
    grammar = AceGrammar(lex, codes) if a.mode == "constrained" else None
    backend = HFBackend(tok, model, grammar, max_new_tokens=120)
    tr = LLMTranslator(backend, ClinicalLinker(lex), lex, codes, max_attempts=a.attempts,
                       name=f"{a.model}:{a.mode}", samples=a.samples)
    results = {}
    for gold in a.gold or [data_path("gold_guidelines_official.jsonl")]:
        path = gold
        if a.limit:
            rows = Path(gold).read_text(encoding="utf-8").splitlines()[: a.limit]
            path = Path("/tmp") / ("limit_" + Path(gold).name)
            path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        t = time.time()
        r = evaluate_translator(tr, path, lex)
        r["seconds"] = round(time.time() - t, 1)
        results[Path(gold).name] = r
        print(Path(gold).name, {k: v for k, v in r.items() if k not in ("details",)}, flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps({"model": a.model, "mode": a.mode, "samples": a.samples,
                                           "results": results}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
