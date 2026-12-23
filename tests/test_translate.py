"""English -> controlled-English rule translation: grammar automaton, pattern baseline,
chat backend with a repair loop (against a local fake OpenAI-compatible server), review and output."""
import json
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from yappu_fsm import data_path
from yappu_fsm.clinical import ClinicalLinker, load_lexicon
from yappu_fsm.rules.ace import parse_rules
from yappu_fsm.rules.translate import (AceGrammar, AceTextAutomaton, ChainTranslator, ChatBackend, LLMTranslator,
                                       PatternTranslator, evaluate_translator, known_codes, review,
                                       split_guidelines, validate, write_rules)

LEX = load_lexicon(data_path("icd10cm_example_lexicon.json"))
RULES = open(data_path("icd10cm_rules.ace"), encoding="utf-8").read()
CODES = known_codes(LEX, RULES)


@pytest.fixture(scope="module")
def grammar():
    return AceGrammar(LEX, CODES)


def test_bundled_rules_are_in_the_automaton(grammar):
    for r in parse_rules(RULES, concepts=LEX):
        assert grammar.is_complete(grammar.words_of(r.text)), r.text


def test_every_completion_parses_and_compiles(grammar):
    """Soundness: any word sequence the automaton completes is a valid, stratifiable rule."""
    rng = random.Random(7)
    for _ in range(400):
        w = []
        while not grammar.is_complete(w):
            nxt = grammar.next_words(w)
            assert nxt, f"dead end after: {grammar.join(w)}"
            w.append(rng.choice(nxt))
        rule, err = validate(grammar.join(w), LEX)
        assert rule is not None, (grammar.join(w), err)


def test_next_words(grammar):
    assert grammar.next_words([]) == ["If"]
    nxt = grammar.next_words("If the patient has a".split())
    assert "type-2-diabetes" in nxt and "history" in nxt and "diagnosis" in nxt
    assert grammar.next_words("If the patient is".split()) == []
    # variables must be introduced before use
    assert grammar.next_words("If the code".split()).count("X") == 0
    # a rule that tests "not assigned" cannot assign codes (stratification)
    pre = "If the code E11.21 is not assigned then the code".split()
    for code in grammar.next_words(pre):
        assert "assigned" not in grammar.next_words(pre + [code, "is"]) or \
            "not" in grammar.next_words(pre + [code, "is"])


def test_word_bound_terminates(grammar):
    a = AceTextAutomaton(grammar, max_words=20)
    rng = random.Random(3)
    for _ in range(200):
        w = ()
        while not grammar.is_complete(list(w)):
            nxt = a.nxt(w)
            assert nxt, grammar.join(w)
            w += (rng.choice(nxt),)
        assert len(w) <= 40 and validate(grammar.join(w), LEX)[0]


def test_text_automaton_dot_ambiguity(grammar):
    a = AceTextAutomaton(grammar)
    s = a.run(a.initial(), "If the code E11")
    assert s and a.run(s, ".2")                         # E11.2x continues the code
    assert a.complete(a.run(a.initial(), "If the code E11.21 is assigned then the code E11.9 is not assigned."))
    assert not a.run(a.initial(), "If the patiant")


@pytest.mark.parametrize("name,min_eq", [("gold_guidelines.jsonl", 0.95), ("gold_guidelines_heldout.jsonl", 0.9)])
def test_pattern_gold(name, min_eq):
    tr = PatternTranslator(ClinicalLinker(LEX), LEX)
    r = evaluate_translator(tr, data_path(name), LEX)
    assert r["parse_rate"] == 1.0 and r["precision"] == 1.0
    assert r["equivalence"] >= min_eq and r["decision_mcc"] >= 0.9


def test_pattern_is_precise_on_wild_phrasing():
    """Unseen phrasings: low recall is expected, wrong rules are not."""
    r = evaluate_translator(PatternTranslator(ClinicalLinker(LEX), LEX), data_path("gold_guidelines_wild.jsonl"), LEX)
    assert r["precision"] == 1.0


def test_split_guidelines():
    assert split_guidelines("1. Code A. Then B.\n- third\n# comment\n\n") == ["Code A.", "Then B.", "third"]


# ------------------------------------------------------------------ fake chat model

GOLD = {json.loads(l)["english"]: json.loads(l)["ace"]
        for f in ("gold_guidelines.jsonl", "gold_guidelines_heldout.jsonl", "gold_guidelines_wild.jsonl")
        for l in open(data_path(f), encoding="utf-8") if l.strip()}


def _english_of(user_text):
    return user_text.split("\n(Concepts found")[0]


class FakeLLM:
    """First answer is sloppy (no hyphens, missing article) to exercise the repair loop;
    after the parser's error it answers the gold rule, or DECLINE."""

    def __init__(self):
        self.calls = 0

    def reply(self, messages):
        self.calls += 1
        users = [m["content"] for m in messages if m["role"] == "user"]
        english = None
        for u in reversed(users):
            if not u.startswith("That sentence is not in the language"):
                english = _english_of(u)
                break
        gold = GOLD.get(english)
        if gold is None:
            return "DECLINE this is a documentation instruction, not a coding rule"
        if not users[-1].startswith("That sentence"):
            return gold.replace("-", " ").replace("the patient has a ", "patient has ", 1)
        return gold


def _serve(fake):
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            out = json.dumps({"choices": [{"message": {"role": "assistant",
                                                       "content": fake.reply(body["messages"])}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@pytest.fixture(scope="module")
def chat():
    fake = FakeLLM()
    srv = _serve(fake)
    yield ChatBackend(f"http://127.0.0.1:{srv.server_address[1]}/v1", "fake"), fake
    srv.shutdown()


def test_chat_repair_loop(chat):
    backend, fake = chat
    tr = LLMTranslator(backend, ClinicalLinker(LEX), LEX, CODES)
    c = tr.translate("Hypertension with CKD: use I12.9 instead of I10.")
    assert c.status == "ok" and c.attempts == 2 and len(c.errors) == 1
    assert "not in the coding-rule language" in c.errors[0]
    d = tr.translate("Only code what the physician documents.")
    assert d.status == "declined" and "documentation" in d.reason


def test_chain_on_wild_set(chat):
    backend, _ = chat
    linker = ClinicalLinker(LEX)
    chain = ChainTranslator([PatternTranslator(linker, LEX), LLMTranslator(backend, linker, LEX, CODES)])
    r = evaluate_translator(chain, data_path("gold_guidelines_wild.jsonl"), LEX)
    assert r["equivalence"] == 1.0 and r["decision_mcc"] == 1.0


def test_review_and_write(tmp_path):
    tr = PatternTranslator(ClinicalLinker(LEX), LEX)
    cands = [tr.translate(s) for s in ["Do not code fever if pneumonia is diagnosed.",
                                       "Query the physician when documentation is unclear.",
                                       "Sequence I12.9 before N18.9."]]
    answers = iter(["a", "s", "e", "If the code I12.9 is assigned then the code N18.9 is assigned.", "a"])
    shown = []
    kept = review(cands, ask=lambda _: next(answers), show=shown.append, concepts=LEX)
    assert [c.ace for c in kept] == ["If the code J18.9 is assigned then the code R50.9 is not assigned.",
                                    "If the code I12.9 is assigned then the code N18.9 is assigned."]
    out = tmp_path / "new.ace"
    text = write_rules(kept, out, existing="G1: If the code J18.9 is assigned then the code R05.9 is not assigned.\n",
                       concepts=LEX)
    ids = [r.rid for r in parse_rules(text, concepts=LEX)]
    assert ids == ["G1", "G2", "G3"] and out.read_text() == text


def test_review_edit_rejects_invalid():
    tr = PatternTranslator(ClinicalLinker(LEX), LEX)
    c = tr.translate("Query the physician when documentation is unclear.")
    answers = iter(["e", "If the patient is sick then the code R69 is assigned.", "s"])
    assert review([c], ask=lambda _: next(answers), show=lambda _: None, concepts=LEX) == []
    assert c.status == "invalid" and c.errors


def test_cli_and_server(capsys, tmp_path):
    from yappu_fsm.cli import main
    from yappu_fsm.server import complete

    assert main(["ace", "suggest", "If the code E11.21 is assigned then the code E11.9 is not"]) == 0
    assert "assigned" in capsys.readouterr().out
    out = tmp_path / "r.ace"
    assert main(["ace", "translate", "Do not code E11.9 when E11.21 is assigned.", "--out", str(out), "--yes"]) == 0
    assert "G1: If the code E11.21 is assigned then the code E11.9 is not assigned." in out.read_text()
    capsys.readouterr()
    assert main(["ace", "translate", "GERD is K21.9.", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["status"] == "declined"
    res = complete({"model": "yappu-ace-translator",
                    "messages": [{"role": "user", "content": "Sequence I12.9 before N18.9.\nCode carefully."}]},
                   ClinicalLinker(LEX))
    rules = json.loads(res["choices"][0]["message"]["content"])["rules"]
    assert [r["status"] for r in rules] == ["ok", "declined"]
