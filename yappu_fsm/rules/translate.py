"""Plain English guidelines -> controlled-English (ACE-style) coding rules.

The translation loop follows the Attempto workflow: *rewrite* into the controlled language,
*validate* with the parser, *paraphrase* back for a person to confirm.

Pieces:

* :class:`AceGrammar` - a word-level automaton built from the coding-rule grammar in
  :mod:`yappu_fsm.rules.ace`. It predicts which words may come next (a predictive editor, as in
  the Attempto ACE Editor and AceWiki) and drives constrained decoding. Content words come from
  the lexicon; codes come from the lexicon and the existing rules, so a constrained model cannot
  invent a code. The parser in :mod:`ace` stays the final judge of every sentence.
* :func:`normalize` - splits guideline text, expands clinical abbreviations and finds lexicon
  concepts and ICD-10-CM codes, using the same linker as the coder.
* :class:`PatternTranslator` - an offline baseline for common guideline phrasings.
* :class:`ChatBackend` - any OpenAI-compatible ``/v1/chat/completions`` endpoint.
* :class:`LLMTranslator` - prompt, validate, feed the parser's error back, retry.
* :func:`evaluate_translator` - parse rate, Datalog equivalence with gold rules, and MCC of the
  decision to translate or decline.
"""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .ace import CODE_RE, KINDS, AceError, AceRule, compile_rules, parse_rule

ARTICLES = ("a", "an")
SETTING_WORDS = ("outpatient-encounter", "inpatient-encounter")
ENCOUNTER_WORDS = ("initial-encounter", "subsequent-encounter", "sequela-encounter")
SEVENTH_CHARS = ("A", "D", "S")
VAR_NAMES = tuple("XYZWVUCDEFGH")

# ---------------------------------------------------------------------------- grammar automaton
# Slot types: C concept, K code, VN new variable, VB bound variable, KIND, SET setting.
_TERM = [["a", "C"], ["an", "C"], ["a", "diagnosis", "VN"], ["an", "diagnosis", "VN"], ["VB"], ["the", "C"]]


def _expand(prefix: List[str], tails: List[List[str]]) -> List[List[str]]:
    return [prefix + t for t in tails]


def _cond_templates() -> List[List[str]]:
    out: List[List[str]] = []
    for subj in (["a", "patient"], ["the", "patient"]):
        out += _expand(subj + ["has"], _TERM)
        out += _expand(subj + ["does", "not", "have"], [t for t in _TERM if "VN" not in t])
        for art in ARTICLES:
            out.append(subj + ["has", art, "uncertain", "C"])
            out.append(subj + ["has", art, "uncertain", "diagnosis", "VN"])
        out += _expand(subj + ["has", "a", "history", "of"], _TERM)
    out += _expand(["a", "relative", "of", "the", "patient", "has"], _TERM)
    for art in ARTICLES:
        out.append(["the", "encounter", "is", art, "SET"])
        out.append(["the", "encounter", "is", art, "ENC"])
    out.append(["the", "C", "is", "due", "to", "the", "C"])
    out.append(["the", "C", "is", "documented", "as", "unrelated", "to", "the", "C"])
    out.append(["the", "C", "is", "not", "documented", "as", "unrelated", "to", "the", "C"])
    for who in ("C", "VB"):
        for side in ("left", "right"):
            out.append(["the", who, "is", "on", "the", side, "side"])
        out.append(["the", who, "is", "on", "both", "sides"])
    for c in ("K", "VB"):
        out.append(["the", "code", c, "is", "assigned"])
        out.append(["the", "code", c, "is", "not", "assigned"])
        out.append(["the", "code", c, "is", "a", "KIND", "code"])
        out.append(["the", "code", c, "is", "in", "F"])
        out.append(["the", "code", c, "needs", "a", "7th", "character"])
    out.append(["a", "code", "VN", "is", "assigned"])
    return out


def _conseq_templates() -> List[List[str]]:
    out = [["the", "code", "K", "is", "assigned"], ["the", "code", "K", "is", "not", "assigned"],
           ["the", "code", "K", "is", "first-listed"], ["the", "code", "K", "is", "not", "first-listed"],
           ["the", "code", "VB", "is", "first-listed"], ["the", "code", "VB", "is", "not", "first-listed"],
           ["the", "7th", "character", "CH", "is", "added", "to", "the", "code", "VB"],
           ["the", "7th", "character", "CH", "is", "added", "to", "the", "code", "K"],
           ["the", "candidate", "code", "of", "VB", "is", "assigned"], ["the", "codes", "K", "and", "K", "conflict"]]
    for a in ("K", "VB"):
        for b in ("K", "VB"):
            out.append(["the", "code", a, "precedes", "the", "code", b])
    return out


@dataclass(frozen=True)
class _Pos:
    stage: str                 # start | cond | after_cond | conseq | after_conseq | end
    tmpl: int = -1
    i: int = 0
    bound: frozenset = frozenset()
    negcode: bool = False      # a "the code ... is not assigned" condition was used


class AceGrammar:
    """Word-level next-word prediction for the coding-rule language."""

    def __init__(self, concepts: Iterable[str], codes: Iterable[str] = (), families: Optional[Iterable[str]] = None):
        self.concepts = sorted({c.replace(" ", "-") for c in concepts})
        self.codes = sorted(set(codes))
        if families is None:      # every category / subcategory above a known code: E11, E11.3, E11.32 ...
            families = {c[:k] for c in self.codes for k in range(3, len(c)) if c[:k][-1] != "."}
        self.families = sorted(set(families))
        self.cond = _cond_templates()
        self.conseq = _conseq_templates()

    # -- slot matching ------------------------------------------------------
    def _slot_words(self, slot: str, bound: frozenset) -> List[str]:
        if slot == "C":
            return self.concepts
        if slot == "K":
            return self.codes
        if slot == "VN":
            return [v for v in VAR_NAMES if v not in bound]
        if slot == "VB":
            return sorted(bound)
        if slot == "KIND":
            return list(KINDS)
        if slot == "F":
            return self.families
        if slot == "ENC":
            return list(ENCOUNTER_WORDS)
        if slot == "CH":
            return list(SEVENTH_CHARS)
        if slot == "SET":
            return list(SETTING_WORDS)
        return [slot]

    def _accepts(self, slot: str, word: str, bound: frozenset) -> bool:
        if slot == "C":
            return word in self.concepts
        if slot == "K":
            return word in self.codes if self.codes else bool(CODE_RE.match(word))
        if slot == "VN":
            return bool(re.fullmatch(r"[A-Z]", word)) and word not in bound
        if slot == "VB":
            return word in bound
        if slot == "KIND":
            return word in KINDS
        if slot == "F":
            return word in self.families if self.families else bool(CODE_RE.match(word))
        if slot == "ENC":
            return word in ENCOUNTER_WORDS
        if slot == "CH":
            return word in SEVENTH_CHARS
        if slot == "SET":
            return word in SETTING_WORDS
        return word.lower() == slot

    def _templates(self, stage: str):
        return self.cond if stage == "cond" else self.conseq

    # -- automaton ----------------------------------------------------------
    def _open(self, stage: str, bound: frozenset, negcode: bool = False) -> List[_Pos]:
        tm = self._templates(stage)
        # a rule that tests "code ... is not assigned" may not assign codes itself: code/2 would
        # depend negatively on code/2 and the program would not be stratifiable
        return [_Pos(stage, t, 0, bound, negcode) for t in range(len(tm))
                if not (stage == "conseq" and negcode and tm[t][-1] == "assigned" and "not" not in tm[t])]

    def _step(self, frontier: List[_Pos], word: str) -> List[_Pos]:
        out: List[_Pos] = []
        for p in frontier:
            if p.stage == "start":
                if word.lower() == "if":
                    out += self._open("cond", p.bound)
            elif p.stage == "after_cond":
                if word.lower() == "and":
                    out += self._open("cond", p.bound, p.negcode)
                elif word.lower() == "then":
                    out += self._open("conseq", p.bound, p.negcode)
            elif p.stage == "after_conseq":
                if word.lower() == "and":
                    out += self._open("conseq", p.bound, p.negcode)
                elif word == ".":
                    out.append(_Pos("end", bound=p.bound))
            elif p.stage in ("cond", "conseq"):
                tmpl = self._templates(p.stage)[p.tmpl]
                slot = tmpl[p.i]
                if not self._accepts(slot, word, p.bound):
                    continue
                bound = p.bound | {word} if slot == "VN" else p.bound
                neg = p.negcode or (p.stage == "cond" and tmpl[:2] == ["the", "code"] and tmpl[-2:] == ["not", "assigned"])
                if p.i + 1 == len(tmpl):
                    out.append(_Pos("after_cond" if p.stage == "cond" else "after_conseq", bound=bound, negcode=neg))
                else:
                    out.append(_Pos(p.stage, p.tmpl, p.i + 1, bound, p.negcode))
        return list(dict.fromkeys(out))

    def frontier(self, words: Sequence[str]) -> List[_Pos]:
        f = [_Pos("start")]
        for w in words:
            f = self._step(f, w)
            if not f:
                break
        return f

    def _viable(self, p: _Pos) -> bool:
        """Can this position still reach the end of a sentence?"""
        if p.stage in ("start", "after_cond", "after_conseq", "end"):
            return True
        bound = set(p.bound)
        for slot in self._templates(p.stage)[p.tmpl][p.i:]:
            if slot == "VB" and not bound:
                return False
            if slot == "VN":
                bound.add("?")
            if slot in ("C", "K", "F") and not self._slot_words(slot, p.bound):
                return False
        return True

    def next_words(self, words: Sequence[str]) -> List[str]:
        """Words that may follow ``words`` and still allow a complete rule (empty: outside the language)."""
        f = self.frontier(words)
        out = [w for w in self._raw_next(f) if any(self._viable(q) for q in self._step(f, w))]
        return out

    def _raw_next(self, frontier: List[_Pos]) -> List[str]:
        out: List[str] = []
        for p in frontier:
            if p.stage == "start":
                out.append("If")
            elif p.stage == "after_cond":
                out += ["and", "then"]
            elif p.stage == "after_conseq":
                out += ["and", "."]
            elif p.stage in ("cond", "conseq"):
                out += self._slot_words(self._templates(p.stage)[p.tmpl][p.i], p.bound)
        return list(dict.fromkeys(out))

    def is_complete(self, words: Sequence[str]) -> bool:
        return any(p.stage == "end" for p in self.frontier(words))

    @staticmethod
    def words_of(sentence: str) -> List[str]:
        toks = re.findall(r"[A-Za-z0-9][A-Za-z0-9.\-]*[A-Za-z0-9]|[A-Za-z0-9]|\.", sentence.strip())
        if toks and toks[-1] != "." and toks[-1].endswith("."):
            toks[-1] = toks[-1][:-1]
            toks.append(".")
        return toks

    @staticmethod
    def join(words: Sequence[str]) -> str:
        s = " ".join(words)
        return s.replace(" .", ".")


# ---------------------------------------------------------------------------- validation helpers

@dataclass
class Candidate:
    english: str
    ace: Optional[str]
    status: str                        # ok | invalid | declined
    paraphrase: str = ""
    datalog: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    attempts: int = 0
    backend: str = ""
    reason: str = ""
    flags: List[str] = field(default_factory=list)   # reasons a valid rule needs a person to look at it
    agreement: Optional[float] = None                 # share of samples that agreed (voting only)
    votes: Dict[str, int] = field(default_factory=dict)

    @property
    def needs_review(self) -> bool:
        return self.status == "ok" and bool(self.flags)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["needs_review"] = self.needs_review
        return d


def validate(ace: str, concepts: Iterable[str], rid: str = "T1") -> Tuple[Optional[AceRule], Optional[str]]:
    """Parse and compile one sentence. Returns (rule, None) or (None, error message)."""
    try:
        rule = parse_rule(ace, rid, concepts=concepts)
        compile_rules([rule])
        return rule, None
    except (AceError, ValueError) as e:
        return None, str(e).splitlines()[0]


def datalog_signature(rule: AceRule) -> List[str]:
    """Clauses without rule ids or source text, for equivalence checks."""
    return sorted(str(r) for r in rule.to_datalog())


def finish(cand: Candidate, concepts: Iterable[str]) -> Candidate:
    if cand.ace is None:
        cand.status = "declined"
        return cand
    rule, err = validate(cand.ace, concepts)
    if rule is None:
        cand.status = "invalid"
        cand.errors.append(err)
        return cand
    cand.ace = rule.text
    cand.status, cand.paraphrase, cand.datalog = "ok", rule.paraphrase(), datalog_signature(rule)
    return cand


# ---------------------------------------------------------------------------- grounding

_RULE_CODE = re.compile(r"(?<![A-Za-z0-9])[A-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?(?![A-Za-z0-9])")


def entity_codes(lexicon: Dict[str, dict], entity: str) -> Set[str]:
    out: Set[str] = set()
    for v in lexicon.get(entity, {}).values():
        out |= {v} if isinstance(v, str) else set(v)
    return out


def ground(cand: Candidate, hints: dict, lexicon: Dict[str, dict]) -> Candidate:
    """Flag a valid rule whose codes or concepts cannot be traced to the guideline, or that
    leaves out a code the guideline mentions (a dropped clause, e.g. "... and N18.9 follows it").

    A code is grounded if it is written in the guideline or is a lexicon code of a concept the
    linker found in it. A concept is grounded if the linker found it. Rules with only variables
    (``a code C``) have nothing to ground. This catches invented codes and concepts; it cannot
    catch a wrong relation between grounded parts (that is what voting and review are for)."""
    if cand.status != "ok":
        return cand
    found = set(hints["concepts"])
    allowed = set(hints["codes"])
    for e in found:
        allowed |= entity_codes(lexicon, e)
    words = re.findall(r"[a-z0-9][a-z0-9-]*[a-z0-9]|[a-z0-9]", cand.ace)
    hyphen = {c.replace(" ", "-"): c for c in lexicon}
    used_concepts = [hyphen[w] for w in words if w in hyphen]
    used_codes = [c for c in _RULE_CODE.findall(cand.ace) if not re.fullmatch(r"[A-Z][0-9]?", c)]
    bad_codes = sorted({c for c in used_codes if c not in allowed})
    bad_concepts = sorted({c for c in used_concepts if c not in found})
    if bad_codes:
        cand.flags.append("code(s) not in the guideline or its concepts: " + ", ".join(bad_codes))
    if bad_concepts:
        cand.flags.append("concept(s) not found in the guideline: " + ", ".join(bad_concepts))
    unused = sorted(set(hints["codes"]) - set(used_codes))
    if unused:
        cand.flags.append("guideline mentions code(s) the rule does not use: " + ", ".join(unused))
    return cand


# ---------------------------------------------------------------------------- normalisation

def split_guidelines(text: str) -> List[str]:
    """One guideline per line or per sentence; bullets and numbering removed."""
    parts: List[str] = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        if not line or line.startswith("#"):
            continue
        parts += [p.strip() for p in re.split(r"(?<=[.!?])\s+(?=[A-Z])", line) if p.strip()]
    return parts


def default_code(lexicon: Dict[str, dict], entity: str) -> Optional[str]:
    cmap = lexicon.get(entity, {})
    v = cmap.get("PRESENT_UNSPECIFIED") or cmap.get("PRESENT")
    return v if isinstance(v, str) else None


def normalize(sentence: str, linker) -> dict:
    """Expand abbreviations; find concepts (in order) and codes; flag setting words."""
    text = linker.expand_abbreviations(sentence)
    low = text.lower()
    toks = linker._tokens(low)
    concepts = list(dict.fromkeys(e["entry"]["canonical"] for e in linker.match_entities(toks)))
    codes = list(dict.fromkeys(re.findall(r"\b[A-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?\b", text)))
    # Clinical assertion of each concept (NegEx/ConText). Coding instructions ("do not code X")
    # are neutralised first so that only clinical negation ("without hypertension") counts.
    clinical = re.sub(r"\b(?:do not|don't|never|not|cannot|should not)\s+(?:be\s+)?"
                      r"(?:code|coded|assign|assigned|report|reported|use|used)\b", "skip", low)
    assertion: Dict[str, str] = {}
    for f in linker.process(clinical):
        assertion.setdefault(f.entity, f.assertion)
    return {"text": text, "lower": low, "concepts": concepts, "codes": codes, "assertion": assertion,
            "inpatient": bool(re.search(r"\binpatient|admitted|admission\b", low)),
            "outpatient": bool(re.search(r"\boutpatient|office|clinic visit\b", low)),
            "uncertain": bool(re.search(r"\b(uncertain|probable|suspected|possible|likely|rule[- ]out|questionable)\b", low)),
            "negative": bool(re.search(r"\b(do not|don't|never|not)\b", low))}


# ---------------------------------------------------------------------------- pattern baseline

class PatternTranslator:
    """Offline baseline: regular patterns for common coding-guideline phrasings.

    It declines anything it does not recognise instead of guessing, so its output can be
    trusted more than its coverage."""

    name = "pattern"

    def __init__(self, linker, lexicon: Dict[str, dict]):
        self.linker, self.lexicon = linker, lexicon
        self.concepts = list(lexicon)

    @staticmethod
    def _cond(n: dict, entity: str) -> Optional[str]:
        h = entity.replace(" ", "-")
        return {"PRESENT": f"the patient has a {h}", "NEGATED": f"the patient does not have a {h}",
                "HISTORICAL": f"the patient has a history of a {h}",
                "FAMILY_HISTORY": f"a relative of the patient has a {h}"}.get(n["assertion"].get(entity, "PRESENT"))

    def _code_of(self, entity: str) -> Optional[str]:
        return default_code(self.lexicon, entity)

    def translate(self, sentence: str) -> Candidate:
        n = normalize(sentence, self.linker)
        low, cs, ks = n["lower"], n["concepts"], n["codes"]
        hy = [c.replace(" ", "-") for c in cs]
        ace, reason = self._match(n, low, hy, ks, cs)
        cand = Candidate(sentence, ace, "", backend=self.name, attempts=1, reason=reason or "")
        return ground(finish(cand, self.concepts), n, self.lexicon)

    def _match(self, n, low, hy, ks, cs):
        # uncertain diagnoses in the inpatient setting are coded as if established (Guideline II.H)
        if n["uncertain"] and n["inpatient"] and not n["negative"] and re.search(r"\bcod(e|ed|ing)\b", low):
            return ("If the encounter is an inpatient-encounter and the patient has an uncertain diagnosis X "
                    "then the candidate code of X is assigned."), None
        if n["uncertain"] and n["outpatient"] and n["negative"]:
            return None, "outpatient uncertain diagnoses are already not coded by default; no rule needed"
        # Excludes1 / never together
        if len(ks) >= 2 and re.search(r"excludes ?1|mutually exclusive|never (be )?(coded|reported) together|"
                                      r"cannot be (coded|reported) together|not (be )?(coded|reported) together", low):
            return f"If the code {ks[0]} is assigned and the code {ks[1]} is assigned then the codes {ks[0]} and {ks[1]} conflict.", None
        # sequencing: "code/sequence/list K1 before K2" or "K1 first, then K2"
        m = re.search(r"\b(?i:code|sequence|list|report)\s+([A-Z][0-9][0-9A-Z.]*)\s+(?i:before|ahead of|first.*?then)\s+([A-Z][0-9][0-9A-Z.]*)", n["text"])
        if m and not cs:
            a, b = m.group(1).rstrip("."), m.group(2).rstrip(".")
            return f"If the code {a} is assigned and the code {b} is assigned then the code {a} precedes the code {b}.", None
        # blocking: "do not code K2 when/with K1", "K1 replaces K2", "K2 is not coded with K1"
        m = re.search(r"\b([A-Z][0-9][0-9A-Z.]*)\s+(?i:replaces|supersedes)\s+([A-Z][0-9][0-9A-Z.]*)", n["text"])
        if m and len(ks) == 2 and len(cs) < 2:
            return f"If the code {m.group(1).rstrip('.')} is assigned then the code {m.group(2).rstrip('.')} is not assigned.", None
        m = re.search(r"\b(?i:do not|don't|never)\s+(?i:code|assign|report)\s+([A-Z][0-9][0-9A-Z.]*)\s+(?i:when|if|with|together with|alongside)\s+([A-Z][0-9][0-9A-Z.]*)", n["text"])
        if m and len(cs) < 2:
            return f"If the code {m.group(2).rstrip('.')} is assigned then the code {m.group(1).rstrip('.')} is not assigned.", None
        # integral symptom: "do not code <symptom> when <diagnosis> is confirmed/coded/diagnosed"
        m = re.search(r"\b(?:do not|don't|never)\s+(?:code|assign|report)\b(.*?)\b(?:when|if|once)\b(.*)", low)
        if m and len(cs) == 2 and not ks:
            sym = next((c for c in cs if c.replace(" ", "-") in m.group(1).replace(" ", "-")), cs[0])
            dx = next((c for c in cs if c != sym), cs[1])
            ks_, kd = self._code_of(sym), self._code_of(dx)
            if ks_ and kd:
                return f"If the code {kd} is assigned then the code {ks_} is not assigned.", None
        # combination: two concepts + code, optionally "instead of K2" and "followed by K3".
        # Each concept's condition follows its clinical assertion: "with X" -> has, "without X"
        # -> does not have; an uncertain concept is left to a person or a model.
        if len(hy) >= 2 and ks and re.search(r"\b(use|assign|code|report|coded as|is coded|combination)\b", low):
            conds = [self._cond(n, cs[0]), self._cond(n, cs[1])]
            if None in conds:
                return None, "a concept is uncertain or hypothetical; patterns only handle plain statements"
            parts = [f"the code {ks[0]} is assigned"]
            rest = ks[1:]
            inst = re.search(r"\b(?i:instead of|rather than|not)\s+([A-Z][0-9][0-9A-Z.]*)", n["text"])
            if inst:
                parts.append(f"the code {inst.group(1).rstrip('.')} is not assigned")
                rest = [k for k in rest if k != inst.group(1).rstrip(".")]
            seq = re.search(r"\b(?i:followed by|then|plus|and an additional code|use additional code)\s+([A-Z][0-9][0-9A-Z.]*)", n["text"])
            if seq and seq.group(1).rstrip(".") in rest:
                parts.append(f"the code {ks[0]} precedes the code {seq.group(1).rstrip('.')}")
            return (f"If {conds[0]} and {conds[1]} then " + " and ".join(parts) + "."), None
        # history / family history of a concept -> code
        if len(hy) == 1 and len(ks) == 1:
            if re.search(r"family history|relative|mother|father|sibling", low):
                return f"If a relative of the patient has a {hy[0]} then the code {ks[0]} is assigned.", None
            if re.search(r"\b(history of|personal history|previous|prior)\b", low):
                return f"If the patient has a history of a {hy[0]} then the code {ks[0]} is assigned.", None
            if re.search(r"\b(use|assign|code|report|coded as|is coded)\b", low) and not n["negative"]:
                return f"If the patient has a {hy[0]} then the code {ks[0]} is assigned.", None
        return None, "no pattern matched; rewrite by hand or use an LLM backend"


# ---------------------------------------------------------------------------- LLM backend

class ChatBackend:
    """Minimal OpenAI-compatible ``/v1/chat/completions`` client (stdlib only)."""

    def __init__(self, base_url: str, model: str, api_key: str = "unused", temperature: float = 0.0,
                 timeout: float = 60.0, extra: Optional[dict] = None):
        self.base_url, self.model, self.api_key = base_url.rstrip("/"), model, api_key
        self.temperature, self.timeout, self.extra = temperature, timeout, extra or {}

    def chat(self, messages: List[dict], temperature: Optional[float] = None) -> str:
        t = self.temperature if temperature is None else temperature
        body = {"model": self.model, "messages": messages, "temperature": t, **self.extra}
        url = self.base_url + ("/chat/completions" if self.base_url.endswith("/v1") else "/v1/chat/completions")
        req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {self.api_key}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.loads(r.read())
        return data["choices"][0]["message"]["content"]


GRAMMAR_SUMMARY = """You rewrite ICD-10-CM coding guidelines into a controlled English rule language.
Output exactly ONE sentence of the language, or the single word DECLINE followed by a reason
when the guideline cannot be expressed. No other text.

Sentence shape:  If <condition> and <condition> ... then <consequence> and <consequence> ... .
Conditions:
  the patient has a CONCEPT              the patient does not have a CONCEPT
  the patient has an uncertain CONCEPT   the patient has an uncertain diagnosis X
  the patient has a history of a CONCEPT a relative of the patient has a CONCEPT
  the encounter is an inpatient-encounter | the encounter is an outpatient-encounter
  the CONCEPT is on the left side | on the right side | on both sides
  the code CODE is assigned              the code CODE is not assigned
  a code C is assigned                   the code C is a diagnosis code        (or a symptom, factor or external code)
  the code C is in FAMILY                (FAMILY is a category or subcategory such as E11.3)
  the code C needs a 7th character
  the encounter is an initial-encounter  (or a subsequent-encounter, or a sequela-encounter)
  the CONCEPT is due to the CONCEPT
  the CONCEPT is documented as unrelated to the CONCEPT
  the CONCEPT is not documented as unrelated to the CONCEPT
Consequences:
  the code CODE is assigned              the code CODE is not assigned
  the candidate code of X is assigned    the code CODE precedes the code CODE
  the codes CODE and CODE conflict       the code CODE is first-listed
  the code CODE is not first-listed      the 7th character A is added to the code C  (A, D or S)
Rules: present tense; an article before every concept; concepts are written with hyphens and must
come from the CONCEPTS list; codes are written exactly (E11.22); variables are single capital letters.
"""

FEW_SHOT = [
    ("Type 2 diabetes with chronic kidney disease is coded E11.22, followed by N18.9.",
     "If the patient has a type-2-diabetes and the patient has a chronic-kidney-disease then the code E11.22 is assigned and the code E11.22 precedes the code N18.9."),
    ("E11.9 must not be reported together with E11.21.",
     "If the code E11.21 is assigned then the code E11.9 is not assigned."),
    ("For inpatients, code probable or suspected diagnoses as if they were established.",
     "If the encounter is an inpatient-encounter and the patient has an uncertain diagnosis X then the candidate code of X is assigned."),
    ("Query the physician whenever the documentation is unclear.",
     "DECLINE querying a physician is an action outside the rule language"),
]


def build_messages(english: str, concepts: Sequence[str], codes: Sequence[str], hints: dict) -> List[dict]:
    system = GRAMMAR_SUMMARY + "\nCONCEPTS: " + ", ".join(c.replace(" ", "-") for c in concepts) + \
        "\nKNOWN CODES: " + ", ".join(codes)
    msgs = [{"role": "system", "content": system}]
    for e, a in FEW_SHOT:
        msgs += [{"role": "user", "content": e}, {"role": "assistant", "content": a}]
    hint = ""
    if hints.get("concepts") or hints.get("codes"):
        hint = (f"\n(Concepts found: {', '.join(c.replace(' ', '-') for c in hints['concepts']) or 'none'};"
                f" codes found: {', '.join(hints['codes']) or 'none'}.)")
    if hints.get("text") and hints["text"] != english:
        hint += f"\n(Abbreviations expanded: {hints['text']})"
    msgs.append({"role": "user", "content": english + hint})
    return msgs


def _first_sentence(reply: str) -> Tuple[Optional[str], str]:
    reply = reply.strip().strip("`").strip()
    if reply.upper().startswith("DECLINE"):
        return None, reply[7:].strip(" :-") or "declined by the model"
    line = next((l.strip() for l in reply.splitlines() if l.strip().lower().startswith("if ")), reply.splitlines()[0].strip())
    if not line.endswith("."):
        line += "."
    return line, ""


class LLMTranslator:
    """Prompt a chat model, validate with the parser, feed errors back, retry.

    With ``samples > 1`` the whole translate-and-repair loop runs that many times at
    ``sample_temperature`` and the answers vote. Answers are compared by their compiled Datalog,
    so two wordings of the same rule agree; a DECLINE is a vote too. The winner is returned with
    ``agreement``; below ``min_agreement`` it is flagged for review."""

    def __init__(self, backend, linker, lexicon: Dict[str, dict], codes: Sequence[str], max_attempts: int = 3,
                 name: str = "llm", samples: int = 1, sample_temperature: float = 0.7, min_agreement: float = 0.75):
        self.backend, self.linker, self.lexicon = backend, linker, lexicon
        self.concepts, self.codes, self.max_attempts, self.name = list(lexicon), list(codes), max_attempts, name
        self.samples, self.sample_temperature, self.min_agreement = samples, sample_temperature, min_agreement
        self.grammar = AceGrammar(self.concepts, self.codes)

    def repair_message(self, ace: str, err: str, extra_codes: Sequence[str] = ()) -> str:
        """The parser's error plus the words the grammar allows at that point (the predictive
        editor's suggestions). It does not offer DECLINE: a model that has already chosen to write
        a rule is asked to fix it, not invited to give up."""
        msg = f"That sentence is not in the language: {err}."
        try:
            parse_rule(ace, "x", concepts=self.concepts)
        except AceError as e:
            g = self.grammar if not extra_codes else AceGrammar(self.concepts, sorted(set(self.codes) | set(extra_codes)))
            prefix = g.words_of(ace)[:e.pos]
            nxt = g.next_words(prefix) if prefix else ["If"]
            if extra_codes:                               # the guideline's own codes first
                nxt = [c for c in nxt if c in extra_codes] + [c for c in nxt if c not in extra_codes]
            if nxt:
                shown = ", ".join(nxt[:30]) + (", ..." if len(nxt) > 30 else "")
                msg += f' After "{AceGrammar.join(prefix)}" the language allows: {shown}.'
        except ValueError:
            pass
        return msg + " Rewrite the whole sentence so it is in the language."

    def _once(self, sentence: str, hints: dict, temperature: Optional[float]) -> Candidate:
        msgs = build_messages(sentence, self.concepts, self.codes, hints)
        cand = Candidate(sentence, None, "invalid", backend=self.name)
        for attempt in range(1, self.max_attempts + 1):
            cand.attempts = attempt
            reply = self.backend.chat(msgs) if temperature is None else self.backend.chat(msgs, temperature=temperature)
            ace, reason = _first_sentence(reply)
            if ace is None:
                cand.ace, cand.reason = None, reason
                return finish(cand, self.concepts)
            rule, err = validate(ace, self.concepts)
            if rule is not None:
                cand.ace = ace
                return ground(finish(cand, self.concepts), hints, self.lexicon)
            cand.ace = ace
            cand.errors.append(err)
            msgs = msgs + [{"role": "assistant", "content": reply},
                           {"role": "user", "content": self.repair_message(ace, err, hints.get("codes", ()))}]
        cand.status = "invalid"
        return cand

    def translate(self, sentence: str) -> Candidate:
        hints = normalize(sentence, self.linker)
        if self.samples <= 1:
            return self._once(sentence, hints, None)
        runs = [self._once(sentence, hints, self.sample_temperature) for _ in range(self.samples)]
        return vote(runs, self.min_agreement)


def _vote_key(c: Candidate) -> str:
    if c.status == "ok":
        return " | ".join(c.datalog)
    return "DECLINE" if c.status == "declined" else "INVALID"


def vote(runs: List[Candidate], min_agreement: float = 0.75) -> Candidate:
    """Majority over independent runs; invalid runs count against agreement but cannot win."""
    from collections import Counter

    keys = [_vote_key(c) for c in runs]
    counts = Counter(keys)
    ranked = [k for k, _ in counts.most_common() if k != "INVALID"]
    if not ranked:
        best = runs[-1]
    else:
        top = counts[ranked[0]]
        # on a tie, prefer declining: an unsure model should not write a rule
        tied = [k for k in ranked if counts[k] == top]
        win = "DECLINE" if "DECLINE" in tied else tied[0]
        best = runs[keys.index(win)]
    best.agreement = round(counts[_vote_key(best)] / len(runs), 4)
    best.votes = {("rule: " + runs[keys.index(k)].ace if k not in ("DECLINE", "INVALID") else k): n
                  for k, n in counts.items()}
    best.attempts = sum(c.attempts for c in runs)
    if best.status == "ok" and best.agreement < min_agreement:
        best.flags.append(f"samples disagree: {counts[_vote_key(best)]}/{len(runs)} gave this rule")
    return best


# ---------------------------------------------------------------------------- evaluation

def evaluate_translator(translator, gold_path, concepts: Iterable[str]) -> dict:
    """Gold JSONL rows: {"english": ..., "ace": <expected sentence> | null}.

    * parse_rate     - share of produced sentences that are valid rules;
    * precision      - share of valid rules that are equivalent to gold (a wrong rule is
                       worse than a decline, because it changes the codes silently);
    * equivalence    - share of translatable rows whose output compiles to the same Datalog;
    * decision_mcc   - MCC of "translate" vs "decline" against gold (declining an
                       untranslatable guideline counts as correct);
    * correct_mcc    - MCC of "produced an equivalent rule" against "gold has a rule".
    * flagged        - share of valid rules sent for review (grounding or voting flags);
    * auto_precision - precision over valid rules that were *not* flagged (what ``--yes`` keeps);
    * flag_mcc       - over valid rules, MCC of "flagged" against "wrong"; high means the flags
                       point at the errors rather than at random rules.
    """
    from ..clinical.metrics import mcc

    concepts = list(concepts)
    rows = [json.loads(l) for l in Path(gold_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    produced = valid = equiv = translatable = flagged = auto_ok = auto_equiv = 0
    flag_t: List[str] = []
    flag_p: List[str] = []
    dec_t, dec_p, cor_t, cor_p, details = [], [], [], [], []
    for row in rows:
        cand = translator.translate(row["english"])
        gold_rule = validate(row["ace"], concepts)[0] if row.get("ace") else None
        if row.get("ace") and gold_rule is None:
            raise ValueError(f"gold rule does not parse: {row['ace']}")
        same = bool(gold_rule and cand.status == "ok" and cand.datalog == datalog_signature(gold_rule))
        if cand.ace is not None:
            produced += 1
            valid += cand.status == "ok"
        if cand.status == "ok":
            flagged += cand.needs_review
            flag_t.append(str(not same))
            flag_p.append(str(cand.needs_review))
            if not cand.needs_review:
                auto_ok += 1
                auto_equiv += same
        translatable += gold_rule is not None
        equiv += same
        dec_t.append(str(gold_rule is not None))
        dec_p.append(str(cand.status == "ok"))
        cor_t.append(str(gold_rule is not None))
        cor_p.append(str(same))
        details.append({"english": row["english"], "status": cand.status, "ace": cand.ace, "why": row.get("why"),
                        "equivalent": same, "reason": cand.reason, "errors": cand.errors,
                        "flags": cand.flags, "agreement": cand.agreement})
    by_why: Dict[str, Dict[str, int]] = {}
    for d in details:
        if d["why"]:
            b = by_why.setdefault(d["why"], {"n": 0, "ok": 0, "equivalent": 0})
            b["n"] += 1
            b["ok"] += d["status"] == "ok"
            b["equivalent"] += d["equivalent"]
    return {"n": len(rows), "by_why": by_why, "parse_rate": round(valid / produced, 4) if produced else 0.0,
            "precision": round(equiv / valid, 4) if valid else 0.0,
            "equivalence": round(equiv / translatable, 4) if translatable else 0.0,
            "decision_mcc": round(mcc(dec_t, dec_p), 4), "correct_mcc": round(mcc(cor_t, cor_p), 4),
            "flagged": round(flagged / valid, 4) if valid else 0.0,
            "auto_precision": round(auto_equiv / auto_ok, 4) if auto_ok else 0.0,
            "flag_mcc": round(mcc(flag_t, flag_p), 4),
            "details": details}


def known_codes(lexicon: Dict[str, dict], rules_text: str = "") -> List[str]:
    codes = {c for v in lexicon.values() for x in v.values() for c in ([x] if isinstance(x, str) else x)}
    codes |= set(re.findall(r"\b[A-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?\b", rules_text))
    return sorted(codes)


# ---------------------------------------------------------------------------- constrained decoding

class AceTextAutomaton:
    """Character-level view of :class:`AceGrammar` for token masking.

    A state is ``(words, partial)``; the automaton is nondeterministic because a dot can either
    continue a code (``E11`` -> ``E11.22``) or end the sentence. Spaces separate words (repeated
    spaces are ignored); the final dot follows the last word directly. A sentence is complete once
    the dot is read; only a newline may follow."""

    END = ("<END>", "")

    def __init__(self, grammar: AceGrammar, max_words: int = 60):
        self.g, self.max_words = grammar, max_words
        self._next: Dict[Tuple[str, ...], List[str]] = {}

    def nxt(self, words: Tuple[str, ...]) -> List[str]:
        """Next words; past ``max_words`` no new condition or consequence may start, so every
        generation ends within a bounded number of words."""
        if words not in self._next:
            nx = self.g.next_words(words)
            if len(words) >= self.max_words and "and" in nx and ("then" in nx or "." in nx):
                nx = [w for w in nx if w != "and"]
            self._next[words] = nx
        return self._next[words]

    def initial(self) -> frozenset:
        return frozenset({((), "")})

    def _close(self, words, partial):
        """Finish ``partial`` as a word; None if it is not a legal next word."""
        return words + (partial,) if partial in self.nxt(words) else None

    def step(self, states: frozenset, ch: str) -> frozenset:
        out = set()
        for st in states:
            if st == self.END:
                if ch == "\n":
                    out.add(st)
                continue
            words, partial = st
            if ch in " \t":
                if not partial:
                    out.add(st)
                else:
                    w = self._close(words, partial)
                    if w is not None:
                        out.add((w, ""))
                continue
            if ch == "\n":
                continue
            if ch == ".":
                if partial and any(x.startswith(partial + ".") for x in self.nxt(words)):
                    out.add((words, partial + "."))
                w = self._close(words, partial) if partial else words
                if w is not None and "." in self.nxt(w):
                    out.add(self.END)
                continue
            p = partial + ch
            if any(x.startswith(p) for x in self.nxt(words)):
                out.add((words, p))
        return frozenset(out)

    def run(self, states: frozenset, text: str) -> frozenset:
        for ch in text:
            states = self.step(states, ch)
            if not states:
                break
        return states

    def complete(self, states: frozenset) -> bool:
        return self.END in states


class AceLogitsProcessor:
    """Hugging Face logits processor: the generated continuation must be one sentence of the
    coding-rule language (then EOS). Allowed token ids are cached per automaton state."""

    def __init__(self, tokenizer, grammar: AceGrammar, eos_token_id: Optional[int] = None, max_words: int = 60):
        from ..decoding import token_bytes_table

        self.auto = AceTextAutomaton(grammar, max_words)
        self.token_text = [b.decode("utf-8", errors="strict") if b else None
                           for b in _safe_bytes(token_bytes_table(tokenizer))]
        self.eos = tokenizer.eos_token_id if eos_token_id is None else eos_token_id
        self._cache: Dict[frozenset, List[int]] = {}
        self.prompt_len: Optional[int] = None
        # character trie over token texts: a scan visits only prefixes the grammar can still accept
        self._trie: dict = {}
        for tid, t in enumerate(self.token_text):
            if t:
                node = self._trie
                for ch in t:
                    node = node.setdefault(ch, {})
                node.setdefault(None, []).append(tid)

    def reset(self):
        self.prompt_len = None

    def state_for_text(self, text: str) -> frozenset:
        return self.auto.run(self.auto.initial(), text)

    def allowed(self, states: frozenset) -> List[int]:
        if states in self._cache:
            return self._cache[states]
        out: List[int] = []
        stack = [(self._trie, states)]
        while stack:
            node, st = stack.pop()
            for ch, child in node.items():
                if ch is None:
                    continue
                ns = self.auto.step(st, ch)
                if ns:
                    out += child.get(None, [])
                    stack.append((child, ns))
        if self.auto.complete(states) and self.eos is not None:
            out = [self.eos]                  # one sentence per generation
        self._cache[states] = out
        return out

    def __call__(self, input_ids, scores):
        import torch

        if self.prompt_len is None:
            self.prompt_len = input_ids.shape[1]
        for b in range(input_ids.shape[0]):
            gen = [t for t in input_ids[b, self.prompt_len:].tolist() if t != self.eos]
            text = "".join(self.token_text[t] or "" for t in gen)
            ids = self.allowed(self.state_for_text(text)) or ([self.eos] if self.eos is not None else [])
            mask = torch.full_like(scores[b], float("-inf"))
            mask[ids] = 0.0
            scores[b] = scores[b] + mask
        return scores


def _safe_bytes(table):
    """Tokens that are partial UTF-8 sequences cannot occur in this ASCII language: drop them."""
    out = []
    for b in table:
        try:
            out.append(b if b is None or b.decode("utf-8").isascii() else None)
        except UnicodeDecodeError:
            out.append(None)
    return out


class HFBackend:
    """Local Hugging Face causal LM, constrained to the rule language. ``chat`` matches
    :class:`ChatBackend` so :class:`LLMTranslator` can use either. Every reply parses, so the
    repair loop is only needed when the model would rather decline - it cannot, under the mask;
    use a chat backend when declining matters."""

    def __init__(self, tokenizer, model, grammar: Optional[AceGrammar] = None, max_new_tokens: int = 160,
                 do_sample: bool = False, max_words: int = 40):
        """``grammar=None``: unconstrained generation (use with :class:`LLMTranslator`'s repair loop,
        which also lets the model DECLINE)."""
        self.tok, self.model, self.max_new_tokens, self.do_sample = tokenizer, model, max_new_tokens, do_sample
        self.proc = AceLogitsProcessor(tokenizer, grammar, max_words=max_words) if grammar is not None else None

    def chat(self, messages: List[dict], temperature: Optional[float] = None) -> str:
        import copy

        import torch
        from transformers import LogitsProcessorList

        if getattr(self.tok, "chat_template", None):
            prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt = "\n".join(m["content"] for m in messages if m["role"] != "system")[-1500:] + "\nACE:"
        ids = self.tok(prompt, return_tensors="pt")["input_ids"]
        # The system prompt and few-shot turns are the same for every guideline: keep their KV cache.
        prefix = getattr(self, "_prefix", None)
        cache = None
        if prefix is not None and ids.shape[1] > prefix[0].shape[1] and torch.equal(ids[0, :prefix[0].shape[1]], prefix[0][0]):
            cache = copy.deepcopy(prefix[1])
        elif getattr(self.tok, "chat_template", None) and len(messages) > 2:
            head = self.tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=False)
            hid = self.tok(head, return_tensors="pt")["input_ids"]
            if torch.equal(ids[0, :hid.shape[1]], hid[0]):
                with torch.no_grad():
                    out = self.model(input_ids=hid, use_cache=True)
                self._prefix = (hid, out.past_key_values)
                cache = copy.deepcopy(out.past_key_values)
        procs = []
        if self.proc is not None:
            self.proc.reset()
            procs = [self.proc]
        kw = {"do_sample": True, "temperature": temperature} if (temperature or 0) > 0 else {"do_sample": self.do_sample}
        if cache is not None:
            kw["past_key_values"] = cache
        out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=self.max_new_tokens,
                                  logits_processor=LogitsProcessorList(procs), stop_strings=["\n"], tokenizer=self.tok,
                                  eos_token_id=self.tok.eos_token_id, pad_token_id=self.tok.eos_token_id, **kw)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------- review and output

def review(cands: List[Candidate], ask: Callable[[str], str] = input, show: Callable[[str], None] = print,
           accept_all: bool = False, concepts: Iterable[str] = ()) -> List[Candidate]:
    """Show English, rule and paraphrase; accept (a), edit (e), or skip (s) each valid rule."""
    concepts = list(concepts)
    kept = []
    for i, c in enumerate(cands, 1):
        show(f"\n[{i}/{len(cands)}] {c.english}")
        if c.status != "ok":
            show(f"   {c.status}: {c.reason or '; '.join(c.errors)}")
            if accept_all:
                continue
        else:
            show(f"   rule:       {c.ace}\n   paraphrase: {c.paraphrase}")
            if c.agreement is not None:
                show(f"   agreement:  {c.agreement:.2f}")
            for f in c.flags:
                show(f"   REVIEW:     {f}")
            if accept_all:
                if c.needs_review:
                    show("   not accepted automatically (needs review); re-run without --yes")
                else:
                    kept.append(c)
                continue
        while True:
            ans = ask("   [a]ccept, [e]dit, [s]kip? " if c.status == "ok" else "   [e]dit or [s]kip? ").strip().lower()
            if ans.startswith("a") and c.status == "ok":
                kept.append(c)
                break
            if ans.startswith("s") or ans == "":
                break
            if ans.startswith("e"):
                c.ace = ask("   rule: ").strip()
                c.errors, c.status, c.flags, c.agreement = [], "", [], None   # a person wrote it
                finish(c, concepts)
                show(f"   {c.status}: {c.paraphrase or '; '.join(c.errors)}")
    return kept


def write_rules(cands: Sequence[Candidate], path, prefix: str = "G", existing: str = "",
                concepts: Iterable[str] = ()) -> str:
    """Append accepted rules with fresh ids; the whole file is re-parsed and compiled first."""
    from .ace import parse_rules

    concepts = list(concepts)
    used = set(re.findall(r"^\s*([A-Za-z][A-Za-z0-9_]*):", existing, flags=re.M))
    lines, n = [], 0
    for c in cands:
        n += 1
        while f"{prefix}{n}" in used:
            n += 1
        used.add(f"{prefix}{n}")
        lines.append(f"# from: {c.english}\n{prefix}{n}: {c.ace}")
    text = (existing.rstrip() + "\n\n" if existing.strip() else "") + "\n".join(lines) + "\n"
    compile_rules(parse_rules(text, concepts=concepts))          # raises if anything is off
    Path(path).write_text(text, encoding="utf-8")
    return text


# ---------------------------------------------------------------------------- factory

def make_translator(lexicon: Dict[str, dict], backend: str = "pattern", base_url: Optional[str] = None,
                    model: Optional[str] = None, api_key: str = "unused", rules_text: str = "",
                    max_attempts: int = 3, fallback: bool = True, samples: int = 1,
                    sample_temperature: float = 0.7, min_agreement: float = 0.75):
    """``pattern`` (offline), ``chat`` (OpenAI-compatible endpoint), or ``auto``: patterns first,
    then the chat model for guidelines the patterns decline."""
    from ..clinical import ClinicalLinker

    linker = ClinicalLinker(lexicon)
    pat = PatternTranslator(linker, lexicon)
    if backend == "pattern":
        return pat
    if not (base_url and model):
        raise ValueError("the chat backend needs --base-url and --model (any OpenAI-compatible server)")
    llm = LLMTranslator(ChatBackend(base_url, model, api_key), linker, lexicon,
                        known_codes(lexicon, rules_text), max_attempts=max_attempts, name=f"chat:{model}",
                        samples=samples, sample_temperature=sample_temperature, min_agreement=min_agreement)
    if backend == "chat":
        return llm
    return ChainTranslator([pat, llm])


class ChainTranslator:
    """Try translators in order; the first valid, unflagged rule wins. If every valid rule is
    flagged, the first one is returned (still flagged); otherwise the last answer stands."""

    def __init__(self, translators):
        self.translators = translators
        self.name = "+".join(t.name for t in translators)

    def translate(self, sentence: str) -> Candidate:
        cand, flagged = None, None
        for t in self.translators:
            cand = t.translate(sentence)
            if cand.status == "ok" and not cand.needs_review:
                return cand
            if cand.status == "ok" and flagged is None:
                flagged = cand
        return flagged or cand
