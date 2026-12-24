"""Note -> linker facts -> Datalog (compiled from controlled-English rules) -> codes with proofs."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

from ..clinical.linker import ClinicalLinker, Finding
from .ace import AceRule, compile_rules, parse_rules
from .datalog import Fact, Program

PATIENT = "patient"
SIDE = {"RIGHT": "right", "LEFT": "left", "BILATERAL": "both"}
PRED = {"PRESENT": "has", "UNCERTAIN": "uncertain", "HISTORICAL": "history",
        "FAMILY_HISTORY": "family", "NEGATED": "negated", "HYPOTHETICAL": "hypothetical"}


ENCOUNTER_PATTERNS = [      # most specific first; the 7th character itself is chosen by rules
    ("sequela", r"\b(?:sequela[e]?|late effects?|residual (?:of|from))\b"),
    ("subsequent", r"\b(?:subsequent (?:encounter|visit|care)|routine healing|healing phase|recovery phase)\b"),
    ("initial", r"\b(?:initial (?:encounter|visit|evaluation|treatment)|active treatment)\b"),
]
_REL = r"\s*(?:is |are |was |were |likely |probably )?"
_ART = r"\s*(?:the |his |her |their |a |an |underlying )?"
DUE_TO = re.compile(rf"^{_REL}(?:due to|secondary to|caused by|attributed to|attributable to|from|related to|"
                    rf"associated with|in the setting of){_ART}\s*$")
UNRELATED = re.compile(rf"^{_REL}(?:not related to|unrelated to|not due to|not secondary to|not caused by|"
                       rf"not attributed to|not attributable to|independent of){_ART}\s*$")
CAUSING = re.compile(rf"^{_REL}(?:causing|leading to|resulting in|with resultant|complicated by){_ART}\s*$")


def encounter_type(note: str) -> Optional[str]:
    low = note.lower()
    for kind, pat in ENCOUNTER_PATTERNS:
        if re.search(pat, low):
            return kind
    return None


def relations(findings: Sequence[Finding]) -> List[Tuple[str, str, str]]:
    """(due_to | unrelated, X, Y) between two findings of the same clause, from the words between
    them: "anemia due to CKD", "CKD not related to hypertension", "hypertension causing CKD"."""
    out = []
    by_clause: Dict[str, List[Finding]] = {}
    for f in findings:
        by_clause.setdefault(f.clause, []).append(f)
    for clause, fs in by_clause.items():
        low = clause.lower()
        spans = []
        for f in fs:
            i = low.find(f.raw_mention.lower())
            if i >= 0:
                spans.append((i, i + len(f.raw_mention), concept(f.entity)))
        spans.sort()
        for (a0, a1, x), (b0, b1, y) in zip(spans, spans[1:]):
            between = low[a1:b0]
            if UNRELATED.match(between):
                out.append(("unrelated", x, y))
            elif DUE_TO.match(between):
                out.append(("due_to", x, y))
            elif CAUSING.match(between):
                out.append(("due_to", y, x))
    return out


def concept(entity: str) -> str:
    return entity.replace(" ", "-")


def code_kind(code: str) -> str:
    """ICD-10-CM chapter class: R = symptom, Z = factor, V-Y = external cause, else diagnosis."""
    c = code[:1].upper()
    return "symptom" if c == "R" else "factor" if c == "Z" else "external" if c in "VWXY" else "diagnosis"


@dataclass
class CodingResult:
    codes: List[str]                                  # final, sequenced
    blocked: Dict[str, List[str]]                     # code -> proof lines of the block
    conflicts: List[Tuple[str, str, List[str]]]       # (code, code, proof)
    proofs: Dict[str, List[str]]                      # final code -> proof lines
    findings: List[Finding]
    facts: List[Fact]
    setting: str
    incomplete: List[str] = field(default_factory=list)   # codes that still need a 7th character
    hints: List[str] = field(default_factory=list)        # Tabular 'Code also' / Excludes2 notes for review

    def report(self) -> str:
        out = [f"setting: {self.setting}", "final codes: " + (", ".join(self.codes) or "(none)")]
        for c in self.codes:
            out.append(f"\n[{c}]")
            out += ["  " + l for l in self.proofs[c]]
        for c in self.incomplete:
            out.append(f"\nINCOMPLETE {c}: needs a 7th character (no rule chose one for this encounter)")
        for h in self.hints:
            out.append(f"\nREVIEW {h}")
        for c, proof in self.blocked.items():
            out.append(f"\nblocked {c}:")
            out += ["  " + l for l in proof]
        for a, b, proof in self.conflicts:
            out.append(f"\nCONFLICT {a} / {b} (coder review):")
            out += ["  " + l for l in proof]
        return "\n".join(out)


class RuleCoder:
    """Combine the fast rule-based linker (facts) with controlled-English coding rules (Datalog).

    The linker always runs in outpatient mode (uncertain diagnoses produce no code);
    the encounter setting becomes the fact ``setting(patient, outpatient|inpatient)``
    and rules such as INPT_UNCERTAIN decide what to do with uncertain findings.
    """

    def __init__(self, linker: ClinicalLinker, rules: Union[str, Path, Sequence[AceRule]], ontology=None):
        """``ontology``: an :class:`~yappu_fsm.ontology.Tabular`. With it, kinds come from the code's
        chapter, family conditions use the real hierarchy, and the Tabular List's Excludes1 and
        sequencing notes become facts used by the rules TAB_EXCL1 and TAB_SEQ."""
        self.linker = linker if linker.setting == "outpatient" else ClinicalLinker(linker.lexicon)
        if isinstance(rules, Path) or (isinstance(rules, str) and "\n" not in rules and len(rules) < 4096
                                        and Path(rules).exists()):
            rules = Path(rules).read_text(encoding="utf-8")
        if isinstance(rules, str):
            rules = parse_rules(rules, concepts=self.linker.lexicon.keys())
        self.rules: List[AceRule] = list(rules)
        self.program: Program = compile_rules(self.rules)
        self.ontology = ontology
        if ontology is not None:
            from ..ontology import tabular_rules
            for r in tabular_rules():
                self.program.add(r)
        self.rules_by_id = {r.rid: r for r in self.program.rules}
        # Code facts (kind/3, in_family/3 and, with the ontology, excl1/4 and seq/4) are computed per
        # note for the codes that note can produce plus the codes the rules mention, so a lexicon
        # with tens of thousands of codes (the Alphabetic Index) costs nothing up front.
        self.families = {lit.args[2] for r in self.program.rules for lit in r.body
                         if lit.pred == "in_family" and isinstance(lit.args[2], str)}
        rule_codes = set()
        for r in self.program.rules:
            for lit in [r.head] + r.body:
                args = lit.args[1:2] if lit.pred == "in_family" else lit.args     # a family is not a code
                rule_codes |= {a for a in args if isinstance(a, str) and re.match(r"^[A-Z][0-9][0-9A-Z]", a)}
        self.rule_codes = sorted(rule_codes - self.families)
        self._kind = (lambda c: ontology.kind(c) if c in ontology else code_kind(c)) if ontology is not None else code_kind
        self._member = (lambda c, f: ontology.in_family(c, f)) if ontology is not None else (lambda c, f: c.startswith(f))
        self._code_fact_cache: Dict[str, List[Fact]] = {}
        # concepts the rules talk about: a more specific finding ("chronic kidney disease stage 3a",
        # from the Index) also counts as each of them whose words it contains
        lex_concepts = {concept(e) for e in self.linker.lexicon}
        self.rule_concepts = sorted({a for r in self.program.rules for lit in [r.head] + r.body for a in lit.args
                                     if isinstance(a, str) and a in lex_concepts})
        self._static_facts = self._per_code_facts(self.rule_codes) + \
            (ontology.facts(self.rule_codes, PATIENT) if ontology is not None else [])

    def _per_code_facts(self, codes) -> List[Fact]:
        out: List[Fact] = []
        for c in codes:
            hit = self._code_fact_cache.get(c)
            if hit is None:
                hit = [("kind", PATIENT, c, self._kind(c))] + \
                      [("in_family", PATIENT, c, f) for f in sorted(self.families) if c != f and self._member(c, f)]
                self._code_fact_cache[c] = hit
            out += hit
        return out

    def lexicon_codes(self) -> List[str]:
        return sorted({c for v in self.linker.lexicon.values() for x in v.values()
                       for c in ([x] if isinstance(x, str) else x)})

    def code_facts(self, codes: Iterable[str]) -> List[Fact]:
        """kind / in_family / Tabular facts for these codes together with the rules' codes."""
        new = sorted(set(codes) - set(self.rule_codes))
        out = list(self._static_facts) + self._per_code_facts(new)
        if self.ontology is not None and new:
            out += self.ontology.facts(set(new) | set(self.rule_codes), PATIENT, base=self.rule_codes)
        return out

    @property
    def kind_facts(self) -> List[Fact]:
        """All code facts for every lexicon code (small lexicons; used by tools and the tutorial)."""
        return self.code_facts(self.lexicon_codes())

    def _candidates(self, f: Finding) -> List[str]:
        cmap = self.linker.lexicon.get(f.entity, {})
        val = cmap.get(f"PRESENT_{f.laterality}") or cmap.get("PRESENT_UNSPECIFIED") or cmap.get("PRESENT")
        return [] if val is None else ([val] if isinstance(val, str) else list(val))

    def facts_for(self, findings: Sequence[Finding], setting: str, note: str = "") -> List[Fact]:
        facts: List[Fact] = [("patient", PATIENT), ("setting", PATIENT, setting)]
        enc = encounter_type(note) if note else None
        if enc:
            facts.append(("encounter", PATIENT, enc))
        for f in findings:
            c = concept(f.entity)
            words = c.split("-")
            broader = [rc for rc in self.rule_concepts if rc != c and _contains(words, rc.split("-"))]
            for x in [c] + broader:
                facts.append((PRED[f.assertion], PATIENT, x))
                if f.laterality in SIDE:
                    facts.append(("side", PATIENT, x, SIDE[f.laterality]))
            for code in self._candidates(f):
                for x in [c] + broader:
                    facts.append(("candidate", PATIENT, x, code))
            for code in f.codes:                     # codes the linker assigned directly
                facts.append(("code", PATIENT, code))
            cm = self.linker.lexicon.get(f.entity, {})
            base = cm.get(f"SEVENTH_{f.laterality}") or cm.get("SEVENTH_UNSPECIFIED")
            if isinstance(base, str) and f.assertion in ("PRESENT", "HISTORICAL"):
                facts += [("code", PATIENT, base), ("needs7", PATIENT, base)]
        widen = lambda c: [c] + [rc for rc in self.rule_concepts if rc != c and _contains(c.split("-"), rc.split("-"))]
        facts += [(rel, PATIENT, xx, yy) for rel, x, y in relations(findings) for xx in widen(x) for yy in widen(y)]
        note_codes = {f[3] for f in facts if f[0] == "candidate"} | {f[2] for f in facts if f[0] == "code"}
        seen, out = set(), []
        for x in facts + self.code_facts(note_codes):
            if x not in seen:
                seen.add(x)
                out.append(x)
        return out

    def code(self, note: str, setting: str = "outpatient") -> CodingResult:
        if setting not in ("outpatient", "inpatient"):
            raise ValueError("setting must be 'outpatient' or 'inpatient'")
        findings = self.linker.process(note)
        facts = self.facts_for(findings, setting, note)
        m = self.program.run(facts)
        explain = lambda f: m.explain(f, self.rules_by_id, hide=("patient",))

        final_codes = [f[2] for f in m.query("final")]
        final = _sequence(self._base_order(final_codes, findings, m), [(f[2], f[3]) for f in m.query("precedes")])
        final = _first_listed(final, {f[2] for f in m.query("first")}, {f[2] for f in m.query("not_first")})
        # 7th characters: a rule adds one to a code that needs it (E.g. initial encounter -> A)
        ext = {}
        for f in sorted(m.query("ext")):
            ext.setdefault(f[2], f[3])
        needs = {f[2] for f in m.query("needs7")}
        incomplete, renamed = [], {}
        for c in list(final):
            if c in needs:
                full = compose_seventh(c, ext[c]) if c in ext else None
                if full and (self.ontology is None or self.ontology.billable(full)):
                    renamed[c] = full
                else:
                    incomplete.append(c)
        final = [renamed.get(c, c) for c in final]
        blocked = {f[2]: explain(f) for f in m.query("blocked") if ("code", PATIENT, f[2]) in m.facts}
        conflicts, seen_pairs = [], set()
        for f in sorted(m.query("conflict"), key=lambda f: tuple(sorted(f[2:4])) + tuple(f[2:4])):                 # an Excludes1 pair is often noted at both codes
            if frozenset(f[2:4]) not in seen_pairs:
                seen_pairs.add(frozenset(f[2:4]))
                conflicts.append((f[2], f[3], explain(f)))
        hints: List[str] = []
        if self.ontology is not None:
            hints = self.ontology.code_also_hints(final)
            # a hand-written conflict between codes the Tabular lets you report together
            for a, b, _ in conflicts:
                for x, y, note in self.ontology.excludes2_pairs([a], [b]) + self.ontology.excludes2_pairs([b], [a]):
                    hints.append(f"{a}/{b}: reported as a conflict, but the Tabular also allows both ({note})")
        back = {v: k for k, v in renamed.items()}
        proofs = {c: explain(("final", PATIENT, back.get(c, c))) + (
            [l for l in explain(("ext", PATIENT, back[c], ext[back[c]]))] if c in back else []) for c in final}
        return CodingResult(final, blocked, conflicts, proofs, findings, facts, setting, incomplete, hints)


    def _base_order(self, codes: List[str], findings: Sequence[Finding], m) -> List[str]:
        """Default position of each final code before 'precedes' constraints are applied.

        * a code the linker produced keeps the position of its finding;
        * a rule-derived code takes the position of the code it replaced (a code blocked
          by the same rule, or blocked because of it), e.g. E11.22 where E11.9 was;
        * otherwise it sits at the earliest finding its proof mentions.
        """
        key: Dict[str, Tuple[int, int]] = {}
        concept_pos: Dict[str, int] = {}
        for i, f in enumerate(findings):
            concept_pos.setdefault(concept(f.entity), i)
            for c in f.codes:
                key.setdefault(c, (i, len(key)))
        given = set(key)
        base = lambda rid: rid.split(".")[0]
        for c in codes:
            if c in given:
                continue
            why = m.why.get(("code", PATIENT, c), ("?", ()))
            links = []
            for bf in m.query("blocked"):
                bwhy = m.why.get(bf, ("?", ()))
                if bf[2] in key and (base(bwhy[0]) == base(why[0]) or ("code", PATIENT, c) in bwhy[1]):
                    links.append(key[bf[2]])
            if links:
                key[c] = (min(links)[0], min(links)[1] - 0.5)
                continue
            pos = [concept_pos[u[2]] for u in _walk(m, ("code", PATIENT, c)) if len(u) > 2 and u[2] in concept_pos]
            key[c] = (min(pos), -1) if pos else (10 ** 6, len(key))
        return sorted(codes, key=lambda c: key.get(c, (10 ** 6, 0)))


def _walk(m, fact, seen=None):
    seen = set() if seen is None else seen
    if fact in seen:
        return []
    seen.add(fact)
    out = [fact]
    for u in m.why.get(fact, ("?", ()))[1]:
        if u[0] != "not":
            out += _walk(m, u, seen)
    return out


def _contains(words: List[str], sub: List[str]) -> bool:
    n = len(sub)
    return 0 < n < len(words) + 1 and any(words[i:i + n] == sub for i in range(len(words) - n + 1))


def compose_seventh(base: str, ch: str) -> str:
    """S72.001 + A -> S72.001A; T28.40 + D -> T28.40XD; S06.0 + A -> S06.0XXA (placeholder X)."""
    raw = base.replace(".", "")
    raw = raw.ljust(6, "X") + ch
    return raw[:3] + "." + raw[3:]


def _first_listed(codes: List[str], first: set, never: set) -> List[str]:
    """Codes a rule makes first-listed go to the front (in their current order); a code that may
    never be first-listed moves behind the first code that may."""
    out = [c for c in codes if c in first] + [c for c in codes if c not in first]
    if out and out[0] in never:
        k = next((i for i, c in enumerate(out) if c not in never), None)
        if k is not None:
            out.insert(0, out.pop(k))
    return out


def _sequence(codes: List[str], before: List[Tuple[str, str]]) -> List[str]:
    """Stable topological order honouring 'X precedes Y' where both are present."""
    present = set(codes)
    edges = [(a, b) for a, b in before if a in present and b in present and a != b]
    out, remaining = [], list(codes)
    while remaining:
        for c in remaining:
            if not any(b == c and a in remaining for a, b in edges):
                out.append(c)
                remaining.remove(c)
                break
        else:  # cycle: keep original order for the rest
            out += remaining
            break
    return out
