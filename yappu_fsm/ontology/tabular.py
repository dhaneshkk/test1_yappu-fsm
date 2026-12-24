"""ICD-10-CM Tabular List as an ontology (CDC/NCHS XML, public domain).

What it gives the coder:

* the hierarchy (chapter > section > category > subcategory > code), so rules can talk about
  code families ("a code in E11.3") and the code file can be checked (billable = a leaf that
  needs no 7th character);
* the instructional notes of every code with inheritance from its ancestors: Excludes1,
  Excludes2, Code first, Use additional code, Code also, Includes and inclusion terms;
* the chapter of each code, which gives the kind used by sequencing rules (chapter 18 =
  symptom, 20 = external cause, 21 = factor, else diagnosis).

Notes refer to codes in free text: "type 1 diabetes mellitus (E10.-)", "(E08-E13)",
"code to identify stage of chronic kidney disease (N18.1-N18.6)". :func:`refs` extracts those
references as prefix ranges and :meth:`Tabular.matches` tests a code against them.

:meth:`Tabular.facts` turns the notes into Datalog facts for a given universe of codes (the codes
the lexicon and the rules can produce), so the rule engine stays small:

    excl1(patient, A, B, Note)   A has (or inherits) an Excludes1 note that covers B
    seq(patient, A, B, Note)     A should come before B (Use additional code at A naming B,
                                 or Code first at B naming A)

and :func:`tabular_rules` uses them: ``conflict`` when both codes of an Excludes1 pair are
final (not blocked), ``precedes`` for the sequencing notes. The note text travels in the fact, so every
conflict or ordering in a proof shows the Tabular instruction it came from.
"""

from __future__ import annotations

import gzip
import io
import json
import os
import re
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

NOTE_KINDS = ("includes", "inclusionTerm", "excludes1", "excludes2", "codeFirst", "useAdditionalCode", "codeAlso")
CDC_DIR = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/ICD10CM/{year}/"
ZIP_NAME = "icd10cm-table-and-index-{year}.zip"
DEFAULT_YEAR = 2027

_CODE = r"[A-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?"
_REF = re.compile(rf"(?<![A-Za-z0-9])({_CODE})(?:\.?-)?(?:\s*-\s*({_CODE})(?:\.?-)?)?(?![A-Za-z0-9])")


def refs(text: str) -> List[Tuple[str, str]]:
    """Code references in a note as inclusive prefix ranges ``(lo, hi)``.

    >>> refs("type 1 diabetes mellitus (E10.-)")
    [('E10', 'E10')]
    >>> refs("code to identify stage of chronic kidney disease (N18.1-N18.6)")
    [('N18.1', 'N18.6')]
    """
    out = []
    for m in _REF.finditer(text):
        lo, hi = m.group(1), m.group(2) or m.group(1)
        out.append((lo.rstrip("."), hi.rstrip(".")))
    return out


def in_range(code: str, lo: str, hi: str) -> bool:
    """``code`` falls in the prefix range: E11.9 is in (E08, E13); N18.9 is not in (N18.1, N18.6)."""
    return code[:len(lo)] >= lo and code[:len(hi)] <= hi


@dataclass
class Node:
    code: str
    desc: str
    parent: Optional[str]            # parent code, or "ch<N>" / "sec<ID>" for top-level categories
    chapter: int
    children: List[str] = field(default_factory=list)
    notes: Dict[str, List[str]] = field(default_factory=dict)
    seventh: bool = False            # has (or inherits) a 7th-character definition
    ext: Dict[str, str] = field(default_factory=dict)   # own 7th characters: {"A": "initial encounter", ...}


class Tabular:
    def __init__(self, nodes: Dict[str, Node], year: int, groups: Dict[str, Node]):
        self.nodes, self.year, self.groups = nodes, year, groups   # groups: chapters and sections

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_xml(cls, source) -> "Tabular":
        root = ET.parse(source).getroot()
        year = int(root.findtext("version") or 0)
        nodes: Dict[str, Node] = {}
        groups: Dict[str, Node] = {}

        def notes_of(el) -> Dict[str, List[str]]:
            out = {}
            for k in NOTE_KINDS:
                texts = [n.text.strip() for sub in el.findall(k) for n in sub.findall("note") if n.text]
                if texts:
                    out[k] = texts
            return out

        def walk(el, parent: str, chapter: int, seventh: bool):
            code = el.findtext("name").strip()
            s7 = el.find("sevenChrDef")
            has7 = seventh or s7 is not None
            ext = {e.get("char"): (e.text or "").strip() for e in s7.findall("extension")} if s7 is not None else {}
            node = Node(code, (el.findtext("desc") or "").strip(), parent, chapter, notes=notes_of(el), seventh=has7, ext=ext)
            nodes[code] = node
            for d in el.findall("diag"):
                node.children.append(d.findtext("name").strip())
                walk(d, code, chapter, has7)

        for ch in root.findall("chapter"):
            num = int(ch.findtext("name"))
            cid = f"ch{num}"
            groups[cid] = Node(cid, (ch.findtext("desc") or "").strip(), None, num, notes=notes_of(ch))
            for sec in ch.findall("section"):
                sid = "sec" + sec.get("id", "")
                groups[sid] = Node(sid, (sec.findtext("desc") or "").strip(), cid, num, notes=notes_of(sec))
                for d in sec.findall("diag"):
                    walk(d, sid, num, False)
        return cls(nodes, year, groups)

    @classmethod
    def load(cls, path) -> "Tabular":
        """Tabular XML, a CDC table-and-index zip, or a JSON(.gz) cache written by :meth:`save`."""
        p = Path(path)
        if p.suffix == ".zip":
            with zipfile.ZipFile(p) as z:
                name = next(n for n in z.namelist() if "tabular" in n.lower() and n.endswith(".xml"))
                return cls.from_xml(io.BytesIO(z.read(name)))
        if p.suffix == ".xml":
            return cls.from_xml(p)
        opener = gzip.open if p.suffix == ".gz" else open
        with opener(p, "rt", encoding="utf-8") as f:
            d = json.load(f)
        mk = lambda x: Node(**x)
        return cls({k: mk(v) for k, v in d["nodes"].items()}, d["year"], {k: mk(v) for k, v in d["groups"].items()})

    def save(self, path) -> None:
        from dataclasses import asdict
        d = {"year": self.year, "nodes": {k: asdict(v) for k, v in self.nodes.items()},
             "groups": {k: asdict(v) for k, v in self.groups.items()}}
        p = Path(path)
        opener = gzip.open if p.suffix == ".gz" else open
        with opener(p, "wt", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, separators=(",", ":"))

    def subset(self, codes: Iterable[str]) -> "Tabular":
        """Only these codes, their ancestors and their groups: small enough to ship as test data."""
        keep: Set[str] = set()
        codes = [self.base(c) or c for c in codes]
        for c in codes:
            keep |= {a for a in [c] + self.ancestors(c) if a in self.nodes}
        nodes = {}
        for c in keep:
            n = self.nodes[c]
            nodes[c] = Node(n.code, n.desc, n.parent, n.chapter, [x for x in n.children if x in keep], n.notes,
                            n.seventh, n.ext)
        groups = {g: self.groups[g] for c in keep for g in self._groups_of(c)}
        return Tabular(nodes, self.year, groups)

    # ------------------------------------------------------------------ hierarchy
    def seventh_chars(self, code: str) -> Dict[str, str]:
        """7th characters that apply to a node (its own definition or the nearest ancestor's)."""
        for c in [code] + self.ancestors(code):
            if c in self.nodes and self.nodes[c].ext:
                return self.nodes[c].ext
        return {}

    def base(self, code: str) -> Optional[str]:
        """The Tabular node of a code: itself, or for a 7th-character code (E11.3291, S72.001A,
        T28.40XD) the node it extends, if that character is defined there."""
        if code in self.nodes:
            return code
        stem, ch = code[:-1], code[-1:]
        node = stem.rstrip("X") if stem.endswith("X") else stem
        node = node.rstrip(".")
        if node in self.nodes and self.nodes[node].seventh and not self.nodes[node].children \
                and ch in self.seventh_chars(node) and len(code.replace(".", "")) == 7:
            return node
        return None

    def __contains__(self, code: str) -> bool:
        return self.base(code) is not None

    def desc(self, code: str) -> str:
        b = self.base(code)
        if b is None:
            raise KeyError(code)
        if b == code:
            return self.nodes[b].desc
        return f"{self.nodes[b].desc}, {self.seventh_chars(b)[code[-1]]}"

    def ancestors(self, code: str) -> List[str]:
        b = self.base(code)
        if b is not None and b != code:
            return [b] + self.ancestors(b)
        out, p = [], self.nodes[code].parent if code in self.nodes else None
        while p and p in self.nodes:
            out.append(p)
            p = self.nodes[p].parent
        return out

    def _groups_of(self, code: str) -> List[str]:
        top = ([self.base(code) or code] + self.ancestors(code))[-1]
        g, out = self.nodes[top].parent, []
        while g and g in self.groups:
            out.append(g)
            g = self.groups[g].parent
        return out

    def billable(self, code: str) -> bool:
        """A leaf that needs no 7th character, or a leaf plus a defined 7th character."""
        b = self.base(code)
        if b is None:
            return False
        n = self.nodes[b]
        return not n.children and (b != code or not n.seventh)

    def kind(self, code: str) -> str:
        b = self.base(code)
        ch = self.nodes[b].chapter if b else 0
        return {18: "symptom", 20: "external", 21: "factor"}.get(ch, "diagnosis")

    def in_family(self, code: str, family: str) -> bool:
        return (code == family or family in self.ancestors(code)) if code in self else code.startswith(family)

    # ------------------------------------------------------------------ notes
    def notes(self, code: str, kind: str, inherit: bool = True) -> List[Tuple[str, str]]:
        """``(owner, text)`` for each note of ``kind`` at the code, its ancestors and its groups."""
        chain = [code] + (self.ancestors(code) if inherit else [])
        out = [(c, t) for c in chain if c in self.nodes for t in self.nodes[c].notes.get(kind, [])]
        if inherit and code in self:
            out += [(g, t) for g in self._groups_of(code) for t in self.groups[g].notes.get(kind, [])]
        return out

    def matches(self, code: str, text: str) -> bool:
        return any(in_range(code, lo, hi) for lo, hi in refs(text))

    def _noted(self, code: str, kind: str) -> List[Tuple[str, str, List[Tuple[str, str]]]]:
        """Cached ``(owner, text, refs)`` of the code's inherited notes of one kind."""
        cache = self.__dict__.setdefault("_note_cache", {})
        key = (code, kind)
        if key not in cache:
            cache[key] = [(o, t, refs(t)) for o, t in self.notes(code, kind)] if code in self else []
        return cache[key]

    @staticmethod
    def _hit(code: str, rs) -> bool:
        return any(in_range(code, lo, hi) for lo, hi in rs)

    def excludes1_pairs(self, universe: Iterable[str], right: Optional[Iterable[str]] = None) -> List[Tuple[str, str, str]]:
        """``(a, b, note)``: a carries an Excludes1 note that covers b. With ``right``, a ranges
        over ``universe`` and b over ``right`` (for incremental, per-note facts)."""
        u = sorted(set(universe))
        r = u if right is None else sorted(set(right))
        out = []
        for a in u:
            for owner, text, rs in self._noted(a, "excludes1"):
                for b in r:
                    if b != a and self._hit(b, rs) and not self.in_family(b, owner):
                        out.append((a, b, f"Excludes1 at {owner}: {text}"))
        return out

    def sequence_pairs(self, universe: Iterable[str], right: Optional[Iterable[str]] = None) -> List[Tuple[str, str, str]]:
        """``(first, second, note)`` from Use additional code (at first) and Code first (at second)."""
        u = sorted(set(universe))
        r = u if right is None else sorted(set(right))
        out = []
        for a in u:
            for owner, text, rs in self._noted(a, "useAdditionalCode"):
                out += [(a, b, f"Use additional code at {owner}: {text}") for b in r if b != a and self._hit(b, rs)]
            for owner, text, rs in self._noted(a, "codeFirst"):
                out += [(b, a, f"Code first at {owner}: {text}") for b in r if b != a and self._hit(b, rs)]
        return out

    MANIFESTATION = re.compile(r"\bin (?:other )?diseases? classified elsewhere\b", re.I)

    def is_manifestation(self, code: str) -> bool:
        """Manifestation codes ("... in diseases classified elsewhere") are never first-listed
        (Guideline I.A.13); the title of the code or of an ancestor says so."""
        return code in self and any(self.MANIFESTATION.search(self.nodes[c].desc)
                                    for c in [self.base(code)] + self.ancestors(code) if c in self.nodes)

    def excludes2_pairs(self, universe: Iterable[str], right: Optional[Iterable[str]] = None) -> List[Tuple[str, str, str]]:
        """``(a, b, note)``: a has an Excludes2 note covering b, so both may be reported together."""
        u = sorted(set(universe))
        r = u if right is None else sorted(set(right))
        out = []
        for a in u:
            for owner, text, rs in self._noted(a, "excludes2"):
                for b in r:
                    if b != a and self._hit(b, rs) and not self.in_family(b, owner):
                        out.append((a, b, f"Excludes2 at {owner}: {text}"))
        return out

    def code_also_hints(self, finals: Sequence[str]) -> List[str]:
        """'Code also' notes of the final codes that no final code satisfies yet: the Tabular asks
        for another code when the condition is documented, so a person checks the record."""
        out = []
        for c in finals:
            for owner, text, rs in self._noted(c, "codeAlso"):
                if rs and any(self._hit(f, rs) for f in finals if f != c):
                    continue
                h = f"{c}: Code also at {owner}: {text}"
                if h not in out:
                    out.append(h)
        return out

    def facts(self, universe: Iterable[str], patient: str = "patient", base: Iterable[str] = ()) -> List[tuple]:
        """Facts among ``universe``. If ``base`` is given, only pairs that involve at least one code
        outside ``base`` (the pairs within ``base`` are assumed to be computed already)."""
        u, b = set(universe), set(base)
        if not b:
            pairs_e, pairs_s = self.excludes1_pairs(u), self.sequence_pairs(u)
        else:
            new = u - b
            pairs_e = self.excludes1_pairs(new, u) + self.excludes1_pairs(u - new, new)
            pairs_s = self.sequence_pairs(new, u) + self.sequence_pairs(u - new, new)
        f = [("excl1", patient, a, c, n) for a, c, n in dict.fromkeys(pairs_e)]
        f += [("seq", patient, a, c, n) for a, c, n in dict.fromkeys(pairs_s)]
        f += [("manif", patient, c) for c in sorted(u - b if b else u) if self.is_manifestation(c)]
        return f

    def show(self, code: str) -> str:
        if code not in self:
            return f"{code}: not in the FY{self.year} Tabular List"
        n = self.nodes[self.base(code)]
        lines = [f"{code}  {self.desc(code)}",
                 f"  {'billable' if self.billable(code) else 'not billable (category or needs 7th character)'}"
                 f"; chapter {n.chapter}; kind {self.kind(code)}",
                 "  path: " + " > ".join(reversed([code] + self.ancestors(code)))]
        for k in NOTE_KINDS:
            for owner, t in self.notes(code, k):
                lines.append(f"  {k} [{owner}]: {t}")
        return "\n".join(lines)


# ---------------------------------------------------------------------- rules that use the facts

def tabular_rules():
    from ..rules.datalog import Literal, Rule, Var

    P, A, B, N = Var("P"), Var("A"), Var("B"), Var("N")
    return [
        Rule(Literal("conflict", (P, A, B)), [Literal("final", (P, A)), Literal("final", (P, B)),
                                              Literal("excl1", (P, A, B, N))],
             "TAB_EXCL1", "Tabular List: codes under an Excludes1 note are not reported together"),
        Rule(Literal("precedes", (P, A, B)), [Literal("code", (P, A)), Literal("code", (P, B)),
                                              Literal("seq", (P, A, B, N))],
             "TAB_SEQ", "Tabular List: 'use additional code' / 'code first' sequencing"),
        Rule(Literal("not_first", (P, A)), [Literal("final", (P, A)), Literal("manif", (P, A))],
             "TAB_MANIF", "Tabular List: a manifestation code ('in diseases classified elsewhere') is never first-listed"),
    ]


# ---------------------------------------------------------------------- locating the data

def cache_dir() -> Path:
    return Path(os.environ.get("YAPPU_CACHE", Path.home() / ".cache" / "yappu"))


def default_path(year: int = DEFAULT_YEAR) -> Path:
    return Path(os.environ.get("YAPPU_TABULAR", cache_dir() / f"icd10cm-tabular-{year}.json.gz"))


def fetch(year: int = DEFAULT_YEAR, dest: Optional[Path] = None, url: Optional[str] = None) -> Path:
    """Download the CDC table-and-index zip, parse the Tabular List and write the JSON cache."""
    dest = Path(dest or default_path(year))
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = url or CDC_DIR.format(year=year) + ZIP_NAME.format(year=year)
    with urllib.request.urlopen(url, timeout=300) as r:
        data = r.read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        name = next(n for n in z.namelist() if "tabular" in n.lower() and n.endswith(".xml"))
        tab = Tabular.from_xml(io.BytesIO(z.read(name)))
        tab.save(dest)
        idx = [n for n in z.namelist() if re.search(r"(?<!e)index-\d{4}\.xml$", n)]
        if idx:                                         # the Alphabetic Index ships in the same zip
            from .index import build_lexicon, parse_index, save_lexicon
            lex = build_lexicon(parse_index(io.BytesIO(z.read(idx[0]))), tab)
            save_lexicon(lex, dest.parent / f"icd10cm-index-lexicon-{year}.json.gz")
    return dest


def load_default(year: int = DEFAULT_YEAR, allow_subset: bool = True) -> Optional[Tabular]:
    """The full cache if present, else the bundled subset (demo codes only), else None."""
    p = default_path(year)
    if p.exists():
        return Tabular.load(p)
    if allow_subset:
        from .. import data_path
        sub = Path(data_path(f"tabular_subset_{year}.json"))
        if sub.exists():
            return Tabular.load(sub)
    return None


def synonym_suggestions(tab: Tabular, lexicon: Dict[str, dict]) -> Dict[str, List[str]]:
    """Inclusion terms of each entity's default code, as candidate synonyms for the linker.

    Suggestions only: an inclusion term can be broader or narrower than the lexicon entry, so a
    person decides which to add. "NOS" is dropped; terms already equal to the entity are skipped."""
    out: Dict[str, List[str]] = {}
    for entity, cmap in lexicon.items():
        code = cmap.get("PRESENT_UNSPECIFIED") or cmap.get("PRESENT")
        if not isinstance(code, str) or code not in tab:
            continue
        terms = []
        for owner, t in tab.notes(code, "inclusionTerm", inherit=False):
            t = re.sub(r"\s+NOS\b", "", t).strip().lower()
            if t and t != entity and t not in terms:
                terms.append(t)
        if terms:
            out[entity] = terms
    return out


def check_lexicon(tab: Tabular, lexicon: Dict[str, dict]) -> List[str]:
    """Problems with lexicon codes: unknown, not billable, or a sequencing note that a lexicon
    code pair does not satisfy (shown as information)."""
    out = []
    for entity, cmap in lexicon.items():
        for key, v in cmap.items():
            for c in ([v] if isinstance(v, str) else v):
                if c not in tab:
                    out.append(f"{entity} [{key}]: {c} is not in the FY{tab.year} Tabular List")
                elif key.startswith("SEVENTH"):
                    n = tab.nodes.get(c)
                    if n is None or n.children or not n.seventh:
                        out.append(f"{entity} [{key}]: {c} does not take a 7th character")
                elif not tab.billable(c):
                    out.append(f"{entity} [{key}]: {c} is not billable ({tab.desc(c)})")
    return out
