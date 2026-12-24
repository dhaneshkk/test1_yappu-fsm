"""ICD-10-CM Alphabetic Index -> linker lexicon (CDC/NCHS XML, public domain).

The Index is organised by main term (the condition) with indented modifiers:

    Disease, kidney, chronic ............ N18.9
    Pneumonia (acute) ................... J18.9
        adenoviral ...................... J12.0
        with, lung abscess .............. J85.1
    Smoker -> see Dependence, drug, nicotine

:func:`build_lexicon` turns it into entries for :class:`~yappu_fsm.clinical.ClinicalLinker`:

* **Phrases.** A path of plain modifiers becomes the phrase a note would use, with the
  modifiers in front of the main term: "Disease, kidney, chronic" -> "chronic kidney disease";
  "Pneumonia, adenoviral" -> "adenoviral pneumonia". Short nonessential modifiers in
  parentheses give a second form ("Infection, urinary (tract)" -> "urinary tract infection").
  "NEC" and "NOS" are dropped. Paths through connectives ("with", "due to", "in", "without",
  "following", ...) are not phrases. Paths "with X" become combination candidates instead.
* **Codes.** An Index code can be incomplete ("M25.55-"). Every code is checked against the
  Tabular List. A billable code is used as it is. An incomplete code whose children are the
  right / left / bilateral / unspecified forms becomes a laterality map (PRESENT_RIGHT, ...).
  A leaf code that takes a 7th character is stored as SEVENTH_UNSPECIFIED: the coder's rules
  add A / D / S from the encounter type. Anything else is skipped and counted.
* **"see" entries** become synonyms: the target path is resolved and its code reused
  ("smoker" -> the code of "Dependence, drug, nicotine").
* **History.** "History, personal (of), X" and "History, family (of), X" add HISTORICAL_ and
  FAMILY_HISTORY_ codes to the entry for X when one exists.
* **Combinations** ("Diabetes, with, chronic kidney disease" -> E11.22) are returned separately.
  :func:`combination_rules` writes them as controlled-English rule suggestions, for review.

The curated lexicon wins over the Index for the entries both have (:func:`merge`).
"""

from __future__ import annotations

import io
import json
import re
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from ..textnorm import _sing, sing_key  # noqa: F401
from .tabular import Tabular

CONNECTIVES = {"with", "without", "due to", "in", "following", "and", "of", "complicating", "during",
               "associated with", "after", "from", "by", "on", "secondary to", "affecting", "involving",
               "resulting from", "causing", "specified", "unspecified", "other", "type", "see"}
DROP = re.compile(r"\b(?:NEC|NOS)\b")
SIDES = {"right": "RIGHT", "left": "LEFT", "bilateral": "BILATERAL", "unspecified": "UNSPECIFIED"}


@dataclass
class IndexNode:
    title: str                     # without nonessential modifiers
    nemod: str                     # "(acute) (double)" etc.
    code: Optional[str]
    see: Optional[str]
    manif: Optional[str]
    children: List["IndexNode"] = field(default_factory=list)


def _title(el) -> Tuple[str, str]:
    t = el.find("title")
    if t is None:
        return "", ""
    text = (t.text or "")
    nem = []
    for sub in t:
        if sub.tag == "nemod":
            nem.append((sub.text or "").strip())
        text += sub.tail or ""
    return re.sub(r"\s+", " ", text).strip(), " ".join(nem)


def _node(el) -> IndexNode:
    title, nemod = _title(el)
    n = IndexNode(title, nemod, (el.findtext("code") or "").strip() or None,
                  (el.findtext("see") or "").strip() or None, (el.findtext("manif") or "").strip() or None)
    for t in el.findall("term"):
        c = _node(t)
        if c.title.lower().startswith("note:"):
            # an explanatory note placed between terms: its terms continue the previous sibling
            # ("Failure, heart" ... "Note: heart failure stages ..." -> stage A-D, systolic)
            (n.children[-1].children if n.children else n.children).extend(c.children)
        else:
            n.children.append(c)
    return n


def parse_index(source) -> List[IndexNode]:
    """Main terms of the Index to Diseases and Injuries (XML file, file object, or CDC zip)."""
    p = Path(source) if isinstance(source, (str, Path)) else None
    if p is not None and p.suffix == ".zip":
        with zipfile.ZipFile(p) as z:
            name = next(n for n in z.namelist() if re.search(r"index-\d{4}\.xml$", n) and "eindex" not in n)
            source = io.BytesIO(z.read(name))
    root = ET.parse(source).getroot()
    return [_node(m) for letter in root.findall("letter") for m in letter.findall("mainTerm")]


def _clean(s: str) -> str:
    s = DROP.sub("", s)
    s = re.sub(r"\([^)]*\)", "", s)
    s = re.sub(r"[\[\]]", "", s)
    return re.sub(r"\s+", " ", s).strip(" ,-").lower()


def _alternatives(title: str) -> List[str]:
    """'atrial or auricular' -> ['atrial', 'auricular']; 'myocardium, myocardial' -> both."""
    parts = [re.sub(r"^or\s+", "", p.strip()) for p in re.split(r",\s*|\s+or\s+", title) if p.strip()]
    if len(parts) > 1 and len(parts[0].split()) > 1:
        # "Hanot's cirrhosis or disease" -> "Hanot's cirrhosis", "Hanot's disease"
        head = parts[0].split()[:-1]
        parts = [parts[0]] + [" ".join(head + [p]) if len(p.split()) == 1 else p for p in parts[1:]]
    return parts or [title]


def _forms(title: str, nemod: str) -> List[str]:
    """Each alternative of the modifier as written; with parentheses in the title kept as words
    ("urinary (tract)" -> "urinary tract"); and with a short nonessential modifier inlined."""
    out: List[str] = []
    for alt in _alternatives(title):
        inline = _clean(re.sub(r"[()]", "", alt)) if "(" in alt else None
        base = _clean(alt)
        for f in ([inline] if inline else []) + [base]:
            if f and f not in out:
                out.append(f)
    if out and nemod:
        for m in re.findall(r"\(([^)]*)\)", nemod):
            w = m.strip().lower()
            if w and len(w.split()) <= 2 and re.fullmatch(r"[a-z][a-z' -]*", w):
                out.append(f"{out[0]} {w}".strip())
                break
    return out


# Index main terms that are not conditions a note should be coded from automatically: identity
# words, and words whose Index sense is given only by a "(meaning ...)" modifier.
NOT_AUTOCODED = {"transgender",
                 # reasons for a visit: Z codes a coder chooses, not words to code from ("initial encounter")
                 "encounter", "admission", "examination", "observation", "follow-up", "visit", "care",
                 "aftercare", "screening", "test", "testing", "counseling", "problem", "complaint",
                 "consultation", "evaluation", "checkup", "check-up", "referral", "procedure"}


HEAD_NOUNS = {"syndrome", "disease", "disorder", "paralysis", "deficiency", "anomaly", "cyst", "tumor",
              "palsy", "sign", "test", "reaction", "fever", "infection"}


def _stem(a: str, b: str) -> bool:
    a, b = _clean(a), _clean(b)
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n >= 4


def _split_main(title: str) -> Tuple[str, List[str], List[str]]:
    """'Diabetes, diabetic' -> variants; 'Gout, chronic' -> head 'Gout' + modifier 'chronic';
    'Landry-Guillain-Barré, syndrome or paralysis' -> head with trailing nouns.
    Returns (title of the head with its word variants, leading modifiers, trailing nouns)."""
    parts = [p.strip() for p in title.split(",") if p.strip()]
    if not parts:
        return title, [], []
    head, variants, mods, tail = parts[0], [], [], []
    for p in parts[1:]:
        if " or " not in p and _stem(head, p):
            variants.append(p)
        elif all(w in HEAD_NOUNS for w in re.split(r"\s+or\s+", _clean(p))):
            tail.append(_clean(p))
        else:
            mods.append(p)
    return ", ".join([head] + variants), mods, tail


def _main_forms(n: IndexNode) -> List[str]:
    head, mods, tail = _split_main(n.title)
    forms = _forms(head, n.nemod)
    # nonessential modifiers may also precede the term: "Sinusitis (chronic)" -> "chronic sinusitis"
    if forms:
        for m in re.findall(r"\(([^)]*)\)", n.nemod)[:8]:
            w = m.strip().lower()
            if w and len(w.split()) == 1 and re.fullmatch(r"[a-z][a-z'-]*", w):
                f = f"{w} {forms[0]}"
                if f not in forms:
                    forms.append(f)
    if tail:
        nouns = [w for t in tail for w in re.split(r"\s+or\s+", t)]
        forms = [f"{forms[0]} {w}" for w in nouns] + forms
    return forms


# Anatomical nouns in Index modifiers and the adjectives notes use for them ("Steatosis, liver" ->
# "hepatic steatosis"; "Hyperplasia, prostate" -> "prostatic hyperplasia").
NOUN_ADJ = {"liver": "hepatic", "kidney": "renal", "lung": "pulmonary", "heart": "cardiac", "prostate": "prostatic",
            "stomach": "gastric", "colon": "colonic", "brain": "cerebral", "skin": "cutaneous", "bladder": "vesical",
            "thyroid": "thyroid", "spleen": "splenic", "pancreas": "pancreatic", "uterus": "uterine",
            "vagina": "vaginal", "breast": "mammary", "eye": "ocular", "ear": "aural", "nose": "nasal",
            "bone": "osseous", "muscle": "muscular", "nerve": "neural", "vein": "venous", "artery": "arterial"}
ADJ_NOUN = {a: n for n, a in NOUN_ADJ.items() if a != n}


def _key(path: str) -> str:
    """Normalised Index path for 'see' lookups: 'Dependence, drug NEC, nicotine' -> 'dependence, drug, nicotine'."""
    return ", ".join(_clean(p) for p in path.split(",") if _clean(p))


def _is_connective(title: str) -> bool:
    t = _clean(title)
    return t in CONNECTIVES or bool(re.match(r"^(with|without|due to|in|following|complicat|during|see)\b", t))


# ---------------------------------------------------------------------------- codes

def resolve_code(tab: Tabular, code: str) -> Tuple[Optional[Dict[str, object]], str]:
    """Index code -> lexicon map, or (None, reason)."""
    c = code.strip().rstrip("-").rstrip(".")
    if not c:
        return None, "empty"
    if not code.endswith("-") and tab.billable(c):
        return {"PRESENT_UNSPECIFIED": c}, "ok"
    if c not in tab.nodes:
        return None, "unknown"
    node = tab.nodes[c]
    if node.seventh:
        # a leaf that takes a 7th character: the coder adds it from the encounter type (rules SEV_*)
        if not node.children and not code.endswith("-"):
            return {"SEVENTH_UNSPECIFIED": c}, "seventh"
        return None, "needs_7th"
    # one level of children named by side
    sides: Dict[str, object] = {}
    for ch in node.children:
        if not tab.billable(ch):
            continue
        d = tab.desc(ch).lower()
        for word, key in SIDES.items():
            if re.search(rf"\b{word}\b", d) and f"PRESENT_{key}" not in sides:
                sides[f"PRESENT_{key}"] = ch
                break
    if "PRESENT_UNSPECIFIED" in sides and len(sides) >= 3:
        if "PRESENT_BILATERAL" not in sides and "PRESENT_RIGHT" in sides and "PRESENT_LEFT" in sides:
            # no bilateral code: assign both the right and the left code (Guideline I.B.13)
            sides["PRESENT_BILATERAL"] = [sides["PRESENT_RIGHT"], sides["PRESENT_LEFT"]]
        return sides, "laterality"
    return None, "incomplete"


# ---------------------------------------------------------------------------- building

@dataclass
class IndexLexicon:
    entries: Dict[str, Dict[str, object]]
    combinations: List[Tuple[str, str, str]]          # (main phrase, with-phrase, code)
    synonyms: Dict[str, str]                          # see-entry phrase -> target entry phrase
    stats: Counter

    def to_json(self) -> dict:
        return {"_comment": "Built from the ICD-10-CM Alphabetic Index and Tabular List (CDC/NCHS, public domain) "
                            "by yappu_fsm.ontology.index; verify before production use.",
                **{k: self.entries[k] for k in sorted(self.entries)}}


def build_lexicon(nodes: List[IndexNode], tab: Tabular, max_modifiers: int = 3, min_len: int = 4) -> IndexLexicon:
    entries: Dict[str, Dict[str, object]] = {}
    combos: List[Tuple[str, str, str]] = []
    paths: Dict[str, IndexNode] = {}
    stats: Counter = Counter()

    rank: Dict[str, int] = {}
    deferred: List[Tuple[str, str, int]] = []
    in_phrases: List[Tuple[str, str]] = []

    def add(phrase: str, code: str, depth: int, manif: Optional[str] = None):
        """Shallower paths win: a main term's own code beats a phrase built from modifiers. A
        bracketed manifestation code ("G30.9 [F02.80]") is added after the etiology code."""
        if len(phrase) < min_len:
            stats["too_short"] += 1
            return
        if phrase in entries and rank[phrase] <= depth:
            stats["duplicate"] += 1
            return
        m, why = resolve_code(tab, code)
        stats[why] += 1
        if m is not None and manif:
            mm, _ = resolve_code(tab, manif)
            if mm and isinstance(m.get("PRESENT_UNSPECIFIED"), str) and isinstance(mm.get("PRESENT_UNSPECIFIED"), str):
                m = {"PRESENT_UNSPECIFIED": [m["PRESENT_UNSPECIFIED"], mm["PRESENT_UNSPECIFIED"]]}
                stats["with_manifestation"] += 1
            else:
                m = None                       # an etiology code alone would lose the manifestation
                stats["manifestation_unresolved"] += 1
        if m is not None:
            entries[phrase], rank[phrase] = m, depth

    _add_one = add

    def add(phrase: str, code: str, depth: int, manif: Optional[str] = None):   # noqa: F811
        _add_one(phrase, code, depth, manif)
        spaced = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", phrase)        # "sickle-cell anemia" -> "sickle cell anemia"
        if spaced != phrase:
            _add_one(spaced, code, depth, manif)

    def variants(main: str, mods: List[str]) -> List[str]:
        """Other word orders a note may use, beyond 'reversed modifiers + term'. Exact-only
        entries, added one level deeper, so an Index phrase written that way always wins."""
        out = []
        if mods and " " not in mods[0]:
            # head-first: "Hepatitis, C, chronic" -> "chronic hepatitis c"; "Otitis, externa" -> "otitis externa";
            # "Varicose, vein" -> "varicose vein"
            out.append(" ".join(list(reversed(mods[1:])) + [main, mods[0]]))
        if len(mods) == 1 and mods[0] in NOUN_ADJ and NOUN_ADJ[mods[0]] != mods[0]:
            out.append(f"{NOUN_ADJ[mods[0]]} {main}")             # "Steatosis, liver" -> "hepatic steatosis"
        if mods and mods[0].endswith(" region"):
            out.append(" ".join(list(reversed(mods[1:])) + [mods[0][:-7], main]))   # "lumbar region" -> "lumbar"
        return out

    def walk(n: IndexNode, mains: List[str], mods: List[str], key: str, with_mode: Optional[List[str]],
             single_ok: bool = True):
        paths[_key(key)] = n
        if n.see and not n.code and with_mode is None and mods and len(mods) <= max_modifiers:
            # "Anemia, sickle-cell -> see Disease, sickle-cell": resolved once every path is known
            for main in mains[:2]:
                deferred.append((" ".join(list(reversed(mods)) + [main]).strip(), n.see, len(mods)))
                for v in variants(main, mods):
                    deferred.append((v, n.see, len(mods) + 1))
        if n.code and with_mode is None and len(mods) <= max_modifiers:
            for main in mains:
                phrase = " ".join(list(reversed(mods)) + [main]).strip()
                # a one-word phrase only from a one-word headword ("Diabetes, diabetic"), never
                # from a modifier path or a later alternative ("Hanot's cirrhosis or disease")
                if " " not in phrase and (mods or not single_ok):
                    stats["generic_word"] += 1
                    continue
                add(phrase, n.code, len(mods), n.manif)
                # other orders a note may use; exact-only entries, so unused forms cost nothing
                if len(mods) == 2:                       # "Deficiency, vitamin, D" -> "vitamin d deficiency"
                    add(" ".join(mods + [main]), n.code, len(mods) + 1, n.manif)
                if len(mods) >= 2:                       # trailing qualifier: "chronic kidney disease stage 3a"
                    add(" ".join(list(reversed(mods[:-1])) + [main, mods[-1]]), n.code, len(mods) + 1, n.manif)
                if len(mods) == 1 and " " not in mods[0]:
                    add(f"{main} of {mods[0]}", n.code, 2, n.manif)   # "Diverticulosis, colon" -> "... of colon"
                    add(f"{main} of the {mods[0]}", n.code, 2, n.manif)
                for v in variants(main, mods):
                    add(v, n.code, len(mods) + 1, n.manif)
        if n.code and with_mode is not None and with_mode:
            for main in mains[:1]:
                combos.append((main, " ".join(with_mode), n.code))
        for ch in n.children:
            k2 = f"{key}, {ch.title}"
            full = re.sub(r"\s+", " ", re.sub(r"[()]", "", f"{ch.title} {ch.nemod}")).strip().lower()
            if mods and mods[-1] == "acute" and re.match(r"(?:and (?:on )?|on )chronic\b", full):
                # "Failure, heart, systolic, acute, and (on) chronic I50.23": the combination code
                if ch.code:
                    rest = " ".join(list(reversed(mods[:-1])) + [mains[0]])
                    for form in ("acute on chronic", "acute and chronic"):
                        add(f"{form} {rest}", ch.code, len(mods), ch.manif)
                continue
            wm = re.match(r"^with\s+(.+)$", _clean(ch.title))
            if wm and with_mode is None and not mods:     # "Nausea, with vomiting" -> combination
                if ch.code:                               # ... and the phrase as written: "nausea with vomiting"
                    for main in mains[:2]:
                        add(f"{main} with {wm.group(1)}", ch.code, 1, ch.manif)
                walk(ch, mains, mods, k2, [wm.group(1)])
                continue
            if _is_connective(ch.title):
                conn = _clean(ch.title)
                if conn == "with" and with_mode is None and not mods:
                    for g in ch.children:                 # "Influenza, with, encephalopathy" as written
                        if g.code and not _is_connective(g.title):
                            for f in _forms(g.title, g.nemod)[:1]:
                                for main in mains[:2]:
                                    add(f"{main} with {f}", g.code, 1, g.manif)
                    walk(ch, mains, mods, k2, [])
                elif conn in ("in", "due to") and with_mode is None and len(mods) <= 1:
                    # "Dementia, in, Alzheimer's disease G30.9 [F02.80]" -> "dementia in alzheimer's disease"
                    paths[_key(k2)] = ch
                    for g in ch.children:
                        if _is_connective(g.title):
                            continue
                        for f in _forms(g.title, g.nemod)[:2]:
                            for main in mains[:2]:
                                head = " ".join(list(reversed(mods)) + [main])
                                if g.code:
                                    add(f"{head} {conn} {f}", g.code, len(mods) + 1, g.manif)
                                    in_phrases.append((f"{head} {conn} {f}", f))
                                elif g.see:                  # resolved once every path is known
                                    deferred.append((f"{head} {conn} {f}", g.see, len(mods) + 1))
                else:
                    paths[_key(k2)] = ch            # still reachable by "see", not a phrase
                continue
            if with_mode is not None:
                forms = _forms(ch.title, ch.nemod)
                if forms and len(with_mode) < 4:
                    walk(ch, mains, mods, k2, with_mode + [forms[0]])
                continue
            forms = _forms(ch.title, ch.nemod)

            for f in forms[:3]:
                walk(ch, mains, mods + [f], k2, None, single_ok)

    for m in nodes:
        mains = _main_forms(m)
        if _clean(m.title) == "history":            # handled as HISTORICAL_/FAMILY_ keys, not as phrases
            continue
        if not mains or _clean(m.title) in NOT_AUTOCODED or "meaning" in m.nemod.lower():
            stats["not_autocoded"] += 1
            continue
        head, lead, _ = _split_main(m.title)
        lead_mods = [f for p in lead for f in _forms(p, "")[:1]]
        # "see" targets name the main term by its first form: "Disease, diseased" is "Disease"
        key0 = ", ".join([_alternatives(head)[0]] + lead)
        paths[_key(m.title)] = m
        # "Tinnitus NOS" is a one-word headword: NOS/NEC are not words of the term
        walk(m, mains, lead_mods, key0, None, single_ok=len(_clean(_alternatives(head)[0]).split()) == 1)

    for phrase, see, depth in deferred:          # "Dementia, in, Alzheimer's disease -> see Disease, Alzheimer's"
        target = paths.get(_key(see))
        if target is not None and target.code:
            add(phrase, target.code, depth, target.manif)
        else:
            stats["see_unresolved"] += 1

    # see -> synonyms (only for single-level main terms with no code of their own)
    synonyms: Dict[str, str] = {}
    for m in nodes:
        if m.see and not m.code:
            target = paths.get(_key(m.see))
            phrase = _main_forms(m)[0] if _main_forms(m) else ""
            if target is not None and target.code and phrase and phrase not in entries:
                mm, why = resolve_code(tab, target.code)
                stats["see_" + why] += 1
                if mm is not None:
                    entries[phrase] = mm
                    synonyms[phrase] = m.see
            else:
                stats["see_unresolved"] += 1

    # "Anemia in chronic kidney disease D63.1": D63.1 says "Code first underlying chronic kidney
    # disease (N18.-)", and "chronic kidney disease" is itself an entry -> code both, etiology first
    from .tabular import refs as _refs
    for phrase, under in in_phrases:
        m, u = entries.get(phrase), entries.get(under)
        mc = m.get("PRESENT_UNSPECIFIED") if m else None
        uc = u.get("PRESENT_UNSPECIFIED") if u else None
        if not (isinstance(mc, str) and isinstance(uc, str)) or mc == uc or mc not in tab:
            continue
        for _, text in tab.notes(mc, "codeFirst"):
            if any(uc[:len(lo)] >= lo and uc[:len(hi)] <= hi for lo, hi in _refs(text)):
                entries[phrase] = {"PRESENT_UNSPECIFIED": [uc, mc]}
                stats["code_first_etiology"] += 1
                break

    # a billable Tabular code whose title is a plain term the Index does not list as written
    # ("Hypercalcemia, hypocalciuric, familial" is the only Index line; E83.52 is "Hypercalcemia")
    skip = re.compile(r"^(?:other|unspecified|personal|family|encounter|history|status|presence|absence|"
                      r"long term|underdosing|poisoning|adverse|contact|exposure)\b")
    for c, node in tab.nodes.items():
        d = tab.desc(c).strip().lower()
        if tab.billable(c) and not node.seventh and re.fullmatch(r"[a-z][a-z' -]+", d) and not skip.match(d):
            if d not in entries and len(d) >= min_len and _clean(d.split()[-1]) not in NOT_AUTOCODED:
                entries[d], rank[d] = {"PRESENT_UNSPECIFIED": c}, 99
                stats["tabular_title"] += 1

    # one-word "see" main terms as word synonyms ("Stone(s) -> see Calculus")
    word_syn: Dict[str, set] = {}
    for m in nodes:
        a, b = _clean(m.title), _key(m.see or "")
        if m.see and not m.code and a and b and " " not in a and " " not in b and "," not in b:
            word_syn.setdefault(_sing(a), set()).add(_sing(b))
            word_syn.setdefault(_sing(b), set()).add(_sing(a))
    by_sing: Dict[str, List[str]] = {}
    for k in entries:
        by_sing.setdefault(sing_key(k), []).append(k)

    def hist_phrases(path: List[str]) -> List[str]:
        main, mods = path[0], path[1:]
        out = [" ".join(list(reversed(mods)) + [main])] + variants(main, mods)
        if len(mods) == 1:
            out.append(f"{main} of {mods[0]}")
            if mods[0] in ADJ_NOUN:                                  # "calculi, renal" -> "kidney calculi"
                out.append(f"{ADJ_NOUN[mods[0]]} {main}")
        # Index: "Cancer (see also Neoplasm, by site, malignant)"
        out += [re.sub(r"\bmalignant neoplasm(?: of)?\b", "cancer", p) for p in out if "malignant neoplasm" in p]
        more = []
        for p in out:                                                # one word-synonym swap
            ws = [_sing(w) for w in p.split()]
            for i, w in enumerate(ws):
                for alt in word_syn.get(w, ()):
                    more.append(" ".join(ws[:i] + [alt] + ws[i + 1:]))
        return out + more

    def hist_walk(x: IndexNode, path: List[str], key: str):
        if _is_connective(x.title):
            return
        head, lead, _ = _split_main(x.title)
        forms = _forms(head, x.nemod)[:1]
        if not forms:
            return
        here = path + [forms[0]] + [_clean(m) for m in lead]
        if x.code:
            mm, _ = resolve_code(tab, x.code)
            if mm and "PRESENT_UNSPECIFIED" in mm:
                for p in hist_phrases(here):                 # every entry the history line names
                    for k in by_sing.get(sing_key(p), ()):
                        if key not in entries[k]:
                            entries[k][key] = mm["PRESENT_UNSPECIFIED"]
                            stats["history_" + key.split("_")[0].lower()] += 1
        for ch in x.children:
            hist_walk(ch, here, key)

    # history (personal / family) -> HISTORICAL_ / FAMILY_HISTORY_ keys on matching entries, at any
    # depth ("History, personal, embolism, pulmonary Z86.711" -> "pulmonary embolism")
    hist = next((m for m in nodes if m.title.lower().startswith("history")), None)
    if hist is not None:
        for grp in hist.children:
            t = _clean(grp.title)
            key = "FAMILY_HISTORY_UNSPECIFIED" if t.startswith("family") else \
                "HISTORICAL_UNSPECIFIED" if t.startswith("personal") else None
            if key is None:
                continue
            for x in grp.children:
                hist_walk(x, [], key)
    return IndexLexicon(entries, combos, synonyms, stats)


def merge(curated: Dict[str, dict], index_lex: Dict[str, dict]) -> Dict[str, dict]:
    """Curated entries win; Index entries fill the rest (and add history keys the curated entry lacks).

    Index phrases that are a side word plus an entry with a laterality map ("bilateral knee
    osteoarthritis") are dropped: the linker binds the side to the entry itself."""
    lateral = {k for d in (curated, index_lex) for k, v in d.items()
               if not k.startswith("_") and isinstance(v, dict) and any(x in v for x in ("PRESENT_LEFT", "PRESENT_RIGHT"))}
    side = re.compile(r"^(?:left|right|bilateral|unilateral|both)\s+(.+)$")
    out = {k: dict(v) for k, v in index_lex.items() if not k.startswith("_")
           and not (side.match(k) and side.match(k).group(1) in lateral)}
    for k, v in curated.items():
        if k.startswith("_"):
            continue
        base = out.get(k, {})
        out[k] = {**{kk: vv for kk, vv in base.items() if kk not in v and not kk.startswith("PRESENT")}, **v}
    return out


def combination_rules(combos: Iterable[Tuple[str, str, str]], lexicon: Dict[str, dict], tab: Tabular,
                      prefix: str = "IDX") -> List[str]:
    """Controlled-English suggestions for Index "with" combinations where both conditions are
    lexicon entries: the combination code replaces the main condition's default code. The other
    condition's code is kept and sequenced after the combination code when the Tabular asks for
    it (Use additional code / Code first); otherwise it is blocked too (Guideline I.B.9)."""
    out, seen = [], set()
    default = lambda e: (lexicon.get(e, {}).get("PRESENT_UNSPECIFIED") if isinstance(
        lexicon.get(e, {}).get("PRESENT_UNSPECIFIED"), str) else None)
    for main, other, code in combos:
        if main not in lexicon or other not in lexicon or (main, other) in seen:
            continue
        m, _ = resolve_code(tab, code)
        if not m or "PRESENT_UNSPECIFIED" not in m:
            continue
        k = m["PRESENT_UNSPECIFIED"]
        dm, do = default(main), default(other)
        if not dm or not do or k in (dm, do):
            continue
        seen.add((main, other))
        seq = {(a, b) for a, b, _ in tab.sequence_pairs([k, do])}
        parts = [f"the code {k} is assigned", f"the code {dm} is not assigned"]
        parts.append(f"the code {k} precedes the code {do}" if (k, do) in seq else f"the code {do} is not assigned")
        h = lambda e: e.replace(" ", "-")
        if not (re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", h(main)) and re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", h(other))):
            continue                                  # "chagas'" etc. cannot be written as a rule concept
        text = (f"If the patient has a {h(main)} and the patient has a {h(other)} then " + " and ".join(parts) + ".")
        from ..rules.ace import AceError, parse_rule
        try:
            parse_rule(text, "x", concepts=lexicon.keys())
        except AceError:
            continue
        out.append(f"{prefix}{len(out) + 1}: {text}")
    return out


def index_linker(curated: Dict[str, dict], index_lex: Dict[str, dict], **kw):
    """A ClinicalLinker over curated + Index entries; Index-only entries match exactly."""
    from ..clinical import ClinicalLinker
    merged = merge(curated, index_lex)
    exact = [k for k in merged if k not in {c.lower() for c in curated}]
    return ClinicalLinker(merged, exact_only=exact, **kw)


def save_lexicon(lex: IndexLexicon, path) -> None:
    """JSON(.gz): {"lexicon": {...}, "combinations": [[main, with, code], ...], "stats": {...}}."""
    import gzip
    d = {"lexicon": lex.to_json(), "combinations": lex.combinations, "synonyms": lex.synonyms, "stats": dict(lex.stats)}
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "wt", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, separators=(",", ":"))


def load_lexicon_file(path) -> IndexLexicon:
    import gzip
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8") as f:
        d = json.load(f)
    entries = {k: v for k, v in d["lexicon"].items() if not k.startswith("_")}
    return IndexLexicon(entries, [tuple(x) for x in d["combinations"]], d.get("synonyms", {}), Counter(d.get("stats", {})))


def default_index_path(year: int = 2027) -> Path:
    from .tabular import cache_dir
    return cache_dir() / f"icd10cm-index-lexicon-{year}.json.gz"


def load_default_index(year: int = 2027) -> Optional[IndexLexicon]:
    p = default_index_path(year)
    return load_lexicon_file(p) if p.exists() else None
