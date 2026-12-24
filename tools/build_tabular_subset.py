"""Write yappu_fsm/data/tabular_subset_<year>.json: the FY Tabular List restricted to the codes
the demo can produce or mention (lexicon, rules, gold sets) plus their ancestors and groups.

    python tools/build_tabular_subset.py [path/to/icd10cm-tabular.xml | table-and-index.zip | cache.json.gz]

Without an argument the full cache from `yappu ontology fetch` is used. The data is the CDC/NCHS
ICD-10-CM Tabular List (public domain)."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from yappu_fsm.ontology.tabular import DEFAULT_YEAR, Tabular, default_path  # noqa: E402

CODE = re.compile(r"\b[A-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?\b")


# codes the tests use beyond the data files (manifestation, Code also, Excludes2, acute/chronic)
EXTRA = ["F02.80", "G30.9", "D63.0", "C18.9", "I16.0", "J01.90", "J32.9", "J20.9", "J42", "I50.21", "I50.22",
         "I50.23", "F10.10", "F10.20"]


def universe():
    data = ROOT / "yappu_fsm" / "data"
    lex = json.loads((data / "icd10cm_example_lexicon.json").read_text(encoding="utf-8"))
    codes = {c for k, v in lex.items() if not k.startswith("_") for x in v.values() for c in ([x] if isinstance(x, str) else x)}
    for f in list(data.glob("*.ace")) + list(data.glob("gold_guidelines*.jsonl")) + list(data.glob("gold_*.jsonl")):
        codes |= set(CODE.findall(f.read_text(encoding="utf-8")))
    return codes | set(EXTRA)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else default_path()
    tab = Tabular.load(src)
    u = {c for c in universe() if c in tab}
    sub = tab.subset(u)
    out = ROOT / "yappu_fsm" / "data" / f"tabular_subset_{tab.year or DEFAULT_YEAR}.json"
    sub.save(out)
    print(f"{out.name}: {len(sub.nodes)} nodes for {len(u)} codes, {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
