"""Build notebooks/yappu_fsm_colab_single_cell.ipynb: ONE self-contained code cell that
embeds the whole package (source, data, tests), writes it to disk, runs the tests and
every demo. Re-run this script after changing the package."""
import pathlib

import nbformat

ROOT = pathlib.Path(__file__).resolve().parents[1]
INCLUDE = ["pyproject.toml", "README.md", "LICENSE"] + \
    sorted(str(p.relative_to(ROOT)) for p in (ROOT / "yappu_fsm").rglob("*") if p.suffix in (".py", ".json", ".jsonl", ".ace")) + \
    sorted(str(p.relative_to(ROOT)) for p in (ROOT / "tests").glob("*.py"))

files = {rel: (ROOT / rel).read_text(encoding="utf-8") for rel in INCLUDE}
files_src = "FILES = {\n" + "".join(f"    {k!r}: {v!r},\n" for k, v in files.items()) + "}\n"

HEADER = r'''# ════════════════════════════════════════════════════════════════════════════
#  yappu-fsm · single-cell Colab runner  (Runtime ▸ Run all, or Shift+Enter)
#  Tamil prosody FSM · constrained decoding for HF models · ICD-10-CM (US) linker
#  Everything is embedded below: no upload, no git clone, no model download.
# ════════════════════════════════════════════════════════════════════════════
RUN_TESTS = True          # full pytest suite (~1 min on CPU)
RUN_SERVER_DEMO = True    # OpenAI-compatible /v1/chat/completions on localhost:8000
CODING_SETTING = "outpatient"   # or "inpatient"  (ICD-10-CM Official Guidelines IV.H vs II.H)
RUN_VISION = True         # monochrome YOLOX-Nano + BoT-SORT-style tracking + rule alerts on a sample video
FETCH_TABULAR = True      # download the full FY2027 ICD-10-CM Tabular List from CDC (~20 MB); else bundled subset
                          # (live laptop camera: run `yappu vision --source 0` on the laptop itself)
'''

BODY = r'''
import importlib, json, os, pathlib, subprocess, sys, threading, urllib.request

BASE = pathlib.Path("/content/yappu-fsm" if os.path.isdir("/content") else "yappu-fsm").resolve()
for rel, text in FILES.items():
    p = BASE / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
print(f"wrote {len(FILES)} files to {BASE}")

need = [m for m in ("torch", "transformers", "tokenizers", "pytest", "scipy", "cv2", "onnxruntime")
        if importlib.util.find_spec(m) is None]
need = ["opencv-python" if m == "cv2" else m for m in need]
if need:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))
for m in [m for m in sys.modules if m == "yappu_fsm" or m.startswith("yappu_fsm.")]:
    del sys.modules[m]   # pick up fresh code when the cell is re-run
if RUN_VISION:           # model + sample video first, so the vision tests can use the real model
    MODEL = pathlib.Path.home() / ".cache" / "yappu" / "yolox_nano.onnx"
    VIDEO = BASE / "vtest.avi"
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    for url, dst in [("https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx", MODEL),
                     ("https://raw.githubusercontent.com/opencv/opencv/master/samples/data/vtest.avi", VIDEO)]:
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)

def banner(t): print("\n" + "═" * 78 + f"\n  {t}\n" + "═" * 78)

# 1 ── tests ───────────────────────────────────────────────────────────────────
if RUN_TESTS:
    banner("1 · pytest")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=BASE,
                       capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(BASE)})
    print(r.stdout[-1500:] or r.stderr[-1500:])

# 2 ── prosody ─────────────────────────────────────────────────────────────────
from yappu_fsm import validate_nerisai_venba, split_display, encode_asai
banner("2 · Asai splitter and Nerisai Venba validator")
for w in ["கூடினால்", "இலக்கணம்", "கொக்கு", "தவழ்ந்திட"]:
    print(f"  {w:<12} {split_display(w):<14} {encode_asai(w)}")
POEM = """அடக்க முடையா ரறிவிலரென் றெண்ணிக்
கடக்கக் கருதவும் வேண்டா - மடைத்தலையில்
ஓடுமீ னோட உறுமீன் வருமளவும்
வாடி யிருக்குமாம் கொக்கு."""
print("\n".join(validate_nerisai_venba(POEM).lines()))

# 3 ── clinical linker + MCC ──────────────────────────────────────────────────
from yappu_fsm import data_path
from yappu_fsm.clinical import ClinicalLinker, load_lexicon, evaluate
banner(f"3 · ICD-10-CM linker ({CODING_SETTING})")
LEX = load_lexicon(data_path("icd10cm_example_lexicon.json"))
linker = ClinicalLinker(LEX, setting=CODING_SETTING)
NOTE = ("Pt has lt knee osteoarthritus and mild NPDR OD. Denies SOB, but has uncontrolled HTN. "
        "Probable CAP. Father had colon cancer. History of CVA.")
print("note:", NOTE)
for f in linker.process(NOTE):
    print(f"  {f.raw_mention:<28} → {f.entity:<42} {f.assertion:<15} {f.laterality:<11} "
          f"{','.join(f.codes) or '-':<10} {f.status}")
ev = evaluate(ClinicalLinker(LEX), data_path("gold_assertions.jsonl"))
print({k: v for k, v in ev.items() if k != "errors"})

# 3b ── controlled-English coding rules -> Datalog ─────────────────────────────
banner("3b · ICD-10-CM rules in controlled English, compiled to Datalog")
from yappu_fsm.rules import RuleCoder
coder = RuleCoder(ClinicalLinker(LEX), data_path("icd10cm_rules.ace"))
for r in coder.rules[:2]:
    print(f"{r.rid}: {r.paraphrase()}")
res = coder.code("Pt with T2DM and CKD. Also HTN. Probable CAP. Cough for three days.", CODING_SETTING)
print(res.report())

# 3c ── plain English guidelines -> controlled-English rules ──────────────────
banner("3c · English guidelines → controlled-English rules (validate, paraphrase, accept)")
from yappu_fsm.rules.translate import AceGrammar, evaluate_translator, known_codes, make_translator
_rules_text = open(data_path("icd10cm_rules.ace"), encoding="utf-8").read()
_g = AceGrammar(LEX, known_codes(LEX, _rules_text))
print("after 'If the patient has a' →", ", ".join(_g.next_words("If the patient has a".split())[:6]), "...")
# Set LLM_BASE_URL / LLM_MODEL (any OpenAI-compatible /v1/chat/completions server) to add the chat
# backend after the offline patterns; without them only the patterns run.
_llm_url, _llm_model = os.environ.get("LLM_BASE_URL"), os.environ.get("LLM_MODEL")
_tr = make_translator(LEX, "auto" if _llm_url and _llm_model else "pattern", _llm_url, _llm_model,
                      os.environ.get("LLM_API_KEY", "unused"), _rules_text)
for _s in ["Hypertension with CKD: use I12.9 instead of I10.", "Do not code fever if pneumonia is diagnosed.",
           "Query the physician when documentation is unclear."]:
    _c = _tr.translate(_s)
    print(f"  {_s}\n    {_c.status}: {_c.paraphrase or _c.reason or _c.errors}")
for _f in ("gold_guidelines.jsonl", "gold_guidelines_heldout.jsonl", "gold_guidelines_wild.jsonl",
           "gold_guidelines_official.jsonl"):
    _r = evaluate_translator(_tr, data_path(_f), LEX)
    print(f"  {_f:32s} parse={_r['parse_rate']:.2f} precision={_r['precision']:.2f} "
          f"equivalence={_r['equivalence']:.2f} decision MCC={_r['decision_mcc']:.2f} "
          f"flagged={_r['flagged']:.2f} auto precision={_r['auto_precision']:.2f}")

# 3d ── ICD-10-CM Tabular List as an ontology ─────────────────────────────────
banner("3d · ICD-10-CM Tabular List: Excludes1 conflicts and Code-first sequencing")
from yappu_fsm.ontology import check_lexicon, load_default
from yappu_fsm.ontology.tabular import fetch, default_path
if FETCH_TABULAR and not default_path().exists():
    try:
        print("fetched", fetch())
    except Exception as exc:                      # offline: the bundled subset is used
        print("fetch failed, using the bundled subset:", exc)
_tab = load_default()
print(f"FY{_tab.year} Tabular: {len(_tab.nodes)} nodes;", "lexicon OK" if not check_lexicon(_tab, LEX) else check_lexicon(_tab, LEX))
print(_tab.show("E11.3291").splitlines()[0])
_oc = RuleCoder(ClinicalLinker(LEX), data_path("icd10cm_rules.ace"), ontology=_tab)
for _n in ["T1DM and T2DM both listed. Mild NPDR OD.", "Septic shock. Sepsis. Long term insulin use. T2DM."]:
    _r = _oc.code(_n)
    print(f"  {_n}\n    codes {_r.codes}  conflicts {[(a, b) for a, b, _ in _r.conflicts]}")

# 3e ── lexicon from the Alphabetic Index; first-listed, 7th characters, relatedness ──
banner("3e · Alphabetic Index lexicon · first-listed · 7th characters · 'due to'")
from yappu_fsm.ontology.index import combination_rules, index_linker, load_default_index, merge
from yappu_fsm.clinical.metrics import evaluate_codes
_idx = load_default_index()
if _idx is None:
    print("Index lexicon not built (set FETCH_TABULAR = True to download it from CDC)")
else:
    _IL = index_linker(LEX, _idx.entries)
    print(f"{len(_idx.entries):,} Index phrases; e.g.", [(f.entity, f.codes) for f in _IL.process("Kidney stone. Acute cystitis.")])
    for _g in ("gold_codes_index.jsonl", "gold_codes_index_heldout.jsonl", "gold_codes_index_heldout2.jsonl",
              "gold_codes_index_heldout3.jsonl"):
        for _name, _lk in (("curated", ClinicalLinker(LEX)), ("curated + Index", _IL)):
            _r = evaluate_codes(lambda n: ClinicalLinker.allowed_codes(_lk.process(n)), data_path(_g))
            print(f"  {_g:32s} {_name:16s} F1={_r['f1']:.2f} MCC={_r['mcc']:.2f}")
# coder review: export suggestions for a coder, then score the coder's decisions
from yappu_fsm import review as _rv
import csv as _csv, tempfile as _tf
_d = pathlib.Path(_tf.mkdtemp())
(_d / "notes.txt").write_text("T2DM and CKD. HTN.\n\nCough. Fever.\n\nSeen 03/14/2026 by Dr. Smith. Gout.\n")
_rows = _rv.export(_rv.read_notes(_d / "notes.txt"), RuleCoder(ClinicalLinker(LEX), data_path("icd10cm_rules.ace"), ontology=_tab),
                   _d / "review.csv", ontology=_tab)
print("review sheet:", [(r["suggested_codes"], r["phi_warnings"]) for r in _rows])
_rows = list(_csv.DictReader(open(_d / "review.csv")))
_rows[0]["coder_codes"], _rows[1]["coder_codes"] = "=", "-R50.9"          # a coder's decisions
with open(_d / "review.csv", "w", newline="") as _f:
    _w = _csv.DictWriter(_f, fieldnames=_rows[0].keys()); _w.writeheader(); _w.writerows(_rows)
print("score vs coder:", {k: v for k, v in _rv.score(_d / "review.csv").items() if k in ("reviewed", "precision", "recall", "mcc")})
_fc = RuleCoder(ClinicalLinker(LEX), data_path("icd10cm_rules.ace"), ontology=_tab)
for _n in ["HTN and CKD.", "HTN. CKD not related to hypertension.", "Severe sepsis. Sepsis.",
           "Rt femoral neck fracture, initial encounter.", "Femoral neck fracture."]:
    _r = _fc.code(_n)
    print(f"  {_n:46s} -> {_r.codes}" + (f"  incomplete {_r.incomplete}" if _r.incomplete else ""))

# 4 ── constrained decoding through model.generate() ──────────────────────────
banner("4 · Constrained decoding (random tiny GPT-2: validity comes from the processor)")
from yappu_fsm.demo import run_demo
run_demo(seed=0)

# 5 ── OpenAI-compatible endpoint ─────────────────────────────────────────────
if RUN_SERVER_DEMO:
    banner("5 · OpenAI-compatible /v1/chat/completions")
    from yappu_fsm.server import serve
    try:
        srv = serve(port=8000)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    except OSError:
        print("port 8000 already serving (cell re-run) – reusing it")
    body = {"model": "yappu-icd-linker", "setting": CODING_SETTING,
            "messages": [{"role": "user", "content": "Probable pneumonia. Rt CTS. Family history of HTN."}]}
    req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    resp = json.loads(urllib.request.urlopen(req).read())
    print(json.dumps(json.loads(resp["choices"][0]["message"]["content"])["allowed_codes"]))
# 6 ── vision ─────────────────────────────────────────────────────────────────
if RUN_VISION:
    banner("6 · Monochrome YOLOX-Nano → BoT-SORT-style tracker → rule alerts with proofs")
    from yappu_fsm.vision.pipeline import run
    events = run(str(VIDEO), str(MODEL), ["restricted=0,0,0.4,1"], show=False, max_frames=200,
                 save=str(BASE / "vision_out.mp4"), quiet=True)
    for e in events:
        print(f"[{e.t:6.1f}s] {e.kind:<7} {e.event:<15} {'track #' + e.subject if e.subject != 'scene' else 'scene'}")
    raised = next((e for e in events if e.kind == "raised"), None)
    if raised:
        print("proof of the first alert:\n  " + "\n  ".join(raised.proof))
    try:   # show a few annotated monochrome frames inline
        import cv2
        from IPython.display import Image as _Img, display as _display
        cap = cv2.VideoCapture(str(BASE / "vision_out.mp4"))
        for k in (40, 100, 160):
            cap.set(cv2.CAP_PROP_POS_FRAMES, k)
            ok, fr = cap.read()
            if ok:
                _display(_Img(data=cv2.imencode(".jpg", cv2.resize(fr, (576, 432)))[1].tobytes()))
    except Exception as exc:
        print("inline preview skipped:", exc)
    print("annotated video:", BASE / "vision_out.mp4")

print("\ndone ✓")
'''

nb = nbformat.v4.new_notebook()
nb.cells = [nbformat.v4.new_code_cell(HEADER + "\n" + files_src + BODY)]
nb.metadata = {"colab": {"provenance": [], "name": "yappu_fsm_colab_single_cell.ipynb"},
               "kernelspec": {"name": "python3", "display_name": "Python 3"},
               "language_info": {"name": "python"}}
out = ROOT / "notebooks" / "yappu_fsm_colab_single_cell.ipynb"
out.parent.mkdir(exist_ok=True)
nbformat.write(nb, out)
nbformat.validate(nbformat.read(out, as_version=4))
print(f"{out} · {len(files)} files embedded · {out.stat().st_size // 1024} KB")
