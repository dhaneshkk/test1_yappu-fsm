# yappu-fsm

Tamil prosody (**Yappu Ilakkanam**, யாப்பிலக்கணம்) as finite-state machines, constrained
decoding for Hugging Face LLMs, and a rule-based clinical entity linker for ICD-10 coding.

This repository consolidates and corrects all the code from the "Tamil Prosody → FSM →
constrained decoding → clinical ICD-10 coding" exploration into one tested package.

| Module | What it does |
|---|---|
| `yappu_fsm.tamil` | Graphemes, Kuril/Nedil/Otru classes, Asai encoding (`1` = Ner, `0` = Nirai), Ethukai and Monai keys |
| `yappu_fsm.prosody` | Seer table, Thalai naming, full **Nerisai Venba validator** (15 feet, Vendalai, Eetrucheer incl. Kaasu/Pirappu, Oru/Iru Vikarpam Ethukai) |
| `yappu_fsm.lexicon` | Annotated word lexicon with dead-end-free lookahead |
| `yappu_fsm.decoding` | Byte-trie state machines + `VenbaLogitsProcessor` and `ICD10LogitsProcessor` for `model.generate()` |
| `yappu_fsm.clinical` | Abbreviations, clause walls, NegEx-style assertion, closest-token laterality, phonetic/fuzzy matching, ICD-10 lookup, MCC evaluation |
| `yappu_fsm.rules` | ICD-10-CM coding rules in ACE-style controlled English, compiled to stratified Datalog, with proof traces |
| `yappu_fsm.vision` | Monochrome YOLOX-Nano (onnxruntime), BoT-SORT-style tracker, time-window event rules → Datalog alerts with proofs |
| `yappu_fsm.server` | OpenAI-compatible `/v1/chat/completions` endpoint (stdlib only) |
| `yappu_fsm.cli` | `yappu asai | validate | code [--rules] | rules | eval | serve | vision | demo-decode` |

## Install

```bash
pip install -e ".[dev]"          # core: pure Python, no dependencies
pip install -e ".[hf,dev]"       # + torch / transformers for constrained decoding
pip install -e ".[asp,dev]"      # + clingo for the ASP rule backend
pytest -q                        # 320 tests; HF / ASP tests auto-skip without torch / clingo
```

Colab: `notebooks/yappu_fsm_colab_single_cell.ipynb` is one self-contained cell. It embeds the
whole package, so nothing needs uploading; run it to get the tests and every demo.
`docs/tutorial.html` is a progressive, interactive tutorial with comics.

## Prosody

```bash
$ yappu asai கூடினால் இலக்கணம் கொக்கு
கூடினால்    கூ/டினால்    10   Koovilam    Vilacheer   ethukai=N:ட monai=C:க:U
இலக்கணம்    இலக்/கணம்    00   Karuvilam   Vilacheer   ethukai=K:ல monai=V:I
கொக்கு      கொக்/கு      11   Thema       Maacheer    ethukai=K:க monai=C:க:U   (Kaasu as final foot)

$ yappu validate "அடக்க முடையா ரறிவிலரென் றெண்ணிக் ... வாடி யிருக்குமாம் கொக்கு."
...
Verdict: VALID Nerisai Venba (Iru Vikarpam)
```

```python
from yappu_fsm import validate_nerisai_venba
rep = validate_nerisai_venba(poem_text)      # or a list of 15 words
print("\n".join(rep.lines()))
```

Ethukai uses the traditional rule by default: the 2nd letters share a consonant and the
1st letters agree in length. `strict_ethukai=True` requires the exact same 2nd letter.

## Constrained decoding (Hugging Face)

LLM tokens are sub-word pieces, often partial UTF-8 bytes for Tamil, so the Asai of a single
token is meaningless. Both processors map every vocabulary token to its raw bytes
(byte-level BPE and SentencePiece are both handled) and walk a byte trie of allowed whole
words or codes. A token is unmasked only if the text stays on a completable path. Allowed
sets are cached per decoder state.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList
from yappu_fsm import VenbaLexicon, format_venba
from yappu_fsm.decoding import VenbaDecoder, VenbaLogitsProcessor

tok = AutoTokenizer.from_pretrained("your/causal-lm")
model = AutoModelForCausalLM.from_pretrained("your/causal-lm")
lexicon = VenbaLexicon(my_tamil_word_list)          # bigger lexicon -> better poems
proc = VenbaLogitsProcessor(tok, VenbaDecoder(lexicon, monai_boost=3.0))

ids = tok("வெண்பா:", return_tensors="pt")
out = model.generate(**ids, max_new_tokens=400, do_sample=True,
                     logits_processor=LogitsProcessorList([proc]), eos_token_id=tok.eos_token_id)
state = proc.state_for(out[0, ids["input_ids"].shape[1]:].tolist())
print(format_venba(proc.decoder.finished_words(state)))
```

Hard constraints are applied as `-inf` masks: Vendalai, no Kanicheer or 4-asai feet, Ethukai
at feet 4, 7 and 12, and a valid Eetrucheer. Monai is a soft boost, ×1.5 at the 3rd foot
(Pozhippu Monai). The lexicon precomputes which words keep a full poem reachable, so
generation never dead-ends.

ICD-10: put a marker at the end of the prompt and only allowed codes can follow:

```python
from yappu_fsm.decoding import ICD10LogitsProcessor, parse_codes
allowed = linker.allowed_codes(linker.process(note))   # codes from the rule-based linker
proc = ICD10LogitsProcessor(tok, allowed)               # "CODES: X; Y" then newline / EOS
```

`yappu demo-decode` runs both processors offline. It trains a byte-level BPE tokenizer on the
lexicon and uses a **randomly initialised** tiny GPT-2, which shows that validity comes from
the processor, not the model.

**What is guaranteed.** Every completed generation is in the allowed language. For Venba,
`validate_nerisai_venba` returns VALID. For ICD-10, every code is in the allowed set and none
repeats. The test suite checks this by property tests over random decoder paths and through
`model.generate()`. The processors do **not** guarantee that a code is clinically correct,
only that it came from the allowed set.

## Clinical linker

```bash
$ yappu code "Pt has lt knee osteoarthritus and mild NPDR OD. Denies SOB, but has uncontrolled HTN. R/O CAP."
knee osteoarthritus  -> knee osteoarthritis                        PHONETIC_FUZZY PRESENT   LEFT        M17.12   CODE
mild nonproliferative diabetic retinopathy -> (same)               EXACT          PRESENT   RIGHT       E11.3291 CODE
shortness of breath  -> shortness of breath                        EXACT          NEGATED   UNSPECIFIED -        DO_NOT_CODE
hypertension         -> hypertension                               EXACT          PRESENT   UNSPECIFIED I10      CODE
pneumonia            -> pneumonia                                  EXACT          UNCERTAIN UNSPECIFIED -        DO_NOT_CODE
allowed codes: M17.12, E11.3291, I10
```

* **Assertion (NegEx + ConText):**
  * Pre-triggers ("denies", "no", "without", "ruled out", "absence of", "no history of", …)
    scan forward, and post-triggers ("was ruled out", "not demonstrated", "never developed",
    "absent", "cannot be ruled out", "unlikely", "resolved") scan backward. Both reach at most 6
    tokens and stop at CONJ terminators ("aside from", "secondary to", "due to", "except", …).
  * Pseudo-triggers ("no change", "gram negative", "not ruled out") cannot open a negation.
  * Uncertain covers the outpatient terms in Section IV.H ("probable", "suspected", "questionable",
    "rule out", "consistent with", "compatible with", "working diagnosis") plus "concerning for",
    "ruling out", "versus", "pending confirmation" and post-triggers "likely" / "not yet confirmed".
  * A negation that attaches to a feature of the diagnosis keeps the diagnosis PRESENT:
    "no COPD exacerbations", "denies asthma attacks" ("No COPD." is still NEGATED).
  * "History of present illness" is a section header, not a history statement.
  * ConText adds HISTORICAL, FAMILY_HISTORY and HYPOTHETICAL ("return if", "if the patient
    develops", "watch for").
  * Clause walls (`.`, `;`, `but`, `however`, …) split the note first; decimals like `7.5` do not.
* **Laterality:** closest-token binding within 4 tokens, with each modifier used once.
  Bilateral hip pain maps to both side codes, because no single bilateral code exists.
* **Fuzzy matching:** compared word by word. A word matches exactly, or, if it is at least 5
  letters, by phonetic skeleton or edit similarity ≥ 0.84. So "osteoarthritus" and "pnemonia"
  match, but "hip rain" does not match "hip pain".
* **Abbreviations:** ambiguous ones (CAP, OD, OS, OU, MI) are case-sensitive, so "knee cap"
  is not pneumonia.

Synonyms and word forms (`ClinicalLinker.SYNONYMS`) are mapped to lexicon terms after the
abbreviations, following the Alphabetic Index "see" entries where there is one (`yappu ontology synonyms`
lists Tabular inclusion terms as further candidates): type 2
diabetic → type 2 diabetes, heart attack → myocardial infarction, former smoker → history of
nicotine dependence, smoker → nicotine dependence (non-smoker is left alone), AIDS → HIV
disease, ESRD, COVID-19, EVALI.

### Evaluation (MCC)

```bash
$ yappu eval
n_pairs              31
assertion_mcc        0.957
laterality_mcc       1.0
codable_mcc          0.9305
```

NegEx alignment, measured on `data/gold_negex_heldout.jsonl` (12 notes written after the
rules were tuned on `gold_negex.jsonl`, scored once before any further change):

| | assertion MCC | codable MCC |
|---|---|---|
| previous linker | 0.619 | 0.539 |
| NegEx/ConText linker | 0.861 | 0.811 |

The two misses that run exposed ("cannot be ruled out" after the term; "which" wrongly used
as a terminator) were then fixed, so that set is now a regression test, not a held-out one.
The next honest measurement needs real notes.

`data/gold_assertions.jsonl` is a **small synthetic smoke-test set** of 20 notes written for
regression testing, not a clinical validation. Missed and spurious entities count as their
own classes, so recall errors lower the MCC. The remaining error ("chest pain is unlikely
to be cardiac" → UNCERTAIN) is kept as a known limitation of rule-based scope.

### ICD-10-CM (US) coding rules

The linker targets **ICD-10-CM** and follows the *ICD-10-CM Official Guidelines for Coding
and Reporting* for uncertain diagnoses:

| Setting | Guideline | "Probable / suspected / rule out X" |
|---|---|---|
| `outpatient` (default) | Section IV.H | not coded (`DO_NOT_CODE`); code documented signs and symptoms instead |
| `inpatient` | Section II.H / III.C | coded as if established (assertion stays `UNCERTAIN` for audit) |

Negated findings are never coded. History maps to Z86/Z87 personal-history codes and family
history to Z80–Z84 where the lexicon provides them.

```bash
yappu code "Probable pneumonia, start antibiotics."                      # DO_NOT_CODE
yappu code "Probable pneumonia, start antibiotics." --setting inpatient  # J18.9
```

`data/icd10cm_example_lexicon.json` holds 32 common conditions (diabetes, hypertension, AF,
heart failure, CKD, COPD, asthma, pneumonia, OA, joint pain with laterality, carpal tunnel,
history and family-history codes, and more). It is a demo subset. Extend it in the same
format (`{"entity": {"ASSERTION_LATERALITY": code | [codes]}}`) and verify codes against the
current CMS release. All output is decision support for a certified coder.

## Coding rules in controlled English → Datalog

Conventions that relate facts to each other (combination codes, "code first / use additional",
Excludes1, symptoms integral to a diagnosis, setting-dependent guidelines) are written as
ACE-style sentences in `data/icd10cm_rules.ace`:

```text
DM_CKD:  If the patient has a type-2-diabetes and the patient has a chronic-kidney-disease
         then the code E11.22 is assigned and the code E11.22 precedes the code N18.9.
HTN_CKD: If the patient has a hypertension and the patient has a chronic-kidney-disease
         then the code I12.9 is assigned and the code I10 is not assigned and the code I12.9 precedes the code N18.9.
EXCL_E10_E11: If the code E10.9 is assigned and the code E11.9 is assigned then the codes E10.9 and E11.9 conflict.
INPT_UNCERTAIN: If the encounter is an inpatient-encounter and the patient has an uncertain diagnosis X
         then the candidate code of X is assigned.
```

```bash
yappu rules             # parse, show the deterministic paraphrase of every rule
yappu rules --datalog   # the compiled program, ready to load into another Datalog engine
yappu code "Pt with T2DM and CKD. Also HTN." --rules     # E11.22, I12.9, N18.9 with proofs
```

How it works:

1. The linker turns the note into facts: `has(patient, type-2-diabetes)`, `uncertain(patient, pneumonia)`,
   `side(...)`, `candidate(patient, concept, code)`, `code(patient, code)` and `setting(patient, inpatient)`.
2. Rules are parsed **once** by `yappu_fsm.rules.ace`. Content words must be lexicon concepts,
   anything outside the grammar is rejected with the exact word position, and each rule gets a
   bracketed paraphrase for review. Each rule compiles to Horn clauses.
3. `yappu_fsm.rules.datalog` evaluates the program: semi-naive, with stratified negation
   (`final(P, C) :- code(P, C), not blocked(P, C).`). Unsafe or unstratifiable rule sets are
   rejected at load time, so evaluation always terminates.
4. The result holds the final codes (sequenced by `precedes`), blocked codes, Excludes1
   conflicts for coder review, and a proof tree per code that cites the rule sentence.

**Sequencing.** Each final code starts at a default position. A code the linker produced keeps
its finding's place. A rule-derived code takes the place of the code it replaced (E11.22 where
E11.9 was, I12.9 where I10 was); otherwise it sits at the earliest finding its proof mentions.
`precedes` facts are then applied as a stable topological order. House sequencing policy is
itself written as rules, using code variables and code kinds (diagnosis, symptom R, factor Z,
external cause V–Y):

```text
SEQ_DX_SYMPTOM: If a code C is assigned and the code C is a symptom code and a code D is assigned
                and the code D is a diagnosis code then the code D precedes the code C.
```

`"Pt with T2DM and CKD. Also HTN. Probable CAP. Cough for three days."` → `E11.22, I12.9, N18.9, R05.9`.
This is a default order for review; principal-diagnosis selection (Section II) is not modelled.

### From plain English guidelines (`yappu ace`)

`yappu ace` turns plain-English coding guidelines into rules of the language above. It follows
the Attempto loop: rewrite, check with the parser, paraphrase back, and let a person confirm.

```bash
yappu ace translate "Hypertension with CKD: use I12.9 instead of I10."
#   rule:       If the patient has a hypertension and the patient has a chronic-kidney-disease
#               then the code I12.9 is assigned and the code I10 is not assigned.
#   paraphrase: IF { the patient has hypertension } AND { ... } THEN { code I12.9 is assigned } AND { code I10 is blocked }

yappu ace translate --file guidelines.txt --out my_rules.ace        # review: accept / edit / skip
yappu ace translate --file guidelines.txt --backend auto \
    --base-url http://localhost:8001/v1 --model qwen2.5-7b-instruct  # patterns first, then the LLM
yappu ace suggest "If the patient has a"                             # predictive editor: legal next words
yappu ace eval                                                       # gold sets, see below
```

How it works (`yappu_fsm/rules/translate.py`):

* **Normalise.** Abbreviations are expanded with the linker's list. Lexicon concepts and
  ICD-10-CM codes are found and passed to the model as hints.
* **Backends.** `pattern` is offline and handles common phrasings: combination codes,
  "instead of", "do not code X when Y", integral symptoms, Excludes1, sequencing, history,
  family history, and the inpatient uncertain-diagnosis rule. It declines everything else.
  `chat` calls any OpenAI-compatible `/v1/chat/completions` server with the grammar, the
  concept list and few-shot examples. `auto` tries the patterns, then the chat model.
* **Repair loop.** Every reply is parsed and compiled. If it fails, the parser's message
  (`expected ... at word 7, found ...`) goes back to the model, up to `--attempts` times.
  The model may answer `DECLINE <reason>` for guidelines that are not rules ("query the
  physician"); declining is treated as a correct outcome.
* **Grammar automaton.** `AceGrammar` is a word-level automaton of the same language. It drives
  `yappu ace suggest` and `AceLogitsProcessor`, which constrains a local Hugging Face model
  (`HFBackend`) so it can only emit words the grammar allows, lexicon concepts, and known codes.
  A property test runs random walks through the automaton and checks that every completed
  sentence parses and compiles, including stratification. Under the mask a model cannot
  decline, so use a chat backend when declining matters.
* **Grounding check.** Every code in a valid rule must be written in the guideline or be a
  lexicon code of a concept the linker found there, and every concept must have been found.
  The reverse also holds: a code the guideline mentions but the rule leaves out is flagged
  (a dropped clause, such as "... and N18.9 follows it"). This catches invented codes and
  concepts. It cannot catch a wrong relation between grounded parts.
* **Voting** (`--samples 5 --temperature 0.7`). The translate-and-repair loop runs several
  times and the answers vote. Answers are compared by their compiled Datalog, so two wordings
  of the same rule agree, and a DECLINE also counts as a vote. On a tie, declining wins.
  Below `--min-agreement` (default 0.75) the rule is flagged.
* **Flags and `--yes`.** Flagged rules are shown with their reasons. `--yes` never accepts
  them; you have to review them interactively.
* **Output.** Accepted rules get fresh ids (`G1`, `G2`, ...) and a `# from:` comment with the
  English source. They are appended to the `.ace` file only after the whole file re-parses and
  compiles.

Gold sets in `yappu_fsm/data/` (`{"english": ..., "ace": <rule> | null}`). A row counts as correct
when the output compiles to the same Datalog clauses as the gold rule.

| set (pattern backend) | n | parse | precision | equivalence | decision MCC |
|---|---|---|---|---|---|
| `gold_guidelines.jsonl` (dev) | 25 | 1.00 | 1.00 | 1.00 | 1.00 |
| `gold_guidelines_heldout.jsonl` | 16 | 1.00 | 1.00 | 1.00 | 1.00 |
| `gold_guidelines_wild.jsonl` (varied phrasing, not tuned) | 12 | 1.00 | 0.75 | 0.33 | 0.41 |
| `gold_guidelines_official.jsonl` (FY2027 Official Guidelines) | 108 | 1.00 | 0.53 | 0.38 | 0.55 |

**Official set.** It has 108 statements from the ICD-10-CM Official Guidelines for Coding and
Reporting, FY2027 (CDC/NCHS, public domain), covering sections I.A, I.B, I.C.1–I.C.21, II, III
and IV. Each statement is a short paraphrase with its section number. Every row is labelled by
hand as either a gold rule or the reason no rule can be written yet:

| label | n | meaning |
|---|---|---|
| `rule` | 21 | expressible now (instantiated on the demo lexicon's codes) |
| `needs_ontology` | 27 | needs the Tabular List: code families, Excludes1/2, code first / use additional code, "routinely associated" |
| `needs_language` | 28 | needs constructs the language lacks: principal diagnosis, 7th characters and sequela, time windows, relatedness, age |
| `needs_lexicon` | 12 | needs concepts the demo lexicon lacks (Zika, MRSA, osteoporosis, ...) |
| `not_a_rule` | 20 | process or documentation advice ("query the provider", "begin in the Index") |

`yappu ace eval -v` prints the same breakdown for any backend. On the official set, the
patterns wrote 15 rules. 8 match the gold rule; 7 are wrong and none of them is flagged. The
wrong rules use only grounded parts but lose a restriction, such as "only for confirmed",
"screening", "old", "even if a stage is also documented", or "plus the underlying code". Real
guideline prose is where the patterns are weakest, and grounding cannot catch a lost
restriction. Run patterns without review only on phrasing like the dev set. For real guidelines,
use the chat backend with voting and review every rule.

Two bugs in the patterns were fixed after the first run on this set, so the numbers above are
the second run. Concepts mentioned twice ("AIDS or HIV disease") were repeated in the rule, and
clinical negation ("without a diagnosis of hypertension") was ignored. Conditions now follow each
concept's NegEx/ConText assertion (has / does not have / history / family history), with coding
instructions such as "do not code X" taken out first so that only clinical negation counts.
Before the fixes, precision was 0.40 and equivalence 0.29. No pattern was written for a specific
row.

The held-out set was written after the patterns, by the same author, so it overstates coverage.
The wild set is the honest number: the patterns rarely produce a wrong rule, but they miss most
free phrasing. That gap is what the chat backend is for. The tests use fake chat models to check the
repair loop, the chain, grounding (a model that invents a code) and voting (a model that is
consistent on easy guidelines and inconsistent on hard ones). With that noisy fake on the wild
set, one sample gives precision 0.78 and nothing useful from the flags (flag MCC −0.19: the only
flag was a false alarm on "type 2 diabetic"). Three samples flag the inconsistent rules, and the
unflagged rules `--yes` would keep reach precision 1.00 (flag MCC 0.60). These numbers show the
mechanism works; they are not a measure of any real model. Real models are scored below.

**Small local models (CPU).** Qwen2.5-Instruct in 4-bit GGUF, served by llama.cpp's
OpenAI-compatible server (`pip install "llama-cpp-python[server]"`,
`python -m llama_cpp.server --model ...gguf`), at temperature 0, with 1 sample and up to 3 repair
attempts. The scores come from `tools/llm_results.py` and are committed in `docs/eval/`. "auto"
means patterns first, then the model. It is computed by replaying the model's saved answers
through the same chain `--backend auto` uses.

| translator | set | n | parse | precision | equivalence | decision MCC | flagged | auto precision |
|---|---|---|---|---|---|---|---|---|
| patterns | official | 108 | 1.00 | 0.53 | 0.32 | 0.48 | 0.00 | 0.53 |
| Qwen2.5-1.5B Q4 · repair v1 · model only | official | 108 | 1.00 | 0.17 | 0.04 | 0.15 | 0.17 | 0.20 |
| Qwen2.5-1.5B Q4 · repair v1 · patterns, then model | official | 108 | 1.00 | 0.47 | 0.32 | 0.43 | 0.06 | 0.50 |
| Qwen2.5-3B Q4 · repair v1 · model only | official | 108 | 1.00 | 0.17 | 0.04 | 0.35 | 0.00 | 0.17 |
| Qwen2.5-3B Q4 · repair v1 · patterns, then model | official | 108 | 1.00 | 0.44 | 0.32 | 0.52 | 0.00 | 0.44 |
| Qwen2.5-3B Q4 · repair v2 · model only | official | 108 | 0.68 | 0.08 | 0.04 | 0.40 | 0.23 | 0.10 |
| Qwen2.5-3B Q4 · repair v2 · patterns, then model | official | 108 | 0.81 | 0.36 | 0.32 | 0.54 | 0.09 | 0.40 |
| Qwen2.5-7B Q3_K_M · repair v2 · model only | official | 108 | 0.31 | 0.22 | 0.24 | 0.44 | 0.44 | 0.33 |
| Qwen2.5-7B Q3_K_M · repair v2 · patterns, then model | official | 108 | 0.36 | 0.29 | 0.36 | 0.53 | 0.32 | 0.38 |
| patterns | wild | 12 | 1.00 | 0.75 | 0.33 | 0.41 | 0.25 | 1.00 |
| Qwen2.5-1.5B Q4 · repair v1 · model only | wild | 12 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Qwen2.5-1.5B Q4 · repair v1 · patterns, then model | wild | 12 | 1.00 | 0.75 | 0.33 | 0.41 | 0.25 | 1.00 |
| Qwen2.5-3B Q4 · repair v1 · model only | wild | 12 | 1.00 | 0.00 | 0.00 | 0.26 | 0.50 | 0.00 |
| Qwen2.5-3B Q4 · repair v1 · patterns, then model | wild | 12 | 1.00 | 0.75 | 0.33 | 0.41 | 0.25 | 1.00 |
| Qwen2.5-3B Q4 · repair v2 · model only | wild | 12 | 0.83 | 0.00 | 0.00 | 0.49 | 0.40 | 0.00 |
| Qwen2.5-3B Q4 · repair v2 · patterns, then model | wild | 12 | 0.86 | 0.50 | 0.33 | 0.58 | 0.17 | 0.60 |
| Qwen2.5-7B Q3_K_M · repair v2 · model only | wild | 12 | 0.60 | 0.33 | 0.22 | 0.58 | 0.17 | 0.40 |
| Qwen2.5-7B Q3_K_M · repair v2 · patterns, then model | wild | 12 | 0.80 | 0.50 | 0.44 | 0.82 | 0.12 | 0.57 |

**Repair v1 vs v2.** In v1 the repair message ended "...or answer DECLINE". After one parser
error the small models took that exit: they declined 102 of the 108 official rows. In v2 the
message lists the words the grammar allows at the failing position (the predictive editor's
suggestions, with the guideline's own codes first) and no longer offers DECLINE. Nothing in it
uses gold answers.

**Model size matters most.** Under the same v2 loop, the 3B gets 1 of the 25 expressible
official rows right and the 7B gets 6 (equivalence 0.04 against 0.24). Patterns first, then the
7B, gets 9 of 25 (0.36). That is the first setup that beats the patterns alone (8). On the wild
set it reaches equivalence 0.44 and decision MCC 0.82, against 0.33 and 0.41 for the patterns.
But precision falls from 0.53 to 0.29, because the model also writes many wrong rules. They add
conditions ("O80 first-listed" only for inpatients), invert logic ("U07.1 only for confirmed"
became "U07.1 blocks U07.1"), or attach unrelated concepts. Flags mark 44% of the 7B's valid
rules and do point at the wrong ones (flag MCC 0.30), but 9 wrong rules still pass unflagged.
Equivalence is strict: "if the patient has COVID then U09.9 is not assigned" counts as wrong,
because the gold rule conditions on the code U07.1.

Hardware notes. 2 CPU cores, 8 GB. Qwen2.5-7B Q4_K_M loaded (4.9 GB), but it was killed on the
first requests once compute buffers were added, so the 7B ran as Q3_K_M (4.0 GB → 5.1 GB). It
took about 70–100 s per guideline: 91 min for the 108 official rows. The v2 prompt still wrote
optional words as "[not]", and the 7B sometimes copied the brackets. The summary now spells out
both forms. The runs above predate that fix.

What this means in practice: even with a 7B model, translated rules need a person to review
them. Use the patterns for common phrasings, and a larger model with `--samples 5` for the rest.
Voting on several samples is the one check that might catch inverted logic; it has not been
measured on a real model yet. These CPU runs used one sample, because five would take about
7.5 hours for the 7B.

### More sentence forms: first-listed, 7th characters, relatedness

Three forms cover the most common reasons the official-guidelines rows could not be written:

```text
If a code C is assigned and the code C is in R65.2 then the code C is not first-listed.        (I.C.1.d.3)
If the code O80 is assigned then the code O80 is first-listed.                                  (I.C.15.n.1)
If the encounter is an initial-encounter and a code C is assigned and the code C needs a 7th character
   then the 7th character A is added to the code C.                                             (I.A.2)
If the patient has a hypertension and the patient has a chronic-kidney-disease and the chronic-kidney-disease
   is not documented as unrelated to the hypertension then the code I12.9 is assigned ...      (I.A.15, I.C.9.a.2)
If the patient has a anemia and the anemia is due to the chronic-kidney-disease then the code D63.1 is assigned.
```

* **First-listed.** `first/2` moves a code to the front. `not_first/2` moves it behind the
  first code that may be first-listed.
* **7th characters.** The linker reads the encounter type (initial encounter or active
  treatment, subsequent encounter or routine healing, sequela or late effect) as a fact
  `encounter/2`. Lexicon entries with `SEVENTH_*` keys give `needs7/2`. A rule adds the
  character, and the coder composes the code with placeholder X (`T28.40` + D → `T28.40XD`).
  With the Tabular attached, the composed code is checked. A code that still has no character
  is reported as **INCOMPLETE**, never guessed. The bundled SEV_INITIAL, SEV_SUBSEQUENT and
  SEV_SEQUELA rules map A, D and S.
* **Relatedness.** The linker reads `due_to/3` and `unrelated/3` from the words between two
  findings in one clause: "due to", "secondary to", "caused by", "from", "in the setting of",
  "causing"; and "not related to", "unrelated to", "not due to". "not related to" and
  "not caused by" are NegEx pseudo-triggers now, so the condition after them is not negated.
  The bundled HTN_CKD rule now waits for "not documented as unrelated": "HTN. CKD not related
  to hypertension." gives I10 + N18.9.

On the official set, four rows became rules: R65.2 never principal, O80 principal, Z34
first-listed, and CKD not hypertensive when documented as unrelated. The table above shows the
labels before that change. The pattern baseline's equivalence on the official set drops from
0.38 to 0.32, because the patterns cannot write the new forms. Time windows ("within four weeks
of an MI") are not done; they need dates in the notes.

### ICD-10-CM Tabular List as an ontology (`yappu ontology`)

`yappu_fsm/ontology` loads the CDC/NCHS ICD-10-CM Tabular List XML (FY2027, public domain): the
hierarchy, 7th characters, and the instructional notes of every code, inherited from its
category, section and chapter.

```bash
yappu ontology fetch                 # CDC zip -> ~/.cache/yappu/icd10cm-tabular-2027.json.gz (3 s)
yappu ontology show E11.3291         # description, billable, path, inherited notes
yappu ontology check                 # every lexicon code is a billable FY2027 code?
yappu ontology facts                 # Excludes1 / sequencing facts among the demo codes, with the note
yappu ontology synonyms              # inclusion terms the linker doesn't map yet (suggestions)
yappu code "T1DM and T2DM. Mild NPDR OD." --ontology
```

Without `fetch`, a 177-node subset covering the demo codes ships in
`yappu_fsm/data/tabular_subset_2027.json` (rebuild it with `tools/build_tabular_subset.py`).

What it adds to coding (`RuleCoder(..., ontology=tab)`):

* **Excludes1 → conflicts.** For every pair of codes the system can produce, an
  `excl1(A, B, Note)` fact is added when A has, or inherits, an Excludes1 note whose code
  reference covers B (`(E10.-)`, `(E08-E13)`, `(I10-I1A)`). Rule `TAB_EXCL1` reports a conflict
  when both codes are final. The note text appears in the proof:
  `excl1(patient, E10.9, E11.3291, Excludes1 at E10: type 2 diabetes mellitus (E11.-))`. The
  hand rules covered only E10.9 / E11.9; the Tabular also catches E10.9 / E11.3291.
* **Code first / Use additional code → sequencing.** Rule `TAB_SEQ` orders codes from these
  notes: A41.9 before R65.2x, E11.x before Z79.4, I11.0 before I50.9, and E11.22, I12.9 or
  I13.0 before the N18 stage code.
* **Code families in the rule language.** The new condition `the code C is in E11.3` uses the
  real hierarchy (or a code prefix without the ontology). Two family rules replace the six
  E11_9_* rules, and Excludes1 replaces EXCL_E10_E11. A test checks that 10 rules plus the
  Tabular give the same codes as the 16 hand rules on the demo notes, in both settings.
* **Kinds from chapters** (18 = symptom, 20 = external, 21 = factor) instead of the code's
  first letter.

Checks against CDC's own files:

* The billable codes derived from the Tabular (leaves without a 7th character, plus leaf + 7th
  character) match the FY2027 code file exactly: 74,879 codes, checked in both directions.
* Every lexicon code is billable. E11.3291–E11.3299 are E11.329 plus the eye as 7th
  character; the loader handles that form, including placeholder X (`T28.40XD`).
* The Tabular confirms the hand-written DM_CKD and HTN_CKD ordering: N18 carries "Code first"
  for E11.22 and I12.-. One detail: E11.22's "use additional code" note names N18.1–N18.6, which
  leaves out N18.9.

On the official-guidelines gold set, 7 rows are now carried out by the ontology rather than by
a translated rule (`implemented_by`: billable checks, Excludes1, code first, use additional
code). Their gold answer is still "decline": the right output for those guidelines is the
Tabular facts, not a rule. Synonym suggestions come from inclusion terms. They are only
suggestions, because an inclusion term can be broader than the lexicon entry: R51.9's
inclusion term "facial pain" is not a headache synonym.

**The other Tabular notes.**

* **Manifestation codes.** A code whose title (or an ancestor's) reads "... in diseases
  classified elsewhere" (214 Tabular entries) gets a `manif/2` fact. Rule `TAB_MANIF` makes
  it never first-listed (I.A.13). Together with "Code first" this gives G30.9 before F02.80.
* **Code also** (678 notes) names a code to add when the condition is documented, with no
  order. It becomes a **REVIEW** hint on the report while no final code satisfies it, for
  example `I16.0: Code also at I16: any identified hypertensive disease (I10-I15, I1A)`. The hint
  disappears once I10 is coded.
* **Excludes2** (2,187 notes) says both codes may be reported together. When a rule, or the
  Tabular's own Excludes1 from the other side, reports two codes as a conflict and the Tabular
  also has an Excludes2 for the pair, the report says so. J01 and J32 are an example: acute and
  chronic sinusitis.

On the official set, 13 rows are now carried out by the Tabular, the lexicon or the linker
(`implemented_by`), each with a test. The same Tabular facts and TAB_* rules also run in the ASP
backend (`--backend asp --ontology`) and in the browser tutorial's rule engine. `tests/test_asp.py`
and `tests/test_js_port.py` check that both give the Datalog coder's codes, blocked codes,
conflicts, incomplete codes and review hints.

### Lexicon from the Alphabetic Index (`--index`)

`yappu ontology fetch` also builds a linker lexicon from the ICD-10-CM Alphabetic Index in the same
CDC zip: 482,809 phrases, about 15 s. `yappu_fsm/ontology/index.py` explains the conversion:

* **Phrases.** Modifiers go in front of the main term: "Disease, kidney, chronic" becomes
  "chronic kidney disease". The builder also handles alternatives ("Infarct, infarction",
  "atrial or auricular"), eponyms ("Hanot's cirrhosis or disease"), parentheses in titles
  ("urinary (tract)"), the other word order, and the "X of Y" form.
* **Codes.** Every code is checked against the Tabular List. An incomplete code ("M25.56-")
  becomes a right / left / bilateral / unspecified map when its children are named that way.
  A leaf that takes a 7th character is stored as `SEVENTH_UNSPECIFIED`, and the SEV_* rules add
  A / D / S from the encounter type (see "More sentence forms" below).
* **Synonyms, history and combinations.** "see" entries become synonyms ("smoker" takes the
  code of "Dependence, drug, nicotine"). "History, personal/family" adds HISTORICAL_ and
  FAMILY_HISTORY_ codes. "with" entries become combination-rule suggestions: 137 rules that pass
  the parser, such as "diabetes with CKD → E11.22, E11.9 blocked, then N18.9", with the order
  taken from the Tabular.
* **Exact matching.** Index-only entries match exactly, with no phonetic or edit-distance
  matching. Otherwise "cardiac" would match "acardia". The curated entries keep fuzzy matching
  and win where both exist.
* **Not coded automatically.** Words whose Index sense is only given by a "(meaning ...)"
  modifier ("Transient (meaning homeless)") and identity words ("Transgender") are left out.

```bash
yappu ontology lookup "kidney stone" "acute cystitis"     # N20.0, N30.00
yappu code "Gout and iron deficiency anemia. Nausea with vomiting." --index --rules --ontology
#   final codes: M10.9, D50.9, R11.2      (R11.2 from the Index 'with' combination rule)
```

Since the first version the builder also handles:

* nonessential modifiers in front of the term ("Sinusitis (chronic)" → "chronic sinusitis");
* three-modifier paths ("acute systolic heart failure", I50.21);
* "in" / "due to" paths, with bracketed manifestation codes ("dementia in Alzheimer's
  disease" → G30.9 + F02.80, "anemia in neoplastic disease" → D63.0);
* "see" references at every depth ("sickle-cell anemia" → D57.1, "cholelithiasis" → K80.20);
* "and (on) chronic" combination entries ("acute on chronic systolic heart failure" → I50.23);
* trailing qualifiers ("chronic kidney disease stage 3a" → N18.31);
* the bilateral rule (I.B.13): with no bilateral code, assign both sides;
* "Note:" terms in the XML, attached to the term they continue.

The linker splits "acute on chronic X" into "acute X" and "chronic X", acute first, when the
lexicon has both and no combination entry (I.B.8). A more specific finding ("chronic kidney
disease stage 3a") also counts as each rule concept whose words it contains, so DM_CKD and
HTN_CKD still fire and the stage code is kept: E11.22, I12.9, N18.31.

Code-level gold sets (`gold_codes_index*.jsonl`) contain notes about conditions that are **not**
in the curated lexicon. Every gold code was written by hand and checked against its Tabular
description, not looked up in the Index. The Tabular check also caught my own outdated codes:
chronic otitis externa is H60.60, not H60.90. It missed one: held-out 1 had plantar fasciitis as
M72.20, but FY2027 moved plantar fasciitis to M67.A ("Plantar fasciitis"); M72.2 is now "Plantar
fascial fibromatosis". The system's M67.A09 was right and the label was wrong. The row now says
so (`gold_fix`).

| set | pipeline | precision | recall | F1 | MCC |
|---|---|---|---|---|---|
| dev (40 notes) | curated linker | 0.00 | 0.00 | 0.00 | 0.00 |
| dev | Index linker, before this round | 0.87 | 0.87 | 0.87 | 0.87 |
| dev | Index linker, now | 0.95 | 0.97 | 0.96 | 0.96 |
| held-out 1 (25 notes) | Index linker, **first score** | — | — | 0.81 | — |
| held-out 1 | Index linker, now (gold fix included) | 1.00 | 1.00 | 1.00 | 1.00 |
| held-out 2 (25 notes) | Index linker, **first score** | 0.74 | 0.56 | 0.64 | 0.63 |
| held-out 2 | Index linker, now | 1.00 | 0.96 | 0.98 | 0.98 |
| **held-out 3** (25 notes) | Index linker, **scored once** | 0.95 | 0.84 | **0.89** | **0.89** |
| held-out 3 | the code from before this round, for comparison | 0.95 | 0.84 | 0.89 | 0.89 |

How to read these numbers:

* **Dev, held-out 1 and held-out 2 are no longer test sets.** Their misses drove this round's
  fixes, so their scores (0.96–1.00) say the fixes work on the notes they were made for, nothing more.
* **Held-out 3** was written after the fixes. Every code was checked against its Tabular
  description before the system ran on it. It was scored once, at **F1 0.89 / MCC 0.89**, and it
  stays as written. That is the generalisation estimate.
* **The fixes did not move held-out 3.** The code from before this round scores the same 0.89 on
  it, with the same four misses. So this round repaired the patterns in sets 1–2 but did not
  generalise beyond them. Two of held-out 3's misses are the general form of things I fixed too
  narrowly:
  * "Hypertriglyceridemia, essential" is an inverted comma main term. The Tabular-title fallback
    that fixed hypercalcemia doesn't apply, because E78.1 is titled "Pure hyperglyceridemia".
  * "Gallstone" has only a `seeAlso`, which the builder ignores. Bell's palsy, the same pattern,
    was fixed only through its Tabular title.

  The other two misses:
  * "osteoarthritis of right knee": the side word sits inside "X of Y", and the entry has no
    laterality map.
  * "history of colon polyps": Z86.010- splits by polyp type, not side.
* **Fixing those four would spend held-out 3.** A fourth set would then be needed for the next
  clean number.

What changed in the builder (`yappu_fsm/ontology/index.py`), each with a test in `tests/test_index.py`:

* "NOS"/"NEC" no longer make a headword two words ("Tinnitus NOS", "Conjunctivitis … NOS").
* Head-first orders: "chronic hepatitis c", "otitis externa", "varicose vein".
* Anatomical adjectives: "hepatic steatosis", "prostatic hyperplasia".
* "lumbar region" also gives "lumbar".
* Hyphen and space forms: "sickle cell anemia".
* "with" subterms are kept as phrases too ("nausea with vomiting" → R11.2).
* "in" phrases whose code says *Code first* an etiology that is itself an entry get both codes:
  "anemia in chronic kidney disease" → N18.9, D63.1.
* History lines at any depth ("History, personal, embolism, pulmonary" → Z86.711), on every
  entry they name. "Malignant neoplasm" also matches "cancer", and one-word "see" main terms act
  as word synonyms ("Stone(s) → see Calculus").
* A billable Tabular title is an exact phrase when the Index has no entry for it (6,041 titles).
* In the linker, Index entries also match plural forms ("kidney stones", "renal calculi").

The lexicon grew from 468,893 to 619,397 phrases. All are exact-only, so ordinary words don't
fuzzy-match into rare diagnoses. The remaining dev miss, "influenza with fever" (extra R50.9), is
a guideline question: fever is integral to influenza (I.B.5). It belongs in a rule, not the
lexicon. "Diverticulosis of colon" needs colon = large intestine. "Bacterial vaginosis + B96.89"
needs a "Use additional code" choice that the Index doesn't make.

### Coder review: real notes, a certified coder, a gold set (`yappu review`)

The gold sets above were written by me. The number that matters comes from real
(de-identified) notes coded by a certified coder. `yappu review` builds that loop:

```bash
yappu review export notes.txt --out review.csv --ontology --index   # notes separated by blank lines, or .jsonl
#   columns: note_id, note, suggested_codes, suggestions (code, Tabular description, where it came from:
#   "from 'chronic kidney disease stage 3a'; rule DM_CKD"), review_hints (Code also, Excludes2,
#   7th character, conflicts), phi_warnings, coder_codes, coder_comment, reviewer
#   (+ review.proofs.jsonl with the full proof of every note)
# the coder fills coder_codes:  "="  accept,  "none",  "E11.22 I12.9 N18.31",  or edits "-Z87.891 +F17.210"
yappu review score review.csv        # precision / recall / F1 / MCC of the suggestions; codes the coder added or removed
yappu review import review.csv --out yappu_fsm/data/gold_codes_reviewed.jsonl   # checks every code is billable FY2027
```

`phi_scan` warns about text that looks like PHI: dates, phone numbers, e-mail, record numbers,
SSNs, ages over 89, names after titles, ZIP codes, URLs. `--block-phi` refuses such notes. It is
a warning, not a de-identifier: notes must be de-identified, for example to the HIPAA Safe
Harbor standard, before they are exported, and a person checks. The import step reports any
PHI warnings that were not cleared.

### ASP backend (clingo)

The same compiled clauses also run on [clingo](https://potassco.org/clingo/) as an Answer Set
Program (`pip install "yappu-fsm[asp]"`). The rules are stratified, so the ASP program has exactly
one answer set, and it equals the Datalog model. `AspRuleCoder` is a drop-in `RuleCoder`: each
clause also derives a helper atom `yappu_why_<i>(…)` over its variables, so the same proof trees are
rebuilt from the answer set. `tests/test_asp.py` checks codes, blocked codes, conflicts, proofs and
full fact sets against the Datalog engine. It covers every demo note in both settings, 300 random
notes, and the rule set with each rule switched off in turn.

```bash
yappu rules --asp                                               # the program in clingo syntax
yappu code "Pt with T2DM and CKD. Also HTN." --rules --backend asp   # same result and proofs as Datalog
yappu code "T1DM and T2DM both listed. Mild NPDR OD." --alternatives --ontology
#   with the Tabular, Excludes1 (E10 excludes E11) gives the choice:  1. E10.9   2. E11.3291
yappu code "T1DM noted; also T2DM per old records." --alternatives
#   valid code sets (Excludes1 resolved, fewest codes dropped):  1. E10.9   2. E11.9
```

What ASP adds is `AspRuleCoder.alternatives()`. The Datalog backend flags an Excludes1 conflict
for review. ASP makes it a choice instead: drop one code of each conflicting pair, keep the drops
to a minimum (`#minimize`), and return every optimal code set for the coder to pick from.
The built-in Datalog engine stays the default. It has no dependencies and drives the browser
tutorial.

The language is a coding-rule **subset in the spirit of ACE** and is parsed by this package; it
does not call the Attempto Parsing Engine. It has no wildcards over code families (E11.9 needs
one blocking rule per complication code).

### Performance

Measured on CPU, Python 3.13 (`tests/test_clinical.py::test_index_scales` guards this):

| | ms / note | notes / s |
|---|---|---|
| linker, 32-entry demo lexicon | 0.14 | ~7,400 |
| linker + 16 coding rules (Datalog) | 0.30 | ~3,300 |
| linker, 100,000-entry synthetic lexicon | 0.42 | ~2,400 |

The linker finds candidate entries through hash indexes on each entry's first word: exact
form, phonetic skeleton, and one-deletion keys, which cover one substitution, insertion,
deletion or swap. A full scan is still available (`ClinicalLinker(index=False)`), and a test
checks that both give identical results on the gold notes and 300 random typos. A first word
more than two edits away from the lexicon term is not retrieved by the index.

## Vision: monochrome laptop camera → YOLOX-Nano → tracking → rule alerts

```bash
pip install -e ".[vision]"            # onnxruntime, opencv-python, numpy, scipy (no PyTorch)
yappu vision --download               # yolox_nano.onnx (3.7 MB) -> ~/.cache/yappu/
yappu vision --source 0 --zone restricted=0,0,0.4,1        # laptop camera, press q to quit
yappu vision --source clip.mp4 --no-show --save out.mp4 --log alerts.jsonl
```

The pipeline, per frame:

1. **Monochrome.** The frame is converted to grey, with optional CLAHE (`--clahe`) for dim
   rooms. The single channel is copied to YOLOX's three input channels, and the preview stays grey.
2. **YOLOX-Nano** (official ONNX export, 416×416) runs under onnxruntime: grid decode,
   objectness × class score, class-wise NMS. The score threshold is kept low (0.1) so the
   tracker's second stage gets the weak boxes.
3. **BoT-SORT-style tracker** (`vision/tracker.py`, an MIT-licensed reimplementation):
   * a Kalman filter on (x, y, w, h) with size-proportional noise;
   * ByteTrack two-stage association: high-score boxes by IoU × score, then low-score boxes by plain IoU;
   * optional camera-motion compensation (`--gmc`);
   * a lifecycle state machine TENTATIVE → CONFIRMED ⇄ LOST → REMOVED, logged per track.

   No ReID network is used, since a static laptop camera rarely needs it.
4. **Temporal facts.** Each track produces `in_zone`, `holds` (an object box at least 50 % inside the
   person box) and `visible` facts. A timer turns them into duration facts
   (`in_zone_for(7, restricted, 2.0)`). Gaps shorter than 0.7 s, such as a missed
   detection or a brief occlusion, don't reset the timer. This is the video counterpart of a NegEx scope window.
5. **Rules as sentences** (`data/vision_rules.ace`) compile to the same Datalog engine:

   ```text
   INTRUSION: If a person T is in the restricted-zone for at least 2 seconds then a zone-intrusion alert is raised for the person T.
   PHONE:     If the person T holds a cell-phone for at least 3 seconds then a phone-use alert is raised for the person T.
   CROWD:     If at least 2 persons are in the restricted-zone then a crowding alert is raised.
   ```

   Unknown COCO classes and unknown zones are rejected when the rules load.
6. **Alert state machine** IDLE → ACTIVE → COOLING → IDLE: each alert is raised once with its
   proof and cleared after a 3 s cool-down.

Measured on the sandbox CPU with OpenCV's `vtest.avi` pedestrian clip converted to grey: detection
≈ 21 ms/frame, tracking 0.5–2 ms, rules ≈ 0.1 ms. On a synthetic stay/pass-through
scenario where the detector misses 25 % of frames, the time-window rules reach MCC **0.941**
against **0.685** for per-frame alerting (`tests/test_vision.py`).

Rules should fire on **positive evidence**. "Does not hold" is allowed in the rule language, but in
video a missing detection may only be occlusion or a dark frame. COCO has no helmet or vest
classes, so PPE rules need a fine-tuned YOLOX class (for example `head_no_helmet`) trained on
grey frames, using Sharpness-Aware Minimization per the project standard. COCO weights see
colour during training, so expect lower recall on grey input until then. Tracking quality
(HOTA, IDF1, ID switches) isn't measured here because there's no ground truth; MCC applies to the
alert layer.

## OpenAI-compatible endpoint

```bash
yappu serve --port 8000
```

```python
from openai import OpenAI
c = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
r = c.chat.completions.create(model="yappu-icd-linker",
        messages=[{"role": "user", "content": "Mild NPDR OD, family history of HTN."}])
print(r.choices[0].message.content)    # JSON: findings + allowed_codes
```

Models: `yappu-icd-linker`, `yappu-icd-rules` (codes + proofs), `yappu-ace-translator` (English guidelines → rules, offline patterns) and `yappu-venba-validator`. Pass `"setting": "inpatient"` in the
request body (`extra_body` in the OpenAI SDK) for the inpatient rule. Streaming is not supported.

## Corrections relative to the original thread

* Asai: kuril + kuril is one Nirai (கூ/டினால், இலக்/கணம், தவழ்ந்/திட, ஏற்/றிடும், பார்ப்/பவர்);
  NFC normalisation; aytham handled.
* Kaasu/Pirappu final feet are accepted (kutriyalukaram), so the classical Nanneri verse validates.
* Ethukai compares the consonant of the 2nd letter plus 1st-letter length; the old exact-letter
  rule rejected valid poems.
* Monai consonant pairs follow Ina Ezhuthu: ச/த, ஞ/ந, ம/வ (not த/ந, ச/ய).
* `SEER_CATEGORIES` filtered tuples against a string, so Kanicheer was never excluded.
* Crashes fixed: `range(input_ids.shape)`, `extract_ethukai_key(words)` with a list,
  `letters` returned instead of `letters[1]`, and a missing operator in the laterality binder.
* Logits processors work on whole words and codes via byte tries instead of single tokens.
  The ICD processor no longer loops over the full vocabulary in Python on every step
  (results are cached), and duplicate codes can no longer be emitted.
* Clinical: nearest-trigger assertion (the old version marked "Denies SOB, history of MI" as
  HISTORICAL for SOB), trigger scope limit, pseudo-triggers, "resolved" → HISTORICAL.
  Corrected CM mappings: mild NPDR is E11.329x without macular edema; E11.319 has no
  laterality; there is no bilateral M25.55x code.
* Tests that indexed `results` instead of `results[0]`, and the "hip rain" guardrail test
  that could not pass, are fixed.

## Limitations

* The English Asai encoder is a rough heuristic. Real English meter needs a pronouncing
  dictionary.
* Venba quality depends on the lexicon. The bundled one (~55 words) is for tests.
* The clinical linker is rule-based and lexicon-driven. Pair it with a trained NER and
  assertion model for real charts. Trigger scope is clause-based: in "Probable CAP with cough
  and fever" the symptoms are also read as uncertain (see `test_known_limitation_*`).
* No model is trained here, so Sharpness-Aware Minimization does not apply. A Lean 4
  formalisation of the decoder guarantee is not included yet; the guarantee is currently
  checked by property tests.

MIT licensed.
