# slot-filling-eval

A small, dependency-light evaluator for **LLM intent / slot-filling parsers**.
You give it a JSON file of `(prompt, expected_slots)` test cases and a
callable that asks an LLM to return JSON, it returns precision / recall /
F1 over the extracted slots — the standard NLU metric used in ATIS, SNIPS
and MultiWOZ.

Built from a retrospective evaluation of a real Hungarian campaign-brief
parser (Ollama / Llama 3.2). The slot extraction logic is generic; the
included example test set is in Hungarian.

## What it scores

A slot is a `(key, value)` pair the model should extract from a prompt —
e.g. for *"30 plakát kell, 15 Eger, maradék Győr"* the gold is
`{"Eger": 15, "Győr": "remaining"}`.

For every case the runner asks the LLM for JSON and computes:

- **JSON validity** — did the model return parseable JSON at all?
- **Slot precision / recall / F1** — TP only when both key and value match.
- **Total exact match** (optional) — a numeric `total_count`-style field
  that should match exactly.

Aggregated over the test set as macro-averages.

## Install

```bash
pip install -r requirements.txt           # just `ollama`
ollama pull llama3.2:3b                   # any Ollama-served model works
```

## Run the example

```bash
python slot_eval.py examples/hu_campaign_briefs.json --model llama3.2:3b
```

Sample output:

```
================================================================
  Slot-filling evaluation  (n=30)
================================================================
  JSON validity:        1.000
  Total exact match:    0.933
  Slot precision:       0.961
  Slot recall:          0.961
  Slot F1:              0.961
================================================================
```

Add `--out results.jsonl` to dump per-case predictions for error analysis.

## Test-set format

A JSON list of cases. Each case has a `prompt` and an `expected` dict whose
`locations` key holds the gold slots (the slot field is configurable with
`--slot-field`).

```json
[
  {
    "prompt": "Kérek 10 plakátot Debrecenben.",
    "expected": { "total_count": 10, "locations": { "Debrecen": 10 } }
  },
  {
    "prompt": "30 plakát kell, 15 Eger, maradék Győr.",
    "expected": {
      "total_count": 30,
      "locations": { "Eger": 15, "Győr": "remaining" }
    }
  }
]
```

`examples/generate_hu_briefs.py` produces such files programmatically; use
the same shape for your own domain.

## Use as a library

```python
from slot_eval import slot_prf1, evaluate, ollama_predictor

precision, recall, f1 = slot_prf1(
    pred={"Eger": 5, "Győr": "remaining"},
    gold={"Eger": 5, "Győr": "remaining"},
)
# (1.0, 1.0, 1.0)

predict = ollama_predictor(model="llama3.2:3b", system_prompt="…return JSON…")
result = evaluate(cases, predict)
print(result["slot_f1"])
```

`slot_prf1` accepts custom `key_norm` and `value_norm` callables, so you
can collapse formatting variants ("XI kerület" ≡ "XI. kerület") or
synonymous values ("maradék" ≡ "remaining") into a single canonical form.

## Tests

```bash
python -m pytest tests/
```

## Why this exists

Many LLM-powered "intent parser" features ship without a formal evaluation
metric, leaving teams arguing over hand-picked examples. Slot F1 is a small,
honest, well-understood number: it scores both completeness (recall) and
hallucinations (precision), and it generalises to any structured-extraction
task that boils down to a `dict` of `(key, value)` pairs.
