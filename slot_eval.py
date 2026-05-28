"""Slot-filling F1 evaluation for LLM intent parsers.

Given a test set of (prompt, expected_slots) pairs and a callable that asks
an LLM to return JSON with extracted slots, compute precision / recall / F1
over the slot predictions, plus JSON-validity and an optional exact-match
rate for a numeric total field.

The metric is the standard NLU slot-filling F1 used in ATIS, SNIPS and
MultiWOZ: a predicted (key, value) pair is a TP only when both the key and
the value match the gold pair under the configured normaliser.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple


# ----------------------------------------------------------------------------
# core metric
# ----------------------------------------------------------------------------


def slot_prf1(
    pred: Optional[Dict],
    gold: Optional[Dict],
    *,
    key_norm: Callable[[str], str] = str.lower,
    value_norm: Callable[[object], str] = lambda v: str(v).strip().lower(),
) -> Tuple[float, float, float]:
    """Precision / recall / F1 over (key, value) slot pairs.

    A slot is a TP only if both `key_norm(key)` and `value_norm(value)` match
    a slot in the gold set.
    """
    pred = pred or {}
    gold = gold or {}
    if not pred and not gold:
        return 1.0, 1.0, 1.0

    gold_set = {(key_norm(k), value_norm(v)) for k, v in gold.items()}
    pred_set = {(key_norm(k), value_norm(v)) for k, v in pred.items()}

    tp = len(gold_set & pred_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


# ----------------------------------------------------------------------------
# evaluation runner
# ----------------------------------------------------------------------------


def evaluate(
    cases: List[Dict],
    predict: Callable[[str], Optional[Dict]],
    *,
    slot_field: str = "locations",
    total_field: Optional[str] = "total_count",
    key_norm: Callable[[str], str] = str.lower,
    value_norm: Callable[[object], str] = lambda v: str(v).strip().lower(),
) -> Dict:
    """Run `predict` on every case and aggregate metrics.

    Each case is `{"prompt": str, "expected": {slot_field: dict, ...}}`.
    Returns a dict with per-case records and aggregate scores.
    """
    records = []
    for case in cases:
        gold = case["expected"]
        try:
            pred = predict(case["prompt"])
            json_ok = pred is not None
        except Exception:
            pred = None
            json_ok = False

        p, r, f1 = slot_prf1(
            (pred or {}).get(slot_field),
            gold.get(slot_field),
            key_norm=key_norm,
            value_norm=value_norm,
        )

        total_ok = None
        if total_field is not None:
            total_ok = (pred or {}).get(total_field) == gold.get(total_field)

        records.append(
            {
                "prompt": case["prompt"],
                "gold": gold,
                "pred": pred,
                "json_ok": json_ok,
                "total_ok": total_ok,
                "precision": p,
                "recall": r,
                "f1": f1,
            }
        )

    n = len(records)
    if n == 0:
        return {"records": [], "n": 0}

    return {
        "records": records,
        "n": n,
        "json_validity": sum(1 for r in records if r["json_ok"]) / n,
        "slot_precision": sum(r["precision"] for r in records) / n,
        "slot_recall": sum(r["recall"] for r in records) / n,
        "slot_f1": sum(r["f1"] for r in records) / n,
        "total_exact_match": (
            sum(1 for r in records if r["total_ok"]) / n if total_field else None
        ),
    }


# ----------------------------------------------------------------------------
# Ollama predictor
# ----------------------------------------------------------------------------


def ollama_predictor(
    model: str,
    system_prompt: str,
) -> Callable[[str], Optional[Dict]]:
    """Return a `predict(prompt)` callable that asks an Ollama model for JSON."""
    import ollama

    client = ollama.Client()

    def predict(prompt: str) -> Optional[Dict]:
        response = client.chat(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0.0},
            format="json",
        )
        try:
            return json.loads(response["message"]["content"])
        except (json.JSONDecodeError, KeyError):
            return None

    return predict


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------


def _print_summary(result: Dict) -> None:
    n = result["n"]
    print()
    print("=" * 64)
    print(f"  Slot-filling evaluation  (n={n})")
    print("=" * 64)
    print(f"  JSON validity:        {result['json_validity']:.3f}")
    if result.get("total_exact_match") is not None:
        print(f"  Total exact match:    {result['total_exact_match']:.3f}")
    print(f"  Slot precision:       {result['slot_precision']:.3f}")
    print(f"  Slot recall:          {result['slot_recall']:.3f}")
    print(f"  Slot F1:              {result['slot_f1']:.3f}")
    print("=" * 64)
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cases", help="Path to a JSON file of test cases.")
    parser.add_argument(
        "--model",
        default="llama3.2:3b",
        help="Ollama model name (default: llama3.2:3b).",
    )
    parser.add_argument(
        "--system-prompt",
        default=None,
        help="Path to a file with the system prompt.",
    )
    parser.add_argument(
        "--slot-field",
        default="locations",
        help="Key in the expected/predicted dict that holds the slots.",
    )
    parser.add_argument(
        "--total-field",
        default="total_count",
        help="Numeric field to additionally exact-match (use '' to disable).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Optional path to write per-case results as JSONL.",
    )
    args = parser.parse_args()

    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))

    if args.system_prompt:
        system_prompt = Path(args.system_prompt).read_text(encoding="utf-8")
    else:
        system_prompt = _DEFAULT_SYSTEM_PROMPT

    predict = ollama_predictor(args.model, system_prompt)
    total_field = args.total_field or None

    result = evaluate(
        cases,
        predict,
        slot_field=args.slot_field,
        total_field=total_field,
    )

    _print_summary(result)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fp:
            for record in result["records"]:
                fp.write(json.dumps(record, ensure_ascii=False) + "\n")


_DEFAULT_SYSTEM_PROMPT = """\
You are a JSON-only assistant. Parse the user's request and return a JSON \
object with these fields:
- total_count: integer total, or null if not specified.
- locations: object mapping each named location to its count (integer), or \
to the string "remaining" if the request says the leftover should go there.

Respond with the JSON object only, nothing else.
"""


if __name__ == "__main__":
    main()
