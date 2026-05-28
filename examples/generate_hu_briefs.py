"""Generate Hungarian campaign-brief test cases for slot_eval.

Each case has a natural-language prompt and a gold slot dict the LLM should
extract — { city_or_district : count | "remaining" }. Programmatic generation
with a fixed seed keeps the test set reproducible while reducing author bias
compared with hand-picked prompts.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

# (canonical nominative name, locative form used inside a sentence)
CITIES = [
    ("Győr", "Győrben"),
    ("Eger", "Egerben"),
    ("Debrecen", "Debrecenben"),
    ("Békéscsaba", "Békéscsabán"),
    ("Kecskemét", "Kecskeméten"),
    ("Nyíregyháza", "Nyíregyházán"),
    ("Szombathely", "Szombathelyen"),
    ("Székesfehérvár", "Székesfehérváron"),
    ("Veszprém", "Veszprémben"),
    ("XI. kerület", "a XI. kerületben"),
    ("XIV. kerület", "a XIV. kerületben"),
    ("X. kerület", "a X. kerületben"),
    ("III. kerület", "a III. kerületben"),
    ("II. kerület", "a II. kerületben"),
    ("XIII. kerület", "a XIII. kerületben"),
    ("IX. kerület", "a IX. kerületben"),
]

AUDIENCES = [
    "fiatalok",
    "üzletemberek",
    "családok",
    "gamerek",
    "diákok",
    "nyugdíjasok",
]
THEMES = [
    "energiaital",
    "autóbemutató",
    "gamer egér",
    "biztosítás",
    "okostelefon",
    "kávézó nyitás",
    "sportruházat",
    "lakásfelújítás",
]
NOUNS = ["plakátot", "hirdetési felületet", "táblát", "óriásplakátot"]


def _list_phrase(parts):
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " és " + parts[-1]


def _single(rng):
    name, loc = rng.choice(CITIES)
    n = rng.choice([3, 5, 8, 10, 12, 15, 20, 25, 30, 50])
    noun = rng.choice(NOUNS)
    template = rng.choice(
        [
            f"Kérek {n} {noun} {loc}.",
            f"{n} {noun} kellene {loc}.",
            f"Szeretnék {n} {noun} {loc}.",
            f"{loc.capitalize()} {n} {noun} szeretnék.",
        ]
    )
    return {"prompt": template, "expected": {"total_count": n, "locations": {name: n}}}


def _multi(rng, k):
    chosen = rng.sample(CITIES, k)
    counts = [rng.choice([2, 3, 4, 5, 6, 8, 10, 15, 20]) for _ in range(k)]
    total = sum(counts)
    parts = [f"{c} {loc}" for (_, loc), c in zip(chosen, counts)]
    locations = {name: c for (name, _), c in zip(chosen, counts)}
    template = rng.choice(
        [
            f"{total} {rng.choice(NOUNS)} kell: " + _list_phrase(parts) + ".",
            f"Kérek {total} plakátot: " + ", ".join(parts) + ".",
            f"{total} plakátos kampányt tervezek: " + ", ".join(parts) + ".",
            _list_phrase(parts) + f" szeretnék, összesen {total} plakát.",
        ]
    )
    return {"prompt": template, "expected": {"total_count": total, "locations": locations}}


def _remaining(rng):
    k = rng.choice([2, 3])
    chosen = rng.sample(CITIES, k)
    fixed = [rng.choice([5, 8, 10, 15, 20]) for _ in range(k - 1)]
    rest = rng.choice([5, 10, 15])
    total = sum(fixed) + rest
    parts = [f"{c} {loc}" for (_, loc), c in zip(chosen[:-1], fixed)]
    word = rng.choice(["maradék", "a többi", "a maradékot"])
    rem_name, rem_loc = chosen[-1]
    parts.append(f"{word} {rem_loc}")
    locations = {name: c for (name, _), c in zip(chosen[:-1], fixed)}
    locations[rem_name] = "remaining"
    return {
        "prompt": f"{total} plakát kell, " + ", ".join(parts) + ".",
        "expected": {"total_count": total, "locations": locations},
    }


def _with_context(rng):
    base = _multi(rng, rng.choice([1, 2]))
    aud = rng.choice(AUDIENCES)
    theme = rng.choice(THEMES)
    locs = base["expected"]["locations"]
    loc_map = dict(CITIES)
    parts = [f"{c} {loc_map[name]}" for name, c in locs.items()]
    total = base["expected"]["total_count"]
    base["prompt"] = (
        f"{total} plakátos kampány {aud} célcsoportnak, {theme} reklámhoz: "
        + ", ".join(parts)
        + "."
    )
    base["expected"]["target_audience"] = aud
    base["expected"]["campaign_theme"] = theme
    return base


def generate(n: int, seed: int = 42):
    rng = random.Random(seed)
    cases = []
    while len(cases) < n:
        r = rng.random()
        if r < 0.30:
            cases.append(_single(rng))
        elif r < 0.58:
            cases.append(_multi(rng, 2))
        elif r < 0.75:
            cases.append(_multi(rng, rng.choice([3, 4])))
        elif r < 0.90:
            cases.append(_remaining(rng))
        else:
            cases.append(_with_context(rng))
    return cases[:n]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out",
        default=str(Path(__file__).with_name("hu_campaign_briefs.json")),
    )
    args = parser.parse_args()
    cases = generate(args.n, args.seed)
    Path(args.out).write_text(
        json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Wrote {len(cases)} cases -> {args.out}")


if __name__ == "__main__":
    main()
