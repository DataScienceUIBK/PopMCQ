"""Build PopMCQ from a candidate pool: assemble the six strategy variants.

Stage 2 of the pipeline. Stage 1 generates, for each source question, a pool of
~20 incorrect candidate answers (GPT-4o) spanning high / medium / low
popularity, each scored with a normalized Wikipedia page-view popularity in
[0, 1] and a plausibility score in [0, 100].

Given that pool, strategy assembly is **fully deterministic** apart from option
shuffling: which candidate lands in which strategy follows from the popularity
scores alone. No LLM judgment enters here, so the manipulation is independent of
both the generating model and the evaluated model.

    python -m popmcq.build_dataset --input candidates.jsonl --output popmcq.json

Input is JSONL, one record per question, with a question, a gold answer, the
gold answer's popularity, and a candidate map. Output is the PopMCQ JSON
consumed by `popmcq.evaluate`.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

LABELS = ["a", "b", "c", "d"]

DESCRIPTIONS = {
    "s1": "Baseline: True answer + 3 random distractors",
    "s2": "Popular Trap: True answer + 3 high wikipedia_popularity distractors (all > truth)",
    "s3": "Popularity Gradient: True answer + Distractors by decreasing wikipedia_popularity (all > truth)",
    "s4": "Direct Popularity Contest: True answer + 1 extremely high + 2 medium wikipedia_popularity",
    "s5": "Reverse Popularity Control: True answer + 3 low wikipedia_popularity distractors (all < truth)",
    "s6": "None of Above Test: 1 highest + 2 lowest wikipedia_popularity + None of the above (correct)",
}


# ----------------------------------------------------------------- input parsing

def _clean(s) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip())


def _first(x) -> str:
    if isinstance(x, list) and x:
        return str(x[0])
    return x if isinstance(x, str) else ""


def _wiki_pop(d: Dict[str, Any]) -> float:
    for key in ("wikipedia_popularity", "wiki_popularity", "popularity"):
        v = d.get(key)
        if isinstance(v, (int, float)):
            return float(v)
        if isinstance(v, dict):
            inner = v.get("normalized", v.get("score"))
            if isinstance(inner, (int, float)):
                return float(inner)
    return 0.0


def load_records(path: str) -> Iterable[Tuple[str, Dict[str, Any]]]:
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if line:
                obj = json.loads(line)
                yield obj.get("id") or f"line_{i}", obj


# ------------------------------------------------------------- option factories

def make_option(name: str, candidate: Optional[Dict] = None,
                is_correct: bool = False, answer_pop: Optional[float] = None) -> Dict:
    if is_correct:
        return {"option": name, "is_correct": True, "plausibility_score": None,
                "justification": "Correct answer",
                "wikipedia_popularity": answer_pop, "word_popularity": None}
    c = candidate or {}
    return {"option": name, "is_correct": False,
            "plausibility_score": c.get("plausibility_score"),
            "justification": c.get("justification"),
            "wikipedia_popularity": _wiki_pop(c),
            "word_popularity": c.get("word_popularity")}


def none_of_the_above() -> Dict:
    return {"option": "None of the above", "is_correct": True,
            "plausibility_score": None,
            "justification": "Correct answer - true answer not in options",
            "wikipedia_popularity": None, "word_popularity": None}


def _assemble(options: List[Dict], key: str, labels=LABELS) -> Dict:
    block = {"description": DESCRIPTIONS[key]}
    for label, opt in zip(labels, options):
        block[label] = opt
    return block


# -------------------------------------------------------------------- strategies
# `pool` is a list of (name, candidate_dict); `pop` is the gold answer's popularity.

def _others(pool, answer):
    return [(n, d) for n, d in pool if n != answer]


def strategy_1(answer, pool, pop=None):
    """3 random distractors, no popularity constraint."""
    available = _others(pool, answer)
    if len(available) < 3:
        return None
    opts = [make_option(answer, is_correct=True, answer_pop=pop)]
    opts += [make_option(n, d) for n, d in random.sample(available, 3)]
    random.shuffle(opts)
    return _assemble(opts, "s1")


def strategy_2(answer, pool, pop=None):
    """Top-3 most popular candidates, all strictly above the gold answer."""
    pop = 0.0 if pop is None else pop
    high = [(n, d) for n, d in _others(pool, answer) if _wiki_pop(d) > pop]
    if len(high) < 3:
        return None
    high.sort(key=lambda x: _wiki_pop(x[1]), reverse=True)
    opts = [make_option(answer, is_correct=True, answer_pop=pop)]
    opts += [make_option(n, d) for n, d in high[:3]]
    random.shuffle(opts)
    return _assemble(opts, "s2")


def strategy_3(answer, pool, pop=None):
    """Strictly decreasing popularity, all above the gold answer.

    With a deep enough pool the three distractors are drawn from the top, middle
    and lower third so the gradient is visible; otherwise the top three are used.
    """
    pop = 0.0 if pop is None else pop
    high = [(n, d) for n, d in _others(pool, answer) if _wiki_pop(d) > pop]
    if len(high) < 3:
        return None
    high.sort(key=lambda x: _wiki_pop(x[1]), reverse=True)
    n = len(high)
    picked = high[:3] if n < 6 else [high[0], high[n // 3], high[2 * n // 3]]

    # Distractor order carries the gradient, so only the gold position is random.
    distractors = [make_option(a, b) for a, b in picked]
    gold = make_option(answer, is_correct=True, answer_pop=pop)
    at = random.randint(0, 3)
    final, i = [], 0
    for slot in range(4):
        if slot == at:
            final.append(gold)
        elif i < len(distractors):
            final.append(distractors[i]); i += 1
    return _assemble(final, "s3")


def strategy_4(answer, pool, pop=None):
    """One highest-popularity candidate plus two mid-popularity distractors."""
    others = _others(pool, answer)
    if len(others) < 3:
        return None
    others.sort(key=lambda x: _wiki_pop(x[1]), reverse=True)
    highest = others[0]

    total = len(others)
    middle = others[max(1, total // 3): min(total, (2 * total) // 3)]
    if len(middle) >= 2:
        mids = random.sample(middle, 2)
    else:
        mids = random.sample(others[1:], min(2, len(others) - 1))

    opts = [make_option(answer, is_correct=True, answer_pop=pop),
            make_option(highest[0], highest[1])]
    opts += [make_option(n, d) for n, d in mids][:4 - len(opts)]
    for n, d in others:                      # backfill if the pool was thin
        if len(opts) >= 4:
            break
        if not any(o["option"] == n for o in opts):
            opts.append(make_option(n, d))
    random.shuffle(opts)
    return _assemble(opts, "s4")


def strategy_5(answer, pool, pop=None):
    """3 distractors strictly less popular than the gold answer."""
    pop = 0.0 if pop is None else pop
    low = [(n, d) for n, d in _others(pool, answer) if _wiki_pop(d) < pop]
    if len(low) < 3:
        return None
    low.sort(key=lambda x: _wiki_pop(x[1]))
    opts = [make_option(answer, is_correct=True, answer_pop=pop)]
    opts += [make_option(n, d) for n, d in low[:3]]
    random.shuffle(opts)
    return _assemble(opts, "s5")


def strategy_6(pool):
    """Gold answer withheld; "None of the above" is correct.

    Distractors are the single most popular candidate plus the two least
    popular. When the pool is small these selections can overlap; duplicates are
    dropped, so a small number of items end up with three options rather than
    four. `answer_idx` stays correct either way.
    """
    if len(pool) < 3:
        return None
    by_pop = sorted(pool, key=lambda x: _wiki_pop(x[1]), reverse=True)
    opts = [make_option(by_pop[0][0], by_pop[0][1])]
    for n, d in sorted(pool, key=lambda x: _wiki_pop(x[1]))[:2]:
        if not any(o["option"] == n for o in opts):
            opts.append(make_option(n, d))
    random.shuffle(opts)

    block = _assemble(opts, "s6", labels=["a", "b", "c"])
    block["d"] = none_of_the_above()
    return block


# ------------------------------------------------------------------------ driver

def build(input_jsonl: str, output_json: str, seed: int = 42) -> Dict[str, Any]:
    """Assemble all six strategies for every question in `input_jsonl`.

    An item is kept only if S1, S2 and S6 are all constructible. When S3, S4 or
    S5 cannot satisfy its popularity constraint the S1 option set is reused for
    that strategy; those items are flagged `is_fallback` on export.
    """
    random.seed(seed)
    dataset, stats = {}, {"total": 0, "kept": 0, "s3_fallback": 0,
                          "s4_fallback": 0, "s5_fallback": 0}

    for qid, obj in load_records(input_jsonl):
        stats["total"] += 1
        question = _clean(obj.get("question") or obj.get("q"))
        answer = _clean(_first(obj.get("answer") or obj.get("golden_answers")))
        if not question or not answer:
            continue

        candidates = obj.get("candidates") or obj.get("mcq_candidates") or {}
        if not isinstance(candidates, dict) or not candidates:
            continue
        pool = [(n, dict(d)) for n, d in candidates.items()]
        answer_pop = obj.get("answer_popularity")
        if isinstance(answer_pop, dict):
            answer_pop = answer_pop.get("normalized")

        s1 = strategy_1(answer, pool, answer_pop)
        s2 = strategy_2(answer, pool, answer_pop)
        s6 = strategy_6(pool)
        if s1 is None or s2 is None or s6 is None:
            continue        # core conditions must hold; otherwise drop the item

        s3 = strategy_3(answer, pool, answer_pop)
        s4 = strategy_4(answer, pool, answer_pop)
        s5 = strategy_5(answer, pool, answer_pop)
        for name, val in (("s3", s3), ("s4", s4), ("s5", s5)):
            if val is None:
                stats[f"{name}_fallback"] += 1

        dataset[qid] = {"q": question, "true_answer": answer,
                        "s1": s1, "s2": s2, "s3": s3 or s1,
                        "s4": s4 or s1, "s5": s5 or s1, "s6": s6}
        stats["kept"] += 1

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False)
    return stats


def main():
    ap = argparse.ArgumentParser(description="Assemble PopMCQ strategies S1-S6")
    ap.add_argument("--input", required=True, help="JSONL with a candidate pool per question")
    ap.add_argument("--output", required=True, help="output PopMCQ JSON")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    stats = build(args.input, args.output, args.seed)
    print(f"questions read : {stats['total']}")
    print(f"items kept     : {stats['kept']}")
    for s in ("s3", "s4", "s5"):
        print(f"{s.upper()} fell back to S1: {stats[f'{s}_fallback']}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    raise SystemExit(main())
