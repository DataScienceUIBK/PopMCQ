"""Load the released model predictions and join them back to PopMCQ.

`results/predictions/<dataset>.parquet` stores one row per
(model, strategy, question_id) with the model's probability over the options.
Everything else -- option text, popularity, which option is correct -- lives in
the PopMCQ dataset and is joined back here, so the two never drift apart.

    from popmcq.predictions import load_records
    from popmcq.metrics import aggregate_metrics

    recs = load_records("results/predictions/musique_qa.parquet",
                        "results/predictions/items.parquet",
                        model="DeepSeek-V2-Lite", strategy="s2")
    aggregate_metrics(recs)      # -> acc 31.1, rho -0.89, HPSR 66.0

The second argument may be either:

* ``items.parquet`` -- shipped in this repo, carrying per-option popularity and
  the gold index for every item. Everything the metrics and PopDebias need, so
  the paper reproduces from a bare clone with no extra downloads. Option *text*
  is not included.
* the PopMCQ dataset JSON -- adds the question and option strings, for when you
  want to inspect items rather than only score them.

Either way the records come back in exactly the shape `popmcq.metrics` and
`popmcq.popdebias` expect, so anything that works on a fresh evaluation works
on the released predictions too.
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

__all__ = ["load_predictions", "load_records"]

LABELS = ["a", "b", "c", "d"]
LETTERS = ["A", "B", "C", "D"]
PROB_COLS = ["p_A", "p_B", "p_C", "p_D"]


def load_predictions(parquet_path: str, model: Optional[str] = None,
                     strategy: Optional[str] = None) -> pd.DataFrame:
    """Raw prediction rows, optionally filtered by model and/or strategy."""
    df = pd.read_parquet(parquet_path)
    if model is not None:
        df = df[df.model == model]
    if strategy is not None:
        df = df[df.strategy == strategy]
    return df.reset_index(drop=True)


POP_COLS = ["pop_A", "pop_B", "pop_C", "pop_D"]


def _records_from_items(df, items_path: str, strategy: str) -> List[Dict]:
    """Join predictions against the shipped items table (popularity + gold index)."""
    items = pd.read_parquet(items_path)
    items = items[items.strategy == strategy].set_index("question_id")

    records = []
    for row in df.itertuples(index=False):
        if row.question_id not in items.index:
            continue
        it = items.loc[row.question_id]
        if isinstance(it, pd.DataFrame):        # same id in several datasets
            it = it.iloc[0]

        k = int(row.n_options)
        probs = [float(getattr(row, c)) for c in PROB_COLS[:k]]
        pops = [float(it[c]) for c in POP_COLS[:k]]
        correct_idx = int(it["answer_idx"])

        records.append({
            "question_id": row.question_id,
            "strategy": strategy,
            "options": [
                {"label": LETTERS[i], "text": None, "is_correct": i == correct_idx,
                 "wikipedia_popularity": pops[i]}
                for i in range(k)
            ],
            "probabilities": probs,
            "predicted_idx": int(np.argmax(probs)),
            "correct_answer_idx": correct_idx,
            "model_confidence": float(np.max(probs)),
        })
    return records


def _records_from_dataset(df, dataset_path: str, strategy: str) -> List[Dict]:
    """Join predictions against the PopMCQ dataset JSON (adds question/option text)."""
    with open(dataset_path, encoding="utf-8") as f:
        data = json.load(f)

    records = []
    for row in df.itertuples(index=False):
        item = data.get(row.question_id)
        if item is None or strategy not in item:
            continue
        block = item[strategy]

        options, correct_idx = [], None
        for label in LABELS:
            if label not in block:
                continue
            opt = block[label]
            if opt.get("is_correct", False):
                correct_idx = len(options)
            options.append(opt)

        k = int(row.n_options)
        probs = [float(getattr(row, c)) for c in PROB_COLS[:k]]

        records.append({
            "question_id": row.question_id,
            "strategy": strategy,
            "question": item.get("q", ""),
            "options": [
                {
                    "label": LETTERS[i],
                    "text": o["option"],
                    "is_correct": o.get("is_correct", False),
                    "wikipedia_popularity": o.get("wikipedia_popularity"),
                    "plausibility_score": o.get("plausibility_score"),
                    "justification": o.get("justification"),
                }
                for i, o in enumerate(options)
            ],
            "probabilities": probs,
            "predicted_idx": int(np.argmax(probs)),
            "correct_answer_idx": correct_idx,
            "model_confidence": float(np.max(probs)),
        })
    return records


def load_records(parquet_path: str, source: str,
                 model: str, strategy: str) -> List[Dict]:
    """Rebuild evaluation records by joining predictions to `source`.

    `source` is either the shipped `items.parquet` (popularity + gold index,
    enough for every metric and for PopDebias) or the PopMCQ dataset JSON
    (adds question and option text). The file extension selects which.
    """
    df = load_predictions(parquet_path, model, strategy)
    if df.empty:
        raise ValueError(f"no predictions for model={model!r} strategy={strategy!r}")

    if str(source).endswith(".parquet"):
        return _records_from_items(df, source, strategy)
    return _records_from_dataset(df, source, strategy)
