"""Load the released model predictions and join them back to PopMCQ.

`results/predictions/<dataset>.parquet` stores one row per
(model, strategy, question_id) with the model's probability over the options.
Everything else -- option text, popularity, which option is correct -- lives in
the PopMCQ dataset and is joined back here, so the two never drift apart.

    from popmcq.predictions import load_records
    from popmcq.metrics import aggregate_metrics

    recs = load_records("results/predictions/musique_qa.parquet",
                        "data/musique_qa_mcq_hypothesis_FIXED.json",
                        model="DeepSeek-V2-Lite", strategy="s2")
    aggregate_metrics(recs)      # -> acc 31.1, rho -0.89, HPSR 66.0

The records come back in exactly the shape `popmcq.metrics` and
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


def load_records(parquet_path: str, dataset_path: str,
                 model: str, strategy: str) -> List[Dict]:
    """Rebuild full evaluation records by joining predictions to the dataset."""
    with open(dataset_path, encoding="utf-8") as f:
        data = json.load(f)

    df = load_predictions(parquet_path, model, strategy)
    if df.empty:
        raise ValueError(f"no predictions for model={model!r} strategy={strategy!r}")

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
