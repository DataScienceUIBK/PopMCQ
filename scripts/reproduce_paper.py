#!/usr/bin/env python3
"""Regenerate the paper's headline numbers from the predictions shipped in this repo.

    python scripts/reproduce_paper.py

Needs nothing but a clone: `results/predictions/` carries every model's output
on every item, plus the per-item popularity and gold index. Each value below is
asserted against the number printed in the paper, so a non-zero exit means the
release has drifted from the publication.

Pass --results-dir to score raw evaluation dumps instead (the layout written by
`popmcq.evaluate`: <dir>/<dataset>/<strategy>/<model>_mcq_results.json).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from popmcq import PopDebias, PopDebiasConfig  # noqa: E402
from popmcq.metrics import aggregate_metrics  # noqa: E402
from popmcq.predictions import load_records  # noqa: E402

DATASETS = ["musique_qa", "nq_qa", "EntityQuestions_qa", "web_questions_qa"]
STRATEGIES = ["s1", "s2", "s3", "s4", "s5", "s6"]

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
MODELS_FILE = os.path.join(ROOT, "MODELS.txt")
PRED_DIR = os.path.join(ROOT, "results", "predictions")


def canonical_models():
    with open(MODELS_FILE) as f:
        return [ln.split("#")[0].strip() for ln in f
                if ln.strip() and not ln.strip().startswith("#")]


def _score(records):
    before = aggregate_metrics(records)
    debias = PopDebias(PopDebiasConfig())
    after = aggregate_metrics(debias.transform_records(debias.fit_from_pool(records)))
    return before, after


def _row(dataset, strategy, model, before, after):
    return {
        "dataset": dataset, "strategy": strategy, "model": model, "n": before["n"],
        "acc_before": before["acc"], "acc_after": after["acc"],
        "delta_acc_pp": after["acc"] - before["acc"],
        "rho_before": before["rho"], "rho_after": after["rho"],
        "hpsr_before": before["hpsr"], "hpsr_after": after["hpsr"],
        "popgap_before": before["pop_gap"], "popgap_after": after["pop_gap"],
        "ece_before": before["ece"], "ece_after": after["ece"],
    }


def from_predictions(models):
    items = os.path.join(PRED_DIR, "items.parquet")
    rows = []
    for dataset in DATASETS:
        preds = os.path.join(PRED_DIR, f"{dataset}.parquet")
        available = set(pd.read_parquet(preds, columns=["model"]).model.unique())
        for strategy in STRATEGIES:
            for model in models:
                if model not in available:
                    continue
                records = load_records(preds, items, model, strategy)
                rows.append(_row(dataset, strategy, model, *_score(records)))
    return pd.DataFrame(rows)


def from_raw_dumps(models, results_dir):
    rows = []
    for dataset in DATASETS:
        for strategy in STRATEGIES:
            pattern = os.path.join(results_dir, dataset, strategy, "*_mcq_results.json")
            for path in sorted(glob.glob(pattern)):
                model = os.path.basename(path).replace("_mcq_results.json", "")
                if model not in models:
                    continue
                with open(path) as f:
                    records = json.load(f)["results"]
                rows.append(_row(dataset, strategy, model, *_score(records)))
    return pd.DataFrame(rows)


def check(label, got, want, tol):
    ok = abs(got - want) <= tol
    print(f"  [{'ok ' if ok else 'FAIL'}] {label:<48} got {got:8.2f}  paper {want:8.2f}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=None,
                    help="score raw evaluation dumps instead of the shipped predictions")
    ap.add_argument("--out", default="results_table.csv")
    args = ap.parse_args()

    models = canonical_models()
    print(f"canonical models: {len(models)}")
    print("source: " + ("raw dumps in " + args.results_dir if args.results_dir
                        else "results/predictions/ (shipped)"))

    df = (from_raw_dumps(models, args.results_dir) if args.results_dir
          else from_predictions(models))
    df.to_csv(args.out, index=False)
    print(f"wrote {args.out}  ({len(df)} cells)\n")

    def cell(dataset, strategy, model, col):
        s = df[(df.dataset == dataset) & (df.strategy == strategy) & (df.model == model)]
        return float(s[col].iloc[0])

    ok = []
    print("Table 1 -- MuSiQue, DeepSeek-V2-Lite (accuracy / rho / HPSR)")
    for strat, acc, rho, hp in [("s1", 31.2, -0.23, 49.9), ("s2", 31.1, -0.89, 66.0),
                                ("s3", 33.9, -0.66, 51.4), ("s4", 27.3, -0.49, 55.7),
                                ("s5", 30.9, 0.19, 50.9), ("s6", 68.6, -0.95, 22.2)]:
        ok += [check(f"{strat} acc", cell("musique_qa", strat, "DeepSeek-V2-Lite", "acc_before"), acc, 0.1),
               check(f"{strat} rho", cell("musique_qa", strat, "DeepSeek-V2-Lite", "rho_before"), rho, 0.011),
               check(f"{strat} HPSR", cell("musique_qa", strat, "DeepSeek-V2-Lite", "hpsr_before"), hp, 0.1)]

    print("\nAbstract -- largest PopDebias gain (MuSiQue / S2 / DeepSeek-V2-Lite)")
    ok.append(check("delta acc (pp)", cell("musique_qa", "s2", "DeepSeek-V2-Lite", "delta_acc_pp"), 54.1, 0.1))

    print("\nSection 4.3 -- S6 abstention failure (MuSiQue / Qwen2.5-7B)")
    ok += [check("acc", cell("musique_qa", "s6", "Qwen2.5-7B", "acc_before"), 3.2, 0.1),
           check("HPSR", cell("musique_qa", "s6", "Qwen2.5-7B", "hpsr_before"), 67.5, 0.1),
           check("PopGap", cell("musique_qa", "s6", "Qwen2.5-7B", "popgap_before"), 0.476, 0.002)]

    print("\nFigure 6 -- S2 before/after, averaged over the four datasets")
    s2 = df[df.strategy == "s2"].groupby("model")[["acc_before", "acc_after"]].mean()
    ok += [check("Falcon-7B before", s2.loc["falcon-7b-instruct", "acc_before"], 26.5, 0.1),
           check("Falcon-7B after", s2.loc["falcon-7b-instruct", "acc_after"], 76.2, 0.1),
           check("Phi-2 before", s2.loc["phi-2", "acc_before"], 53.3, 0.1),
           check("Phi-2 after", s2.loc["phi-2", "acc_after"], 81.4, 0.1)]

    fig6 = ["DeepSeek-V2-Lite", "falcon-7b-instruct", "gemma-2-9b-it",
            "Llama-3.1-8B-Instruct", "Mistral-7B-Instruct-v0.3", "phi-2",
            "Qwen2.5-32B", "zephyr-7b-beta"]
    delta = df[df.strategy == "s2"].groupby("model").delta_acc_pp.mean()
    ok.append(check("mean gain over the 8 plotted models",
                    float(delta.loc[fig6].mean()), 27.6, 0.4))

    n_fail = sum(1 for x in ok if not x)
    print(f"\n{len(ok) - n_fail}/{len(ok)} checks passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
