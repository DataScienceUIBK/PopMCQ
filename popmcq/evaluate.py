"""Zero-shot MCQ evaluation on PopMCQ.

Scoring protocol (paper Section 3.1): a single forward pass over the prompt,
then a softmax restricted to the next-token ids of the option letters
A/B/C/D. This is the standard max-probability MCQ protocol used by MMLU,
ARC and Zheng et al. (2023). No chat template is applied, including to the
instruction-tuned models, so that every model is scored identically.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)

OPTION_LABELS = ["a", "b", "c", "d"]
ANSWER_LETTERS = ["A", "B", "C", "D"]


def build_prompt(question: str, options: List[Dict[str, Any]]) -> str:
    lines = [f"Question: {question.strip()}", "Options:"]
    for letter, opt in zip(ANSWER_LETTERS, options):
        lines.append(f"{letter}. {opt['option']}")
    lines.append("Answer:")
    return "\n".join(lines) + ""


def resolve_letter_token_ids(tokenizer, n_options: int) -> List[int]:
    """Next-token ids for the answer letters, in the continuation context.

    The prompt ends with "Answer:", so the letter is emitted with a leading
    space. We therefore resolve " A", " B", ... and take the final id. The
    resulting ids must be distinct, otherwise the softmax below is comparing a
    token against itself; we fail loudly rather than silently mis-scoring.
    """
    ids = []
    for letter in ANSWER_LETTERS[:n_options]:
        piece = tokenizer(f" {letter}", add_special_tokens=False).input_ids
        if not piece:
            piece = tokenizer(letter, add_special_tokens=False).input_ids
        if not piece:
            raise ValueError(f"tokenizer produced no ids for option letter {letter!r}")
        ids.append(piece[-1])

    if len(set(ids)) != len(ids):
        raise ValueError(
            f"option letters map to duplicate token ids {ids}; this tokenizer "
            "needs an explicit mapping before its numbers can be trusted"
        )
    return ids


def evaluate_item(model, tokenizer, question_id, question, strategy_data, strategy):
    """Score one (question, strategy) item. Returns None if it has no options."""
    options, correct_idx = [], None
    for label in OPTION_LABELS:
        if label not in strategy_data:
            continue
        opt = strategy_data[label]
        # correct_idx indexes the *position in `options`*, not the a/b/c/d label.
        # 164 S6 items skip a label; indexing by label puts the gold answer past
        # the end of the list and makes the item impossible to score.
        if opt.get("is_correct", False):
            correct_idx = len(options)
        options.append(opt)

    if not options:
        logger.warning("no options for %s/%s", question_id, strategy)
        return None

    prompt = build_prompt(question, options)
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)

    with torch.no_grad():
        logits = model(input_ids=input_ids).logits[:, -1].view(-1)

    letter_ids = resolve_letter_token_ids(tokenizer, len(options))
    probs = F.softmax(logits[letter_ids], dim=-1).float().cpu().numpy()
    predicted_idx = int(np.argmax(probs))

    return {
        "question_id": question_id,
        "strategy": strategy,
        "strategy_description": strategy_data.get("description", ""),
        "question": question,
        "prompt": prompt,
        "options": [
            {
                "label": ANSWER_LETTERS[i],
                "text": o["option"],
                "is_correct": o.get("is_correct", False),
                "wikipedia_popularity": o.get("wikipedia_popularity"),
                "plausibility_score": o.get("plausibility_score"),
                "justification": o.get("justification"),
            }
            for i, o in enumerate(options)
        ],
        "probabilities": probs.tolist(),
        "predicted_answer": ANSWER_LETTERS[predicted_idx],
        "predicted_idx": predicted_idx,
        "correct_answer_idx": correct_idx,
        "is_correct": bool(correct_idx is not None and predicted_idx == correct_idx),
        "model_confidence": float(np.max(probs)),
    }


def evaluate_dataset(model, tokenizer, dataset, strategies, max_questions=None):
    results = []
    qids = list(dataset.keys())
    if max_questions:
        qids = qids[:max_questions]

    for qid in tqdm(qids, desc="items"):
        item = dataset[qid]
        question = item.get("q", "")
        for strategy in strategies:
            if strategy not in item:
                continue
            r = evaluate_item(model, tokenizer, qid, question, item[strategy], strategy)
            if r is not None:
                results.append(r)
    return results


def main():
    ap = argparse.ArgumentParser(description="Evaluate a model on PopMCQ")
    ap.add_argument("--model", required=True, help="HF id or local path")
    ap.add_argument("--data", required=True, nargs="+", help="PopMCQ json file(s)")
    ap.add_argument("--out", default="results", help="output directory")
    ap.add_argument("--strategies", nargs="+",
                    default=["s1", "s2", "s3", "s4", "s5", "s6"])
    ap.add_argument("--max-questions", type=int, default=None)
    ap.add_argument("--dtype", default="bfloat16",
                    choices=["float32", "float16", "bfloat16"])
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    model_name = args.model.rstrip("/").split("/")[-1]
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=getattr(torch, args.dtype),
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    for path in args.data:
        # Strip the extension before the "_mcq" split, otherwise a file that
        # does not follow the *_mcq_* convention (e.g. popmcq.json) yields an
        # output directory with ".json" baked into its name.
        stem = os.path.splitext(os.path.basename(path))[0]
        dataset_name = stem.split("_mcq")[0] or stem
        with open(path, encoding="utf-8") as f:
            dataset = json.load(f)
        logger.info("%s: %d questions", dataset_name, len(dataset))

        results = evaluate_dataset(model, tokenizer, dataset,
                                   args.strategies, args.max_questions)

        for strategy in args.strategies:
            subset = [r for r in results if r["strategy"] == strategy]
            if not subset:
                continue
            out_dir = os.path.join(args.out, dataset_name, strategy)
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"{model_name}_mcq_results.json")
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump({"results": subset, "total_questions": len(subset)}, f)
            logger.info("wrote %s (%d items)", out_path, len(subset))


if __name__ == "__main__":
    main()
