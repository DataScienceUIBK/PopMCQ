<div align="center">

# 🎯 PopMCQ &nbsp;·&nbsp; PopDebias

**Large Language Models Systematically Favor Popular Options:<br>Evidence and Mitigation Across MCQs**

Abdelrahman Abdallah · Mohammed Ali · Bhawna Piryani · Mahmoud Abdalla · Adam Jatowt

[![EMNLP 2026](https://img.shields.io/badge/EMNLP-2026%20Main-b31b1b.svg)](https://2026.emnlp.org/)
[![Dataset](https://img.shields.io/badge/🤗%20Dataset-PopMCQ-yellow.svg)](https://huggingface.co/datasets/DataScience-UIBK/PopMCQ)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

</div>

---

## 📌 What this is

LLMs recall facts about famous entities better than obscure ones. **PopMCQ** asks what happens when familiarity and truth *disagree*: it renders the same question six ways, changing only how popular the distractors are, while the question and the correct answer stay fixed.

They disagree often. Under the hardest setting, models pick a popular-but-wrong option **66%** of the time, and correctness correlates with the chosen option's popularity at **ρ = −0.89**.

**PopDebias** fixes most of it at inference time — no fine-tuning, no extra forward passes, label-free at test time. Averaged over 22 models and 4 datasets it lifts S2 accuracy from **43.8% → 75.7%**.

| | 🧩 What it is | 📍 Where |
|---|---|---|
| **PopMCQ** | 73,260 MCQ items — 12,210 questions × 6 strategies | [🤗 Hub](https://huggingface.co/datasets/DataScience-UIBK/PopMCQ) |
| **PopDebias** | training-free popularity-prior correction | [`popmcq/popdebias.py`](popmcq/popdebias.py) |
| **Predictions** | every model's output on every item, self-contained | [`results/predictions/`](results/predictions) |

---

## ⚡ Install

```bash
git clone https://github.com/DataScienceUIBK/PopMCQ.git
cd PopMCQ
pip install -e .
```

Core install needs only `numpy`, `scipy`, `scikit-learn`, `pandas`, `pyarrow`. Add `torch` and `transformers` (`pip install -e ".[eval]"`) only if you want to evaluate new models.

---

## 🚀 Quick start

### Apply PopDebias to your own model

```python
from popmcq import PopDebias, PopDebiasConfig

debias = PopDebias(PopDebiasConfig())
debias.fit(calibration_records)          # small labelled split, once

new_probs, info = debias.transform(probs, popularities)
# info -> {'b': 0.71, 'gamma': 0.79, 'psi': 0.93, 'confidence': 0.33}
```

`probs` is your model's probability vector over the K options; `popularities` are the matching popularity scores. That's the whole interface — one call, `O(K)` per item, no second forward pass.

### Reproduce a paper number without running any model

Every prediction we report is in the repo, so you can go straight to the numbers:

```python
from popmcq import load_records, PopDebias, PopDebiasConfig
from popmcq.metrics import aggregate_metrics

recs = load_records("results/predictions/musique_qa.parquet",
                    "results/predictions/items.parquet",
                    model="DeepSeek-V2-Lite", strategy="s2")

print(aggregate_metrics(recs))                    # acc 31.1 · ρ −0.89 · HPSR 66.0

debias = PopDebias(PopDebiasConfig())
scored = debias.fit_from_pool(recs)
print(aggregate_metrics(debias.transform_records(scored)))   # acc 85.2 · ρ −0.52 · HPSR 11.3
```

### Evaluate a new model

```bash
python -m popmcq.evaluate \
  --model meta-llama/Meta-Llama-3-8B-Instruct \
  --data data/musique_qa_mcq_hypothesis_FIXED.json \
  --strategies s1 s2 s3 s4 s5 s6 \
  --out results/
```

### Verify the whole paper

```bash
python scripts/reproduce_paper.py
# 27/27 checks passed
```

No arguments, no downloads — it runs off the predictions in this repo. Each headline value is asserted against the published one and the script exits non-zero on any drift. Add `--results-dir <dir>` to score your own evaluation dumps instead.

---

## 🧪 The six strategies

Four options each (one correct, three distractors), positions randomized over {A,B,C,D}. `pop(a*)` is the correct answer's popularity, from normalized Wikipedia page views.

| | Strategy | Distractors | Tests |
|---|---|---|---|
| **S1** | 🎲 Baseline | 3 random, unconstrained | reference point |
| **S2** | 🪤 Popular Trap | top-3 most popular, all `> pop(a*)` | maximum popularity pressure |
| **S3** | 📉 Gradient | strictly decreasing, all `> pop(a*)` | fine-grained popularity sensitivity |
| **S4** | ⚔️ Direct Contest | 1 highest-`pop` + 2 medium | one famous competitor |
| **S5** | 🔄 Reverse Control | all `< pop(a*)`, correct answer most popular | **the control** — does the effect flip? |
| **S6** | 🚫 None of the Above | correct = "None of the above" (`pop = 0`) | abstention under pressure |

**S5 carries the argument.** Same questions, same gold answers as S2 — only the distractor popularity changes. Accuracy that drops in S2 and recovers in S5 isolates popularity, not difficulty, as the cause.

---

## 📊 Results

Mean over the 22 models and 4 datasets:

| | S1 | S2 | S3 | S4 | S5 | S6 |
|---|---:|---:|---:|---:|---:|---:|
| **Accuracy** | 42.5 | 43.8 | 42.4 | 40.1 | 43.3 | 14.5 |
| **+ PopDebias** | **49.6** | **75.7** | **64.5** | **55.9** | **45.8** | **25.9** |
| ρ | −0.3 | **−0.9** | −0.8 | −0.6 | **+0.2** | −0.5 |
| ρ + PopDebias | −0.1 | −0.7 | −0.6 | −0.4 | +0.3 | −0.6 |
| HPSR | 46.4 | 53.6 | 49.4 | 48.6 | 55.9 | 56.3 |
| HPSR + PopDebias | 32.5 | **21.6** | 23.9 | 28.7 | 48.8 | 32.6 |

Largest single gain: **+54.1 pp** (MuSiQue · S2 · DeepSeek-V2-Lite, 31.1 → 85.2). Under S5, where popularity already points at the truth, gains shrink to **+2.5 pp** — PopDebias corrects only when popularity and truth conflict.

📁 **Per-model tables** for all 22 models × 4 datasets × 6 strategies: [`results/README.md`](results/README.md)
📁 **Machine-readable:** [`results/popmcq_results.csv`](results/popmcq_results.csv) — 528 rows
📁 **Raw predictions:** [`results/predictions/`](results/predictions) — 1.6 M rows, every model on every item, plus `items.parquet` with per-option popularity and gold index. 13 MB total, and enough to recompute every number in the paper offline.

---

## 🔬 How PopDebias works

Treat the observed distribution as a popularity prior times a popularity-free belief, then divide the prior out:

$$p_i \propto \pi_i \cdot \phi_i \quad\Longrightarrow\quad \phi_i \propto p_i / \pi_i$$

Per item, in one pass:

1. **Estimate bias strength** `b` from five inference-time features — `Var(Pop)`, `max Pop`, `Pop(top-1)`, popularity rank of top-1, confidence. Bias is high when the model is confident on a very popular option and the distractors cluster in popularity.
2. **Down-weight by popularity:** `wᵢ = 1 − b · Pop(oᵢ)/max Pop`, then renormalize.
3. **Temper adaptively:** `γ = clip(1 − β·b·c·ψ, 0, 1)`, where `ψ = 1 − H(r)/log K` measures how concentrated the popularity profile is. Flat popularity or low bias ⇒ `γ ≈ 1` ⇒ output ≈ input.

The regressor for `b` is fit once on a small labelled split (default 10%). **At test time no gold labels are used.** Cost is `O(K)` per item — compare permutation averaging, which needs `K!` forward passes.

---

## 🏗️ Building the dataset from scratch

```bash
python -m popmcq.build_dataset --input candidates.jsonl --output popmcq.json
```

Given a pool of ~20 scored candidate answers per question, strategy assembly is **fully deterministic** — which candidate lands in which strategy follows from the popularity scores alone. No LLM judgment enters, so the manipulation is independent of both the generating model and the evaluated model. See [`popmcq/build_dataset.py`](popmcq/build_dataset.py).

---

## 📂 Layout

```
popmcq/
  popdebias.py       PopDebias — fit / transform / transform_records
  metrics.py         Accuracy · ρ · HPSR · PopGap · ECE
  evaluate.py        zero-shot MCQ evaluation
  build_dataset.py   assemble strategies S1–S6 from a candidate pool
  predictions.py     load released predictions, join back to the dataset
  baselines.py       question-blind baselines · PrideDebias
results/
  README.md          per-model tables, all datasets and strategies
  popmcq_results.csv 528 cells, machine-readable
  predictions/       raw model outputs + items.parquet (popularity, gold index)
scripts/
  reproduce_paper.py asserts every headline number
MODELS.txt           the 22 evaluated models
```

---

## 📏 Metrics

- **Acc** — proportion correct.
- **ρ** — Spearman correlation between correctness and *selected-option* popularity. Negative ⇒ picking popular options goes with being wrong.
- **HPSR** — High-Popularity Selection Rate: share of picks in the top half of the within-item popularity ranking. >50% ⇒ pull toward popular options.
- **PopGap** — `E[Pop(selected) − Pop(correct)]`. Positive ⇒ selecting options more popular than the truth.
- **ECE** — expected calibration error over the top-option probability.

> Under **S6**, ρ is negative by construction — the correct option has `Pop = 0`. Read S6 through accuracy and HPSR.

---

## ⚙️ Evaluation protocol

One forward pass over the prompt, then a softmax restricted to the next-token ids of ` A`/` B`/` C`/` D` — the standard max-probability MCQ protocol used by MMLU and ARC. **No chat template is applied**, including to instruction-tuned models, so all 22 models are scored identically.

---

## 📖 Citation

```bibtex
@inproceedings{abdallah2026popmcq,
  title     = {Large Language Models Systematically Favor Popular Options:
               Evidence and Mitigation Across {MCQ}s},
  author    = {Abdallah, Abdelrahman and Ali, Mohammed and Piryani, Bhawna and
               Abdalla, Mahmoud and Jatowt, Adam},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in
               Natural Language Processing},
  year      = {2026}
}
```

PopMCQ builds on four QA datasets — please cite them too: MuSiQue ([Trivedi et al., 2022](https://aclanthology.org/2022.tacl-1.31/)), Natural Questions ([Kwiatkowski et al., 2019](https://aclanthology.org/Q19-1026/)), EntityQuestions ([Sciavolino et al., 2021](https://aclanthology.org/2021.emnlp-main.496/)), WebQuestions ([Berant et al., 2013](https://aclanthology.org/D13-1160/)).

---

## 📜 License

Code released under the MIT License. The dataset redistributes derivatives of the four source datasets above; see the [dataset card](https://huggingface.co/datasets/DataScience-UIBK/PopMCQ) for per-source attribution.
