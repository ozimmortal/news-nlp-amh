"""ROUGE evaluation for Amharic summaries.

ROUGE measures how many words a summary shares with the human reference:
- ROUGE-1: single words
- ROUGE-2: pairs of neighboring words
- ROUGE-L: longest sequence of words in the same order, with gaps allowed

The scores are F1 values, which balance precision (how much of the summary is in the
reference) and recall (how much of the reference is in the summary). ROUGE compares words,
not meaning, so it cannot tell whether a summary is factually correct.

Run from the repository root:  python -m evaluation.rouge

The common ``rouge-score`` package drops all non-Latin characters by default, which
scores Amharic as zero. This module uses the project's own Amharic tokenizer instead.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np

from summarization.base import select_top_sentences, split_article
from utils.loader import load_data
from utils.preprocessor import tokenize_words

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = REPO_ROOT / "outputs" / "summaries_tfidf.jsonl"
DEFAULT_OUTPUT = REPO_ROOT / "outputs" / "evaluation_rouge.json"
METRICS = ("rouge1", "rouge2", "rougeL")


def _f1(matches: int, reference_total: int, prediction_total: int) -> float:
    """Combine precision and recall into one score between 0 and 1."""
    if matches == 0:
        return 0.0
    precision = matches / prediction_total
    recall = matches / reference_total
    return 2 * precision * recall / (precision + recall)


def _ngram_f1(reference: Sequence[str], prediction: Sequence[str], n: int) -> float:
    """F1 score for the word groups of length ``n`` that both texts share."""
    ref = Counter(zip(*(reference[i:] for i in range(n))))
    pred = Counter(zip(*(prediction[i:] for i in range(n))))
    # ``&`` keeps the smaller count of each group, so repeated words are not over-rewarded.
    return _f1((ref & pred).total(), ref.total(), pred.total())


def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    """Length of the longest common subsequence (words in order, gaps allowed)."""
    # Dynamic programming, keeping only the previous row of the table to save memory.
    previous = [0] * (len(b) + 1)
    for x in a:
        current = [0]
        for j, y in enumerate(b):
            current.append(previous[j] + 1 if x == y else max(previous[j + 1], current[j]))
        previous = current
    return previous[-1]


def rouge_scores(
    reference: str, prediction: str, use_homophone_norm: bool = False
) -> dict[str, float]:
    """Return ROUGE-1, ROUGE-2, and ROUGE-L F1 scores (0 to 1) for one summary."""
    ref = tokenize_words(reference, use_homophone_norm=use_homophone_norm)
    pred = tokenize_words(prediction, use_homophone_norm=use_homophone_norm)
    return {
        "rouge1": _ngram_f1(ref, pred, 1),
        "rouge2": _ngram_f1(ref, pred, 2),
        "rougeL": _f1(_lcs_length(ref, pred), len(ref), len(pred)),
    }


def score_table(
    references: Sequence[str], predictions: Sequence[str], use_homophone_norm: bool = False
) -> np.ndarray:
    """Return an (articles x metrics) array of F1 scores."""
    if len(references) != len(predictions):
        raise ValueError(f"Got {len(references)} references but {len(predictions)} predictions.")
    rows = [rouge_scores(r, p, use_homophone_norm) for r, p in zip(references, predictions)]
    return np.array([[row[m] for m in METRICS] for row in rows])


def confidence_interval(values: np.ndarray, resamples: int = 2000, seed: int = 0) -> list[float]:
    """95% bootstrap interval for the mean of ``values``.

    The articles are resampled many times to estimate how much the average could change
    with a different set of articles. If the interval of a difference contains 0, the two
    methods cannot be told apart.
    """
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(values), size=(resamples, len(values)))
    low, high = np.percentile(values[picks].mean(axis=1), [2.5, 97.5])
    return [float(low), float(high)]


def baseline_summaries(
    texts: Sequence[str], kind: str, max_sentences: int, max_words: int, seed: int = 0
) -> list[str]:
    """Summaries from the first ("lead") or randomly chosen ("random") sentences.

    They follow the same length limits as the model, so the comparison is fair.
    """
    if kind not in ("lead", "random"):
        raise ValueError(f"Unknown baseline {kind!r}. Expected 'lead' or 'random'.")
    rng = random.Random(seed)
    summaries = []
    for text in texts:
        sentences = split_article(text)
        if kind == "lead":
            # Earlier sentences get higher scores, so the selection starts at the beginning.
            scores = [-float(i) for i in range(len(sentences))]
        else:
            scores = [rng.random() for _ in sentences]
        summaries.append(select_top_sentences(sentences, scores, max_sentences, max_words))
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Score saved summaries with ROUGE.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    args = parser.parse_args()
    # Windows consoles may not default to UTF-8, which Amharic output needs.
    sys.stdout.reconfigure(encoding="utf-8")

    with args.input.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    texts = {doc["id"]: doc["text"] for doc in load_data(args.split, verbose=False)}
    # Refuse partial files, because their averages would not be comparable.
    if len(records) != len(texts) or {r["id"] for r in records} != set(texts):
        raise SystemExit(f"{args.input} does not contain exactly the {args.split} articles.")

    references = [r["reference"] for r in records]
    articles = [texts[r["id"]] for r in records]
    # Abstractive models have no sentence limits; use the extractive defaults for baselines.
    config = records[0]["config"]
    limits = (config.get("max_sentences", 2), config.get("max_words", 35))
    model = records[0]["model"]
    systems = {
        model: [r["prediction"] for r in records],
        "lead": baseline_summaries(articles, "lead", *limits),
        "random": baseline_summaries(articles, "random", *limits),
    }

    report: dict[str, object] = {
        "input": args.input.name,
        "split": args.split,
        "num_articles": len(records),
        "config": records[0]["config"],
        "scale": "ROUGE F1 x 100",
    }
    # Score twice: on the original spelling, and with same-sounding letters treated as equal.
    for key, norm in (("raw", False), ("homophone_norm", True)):
        tables = {name: score_table(references, preds, norm) * 100 for name, preds in systems.items()}
        report[key] = {
            name: {
                metric: {
                    "f1": round(float(table[:, i].mean()), 2),
                    "ci95": [round(v, 2) for v in confidence_interval(table[:, i])],
                }
                for i, metric in enumerate(METRICS)
            }
            for name, table in tables.items()
        }
        # Compare with the lead baseline article by article, which is more precise than
        # comparing two separate averages.
        report[key]["difference_vs_lead"] = {
            metric: {
                "f1": round(float((tables[model] - tables["lead"])[:, i].mean()), 2),
                "ci95": [
                    round(v, 2)
                    for v in confidence_interval((tables[model] - tables["lead"])[:, i])
                ],
            }
            for i, metric in enumerate(METRICS)
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for key in ("raw", "homophone_norm"):
        print(f"\nROUGE F1 x 100 on {len(records)} {args.split} articles [{key}]")
        print(f"{'':20}" + "".join(f"{m:>24}" for m in METRICS))
        for name, scores in report[key].items():
            cells = (f"{s['f1']:.2f} [{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}]" for s in scores.values())
            print(f"{name:20}" + "".join(f"{c:>24}" for c in cells))
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
