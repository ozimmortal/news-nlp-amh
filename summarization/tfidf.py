"""TF-IDF extractive summarizer.

How it works:
1. Learn word weights (TF-IDF) from the training articles only, to avoid data leakage.
2. Split each test article into sentences.
3. Score each sentence by how important its words are in the whole article.
4. Optionally favor early sentences, where news articles usually put the main facts.
5. Copy the best sentences, in their original order, within the length limits.

Run from the repository root:  python -m summarization.tfidf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.sparse import csr_matrix

from keyphrases.tfidf import ArticleVectorizer, fit_tfidf_vectorizer, transform_texts
from summarization.base import (
    SENTENCE_END,
    save_summaries_jsonl,
    select_top_sentences,
    split_article,
)
from utils.loader import load_data
from utils.preprocessor import clean_dataset, tokenize_words

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_ROOT / "outputs"
SCORE_MODES = ("mean", "sum")


def score_sentences(
    sentence_matrix: csr_matrix,
    article_vector: csr_matrix,
    score_mode: str = "mean",
) -> np.ndarray:
    """Score each sentence by the article-level TF-IDF weights of its distinct terms.

    Sentence rows are L2-normalized, so averaging their own weights would simply favor
    the shortest sentences. They are used only to tell which terms a sentence contains;
    the weights come from the whole article, which rewards its main topic words.
    """
    if score_mode not in SCORE_MODES:
        raise ValueError(f"Unknown score_mode {score_mode!r}. Expected one of {SCORE_MODES}.")
    # 1 where a sentence contains a term, 0 elsewhere (rows = sentences, columns = terms).
    contains_term = (sentence_matrix > 0).astype(np.float64)
    # For each sentence, add up the article-level weights of the terms it contains.
    totals = (contains_term @ article_vector.T).toarray().ravel()
    if score_mode == "sum":
        return totals
    # In a CSR matrix, differences between row pointers give the number of terms per row.
    # maximum(..., 1) avoids dividing by zero when a sentence has no known terms.
    term_counts = np.diff(contains_term.indptr)
    return totals / np.maximum(term_counts, 1)


def position_weights(num_sentences: int, power: float) -> np.ndarray:
    """Weights that favor early sentences: 1, 1/2^power, 1/3^power, ...

    ``power=0`` ignores position. Larger values move toward simply taking the opening.
    """
    if power < 0:
        raise ValueError("position power must not be negative.")
    return np.arange(1, num_sentences + 1, dtype=np.float64) ** -power


def summarize_documents(
    documents: Sequence[dict[str, str]],
    vectorizer: ArticleVectorizer,
    score_mode: str = "mean",
    max_sentences: int = 2,
    max_words: int = 35,
    min_sentence_words: int = 5,
    position_power: float = 0.0,
) -> list[dict[str, object]]:
    """Summarize articles with a fitted vectorizer and return standardized records.

    ``position_power`` above 0 favors early sentences, and names the model ``tfidf_position``.
    """
    # Saved with every record, so each summary shows the settings that produced it.
    config = {
        "ngram_range": list(vectorizer.ngram_range),
        "use_homophone_norm": vectorizer.use_homophone_norm,
        "score_mode": score_mode,
        "max_sentences": max_sentences,
        "max_words": max_words,
        "min_sentence_words": min_sentence_words,
    }
    if position_power:
        config["position_power"] = position_power
    articles = [split_article(doc["text"]) for doc in documents]
    # Transform everything in one batch, then slice out each article's sentences.
    sentence_matrix = transform_texts(vectorizer, [s for sents in articles for s in sents])
    # Rebuild articles from their sentences so headline words do not affect the scores.
    article_matrix = transform_texts(vectorizer, [SENTENCE_END.join(sents) for sents in articles])

    records: list[dict[str, object]] = []
    # ``start`` and ``end`` mark the rows of the current article in the shared sentence matrix.
    start = 0
    for i, (doc, sentences) in enumerate(zip(documents, articles)):
        end = start + len(sentences)
        scores = score_sentences(sentence_matrix[start:end], article_matrix[i], score_mode)
        scores = scores * position_weights(len(sentences), position_power)
        start = end
        prediction = select_top_sentences(
            sentences,
            scores,
            max_sentences=max_sentences,
            max_words=max_words,
            min_sentence_words=min_sentence_words,
        )
        records.append(
            {
                "id": doc["id"],
                "model": "tfidf_position" if position_power else "tfidf",
                "config": config,
                "reference": doc["summary"],
                "prediction": prediction,
                "num_input_words": len(tokenize_words(doc["text"])),
                "num_pred_words": len(tokenize_words(prediction)),
            }
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize the XL-Sum test split with TF-IDF.")
    parser.add_argument("--score-mode", choices=SCORE_MODES, default="mean")
    parser.add_argument("--max-sentences", type=int, default=2)
    parser.add_argument("--max-words", type=int, default=35)
    parser.add_argument(
        "--position-power",
        type=float,
        default=0.0,
        help="Favor early sentences (0 = ignore position).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Default: outputs/summaries_tfidf.jsonl, or summaries_tfidf_position.jsonl "
        "when --position-power is used.",
    )
    args = parser.parse_args()
    # Windows consoles may not default to UTF-8, which Amharic output needs.
    sys.stdout.reconfigure(encoding="utf-8")

    train_docs = clean_dataset(load_data("train"))
    test_docs = clean_dataset(load_data("test"))
    # Fit on the training split only; the test articles are just transformed.
    vectorizer, _ = fit_tfidf_vectorizer(
        [doc["text"] for doc in train_docs], ngram_range=(1, 1), use_stopwords=True
    )
    records = summarize_documents(
        test_docs,
        vectorizer,
        score_mode=args.score_mode,
        max_sentences=args.max_sentences,
        max_words=args.max_words,
        position_power=args.position_power,
    )
    output = args.output or OUTPUT_DIR / f"summaries_{records[0]['model']}.jsonl"
    path = save_summaries_jsonl(records, output)

    lengths = [r["num_pred_words"] for r in records]
    print(f"\nSaved {len(records)} summaries to {path}")
    print(f"Average num_pred_words: {sum(lengths) / len(lengths):.2f}")
    print(f"Empty predictions: {sum(not r['prediction'] for r in records)}")
    print(f"Over {args.max_words} words: {sum(n > args.max_words for n in lengths)}")
    # Show a few examples, spread evenly over the test split.
    for i in range(0, len(records), max(1, len(records) // 4)):
        record = records[i]
        print(f"\n[{record['id']}]")
        print(f"  Reference : {record['reference']}")
        print(f"  Prediction: {record['prediction']}")


if __name__ == "__main__":
    main()
