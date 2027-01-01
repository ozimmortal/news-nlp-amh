"""KeyBERT keyphrase extraction with multilingual LaBSE embeddings.

How it works:
1. Generate candidate phrases of 1 to 3 words, and keep those that TF-IDF could also choose.
2. Turn the article and every candidate into vectors with LaBSE. Texts with a similar
   meaning get similar vectors.
3. Rank the candidates by similarity to the article.
4. Re-rank them with maximal marginal relevance (MMR), which avoids near-identical phrases.
5. Remove overlapping phrases and keep the top 8.

The ranking is written out here instead of using the ``keybert`` package, so it can share
candidates and overlap filtering with the TF-IDF extractor.

Needs ``sentence-transformers``. A GPU makes it much faster but is not required. Run it on
Colab with ``notebooks/keybert_keyphrases_colab.ipynb``, or from the repository root with
``python -m keyphrases.keybert``.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from keyphrases.candidates import filter_overlapping_keyphrases, generate_candidates
from keyphrases.tfidf import save_keyphrases_jsonl
from utils.loader import load_data
from utils.preprocessor import clean_dataset, clean_text, segment_sentences

MODEL_NAME = "sentence-transformers/LaBSE"
# Fixed revision, so results stay repeatable.
MODEL_REVISION = "836121a0533e5664b21c7aacc5d22951f2b8b25b"
# The same limits as the TF-IDF extractor, so both methods choose from the same phrases.
MIN_DF, MAX_DF = 2, 0.95
DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "outputs" / "keyphrases_keybert.jsonl"


def load_encoder(device: str | None = None) -> Any:
    """Return the LaBSE sentence encoder, on the GPU if there is one."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME, revision=MODEL_REVISION, device=device)


def split_passages(text: str, sentences_per_passage: int = 3) -> list[str]:
    """Split an article into short passages, because LaBSE reads at most 256 tokens."""
    sentences = segment_sentences(text)
    return [
        " ".join(sentences[i : i + sentences_per_passage])
        for i in range(0, len(sentences), sentences_per_passage)
    ]


def find_known_phrases(
    train_texts: Sequence[str],
    documents: Sequence[dict[str, str]],
    ngram_range: tuple[int, int] = (1, 3),
) -> set[str]:
    """Return the documents' candidates that TF-IDF could also choose.

    A phrase must appear in at least ``MIN_DF`` training articles. This removes most
    accidental word sequences, such as half sentences.
    """
    # Count only phrases that occur in the documents; counting all training phrases
    # would need far more memory.
    wanted = {p for doc in documents for p in generate_candidates(doc["text"], ngram_range)}
    article_counts: Counter[str] = Counter()
    for text in train_texts:
        # Count each phrase at most once per article, strictly within sentence boundaries
        # to match generate_candidates().
        found: set[str] = set()
        for sentence in segment_sentences(text):
            words = clean_text(sentence).split()
            for n in range(ngram_range[0], ngram_range[1] + 1):
                for i in range(len(words) - n + 1):
                    phrase = " ".join(words[i : i + n])
                    if phrase in wanted:
                        found.add(phrase)
        article_counts.update(found)
    most = MAX_DF * len(train_texts)
    return {phrase for phrase, count in article_counts.items() if MIN_DF <= count <= most}


def mmr_order(
    relevance: np.ndarray, vectors: np.ndarray, diversity: float, limit: int
) -> list[int]:
    """Order phrases by relevance minus similarity to the phrases already chosen.

    Each step picks the phrase with the highest
    ``(1 - diversity) * relevance - diversity * similarity to the closest chosen phrase``.
    ``diversity=0`` ranks by relevance alone; higher values give more varied phrases.
    """
    remaining = np.ones(len(relevance), dtype=bool)
    closest = np.zeros(len(relevance))
    order: list[int] = []
    for _ in range(min(limit, len(relevance))):
        scores = (1 - diversity) * relevance - diversity * closest
        scores[~remaining] = -np.inf
        best = int(np.argmax(scores))
        order.append(best)
        remaining[best] = False
        # For every phrase, remember its similarity to the closest phrase chosen so far.
        similarity = vectors @ vectors[best]
        closest = similarity if len(order) == 1 else np.maximum(closest, similarity)
    return order


class KeyBERTExtractor:
    """Keyphrase extractor with the same output format as ``TfIdf_KeyphraseExtractor``.

    - ``known_phrases``: phrases allowed as keyphrases (see ``find_known_phrases``);
      ``None`` allows every candidate.
    - ``diversity``: 0 prefers relevance, 1 prefers variety.
    - ``pool_size``: how many of the most relevant candidates take part in the MMR step.
    - ``batch_size``: phrases encoded at once; lower it if memory runs out.
    """

    def __init__(
        self,
        encoder: Any,
        known_phrases: set[str] | None = None,
        ngram_range: tuple[int, int] = (1, 3),
        diversity: float = 0.5,
        pool_size: int = 100,
        batch_size: int = 256,
    ) -> None:
        if not 0 <= diversity <= 1:
            raise ValueError(f"diversity must be between 0 and 1, got {diversity}.")
        self.encoder = encoder
        self.known_phrases = known_phrases
        self.ngram_range = ngram_range
        self.diversity = diversity
        self.pool_size = pool_size
        self.batch_size = batch_size

    def _encode(self, texts: Sequence[str], batch_size: int | None = None) -> np.ndarray:
        return self.encoder.encode(
            list(texts),
            batch_size=batch_size or self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def _select(
        self,
        candidates: Sequence[str],
        vectors: np.ndarray,
        document: np.ndarray,
        top_k: int,
        overlap_threshold: float,
    ) -> list[dict[str, object]]:
        # The vectors have length 1, so the dot product is the cosine similarity.
        relevance = vectors @ document
        # Only the most relevant phrases compete, so diversity cannot bring in unrelated ones.
        pool = np.argsort(-relevance, kind="stable")[: self.pool_size]
        order = mmr_order(relevance[pool], vectors[pool], self.diversity, len(pool))
        ranked = [(candidates[pool[i]], float(relevance[pool[i]])) for i in order]
        return filter_overlapping_keyphrases(
            ranked, top_k=top_k, overlap_threshold=overlap_threshold
        )

    def extract_batch(
        self,
        documents: Sequence[dict[str, str]],
        top_k: int = 8,
        overlap_threshold: float = 0.6,
        model_name: str = "keybert",
        documents_per_step: int = 32,
    ) -> list[dict[str, object]]:
        """Extract keyphrases for a list of article dicts."""
        config = {
            "model_name": MODEL_NAME,
            "revision": MODEL_REVISION,
            "ngram_range": list(self.ngram_range),
            "min_df": MIN_DF if self.known_phrases is not None else None,
            "max_df": MAX_DF if self.known_phrases is not None else None,
            "diversity": self.diversity,
            "pool_size": self.pool_size,
            "top_k": top_k,
            "overlap_threshold": overlap_threshold,
        }
        records: list[dict[str, object]] = []
        # Many phrases appear in several articles, so remember the vectors already computed.
        vectors: dict[str, np.ndarray] = {}
        for start in range(0, len(documents), documents_per_step):
            step = documents[start : start + documents_per_step]
            candidates = [generate_candidates(d["text"], self.ngram_range) for d in step]
            if self.known_phrases is not None:
                candidates = [[p for p in group if p in self.known_phrases] for group in candidates]
            passages = [split_passages(d["text"]) for d in step]
            # Phrases and passages go in separate batches: together, every short phrase
            # would be padded to the length of a passage, which is very slow without a GPU.
            for groups, batch_size in ((candidates, self.batch_size), (passages, 16)):
                texts = dict.fromkeys(text for group in groups for text in group)
                new = [text for text in texts if text not in vectors]
                if new:
                    vectors.update(zip(new, self._encode(new, batch_size)))
            for doc, phrases, parts in zip(step, candidates, passages):
                keyphrases: list[dict[str, object]] = []
                if phrases:
                    # The article vector is the average of its passage vectors,
                    # scaled back to length 1.
                    document = np.mean([vectors[p] for p in parts], axis=0)
                    document = document / np.linalg.norm(document)
                    keyphrases = self._select(
                        phrases,
                        np.stack([vectors[p] for p in phrases]),
                        document,
                        top_k,
                        overlap_threshold,
                    )
                records.append(
                    {"id": doc["id"], "model": model_name, "config": config, "keyphrases": keyphrases}
                )
            print(f"\r{len(records)}/{len(documents)} articles", end="", flush=True)
        print()
        return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract KeyBERT keyphrases from the test split.")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--diversity", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    # Windows consoles may not default to UTF-8, which Amharic output needs.
    sys.stdout.reconfigure(encoding="utf-8")

    documents = clean_dataset(load_data("test"))
    train_texts = [doc["text"] for doc in clean_dataset(load_data("train"))]
    known_phrases = find_known_phrases(train_texts, documents)
    extractor = KeyBERTExtractor(load_encoder(), known_phrases, diversity=args.diversity)
    records = extractor.extract_batch(documents, top_k=args.top_k)
    path = save_keyphrases_jsonl(records, args.output)
    print(f"Saved {len(records)} records to {path}")


if __name__ == "__main__":
    main()
