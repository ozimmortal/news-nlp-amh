"""Shared sentence splitting, selection, and saving helpers for extractive summarizers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from utils.preprocessor import segment_sentences, tokenize_words

SENTENCE_END = "።"
# BBC Amharic marks related-story headlines inside the article text with this bullet.
HEADLINE_MARK = "•"


def split_article(text: str) -> list[str]:
    """Split an article into sentences, leaving out related-story headlines.

    - Some BBC articles type the full stop as two wordspaces (``፡፡``), which
      ``segment_sentences`` does not split on. Only a temporary copy is changed.
    - A headline often runs into the next sentence with nothing marking where it ends,
      so any sentence containing ``•`` is dropped whole rather than cut by guesswork.
      They are kept only if the article has no other sentences.
    """
    sentences = segment_sentences(text.replace("፡፡", SENTENCE_END))
    return [s for s in sentences if HEADLINE_MARK not in s] or sentences


def select_top_sentences(
    sentences: Sequence[str],
    scores: Sequence[float],
    max_sentences: int | None = 2,
    max_words: int | None = 35,
    min_sentence_words: int = 5,
) -> str:
    """Pick the best-scoring sentences within the limits and join them in article order.

    - A sentence that would exceed ``max_words`` is skipped and the next best is tried.
    - If no sentence fits, the best one is returned whole, so a summary can exceed
      ``max_words`` but is never empty or cut mid-sentence.
    - Sentences under ``min_sentence_words`` are used only if there are no longer ones.
    - Pass ``None`` to disable ``max_sentences`` or ``max_words``.
    """
    if len(sentences) != len(scores):
        raise ValueError(f"Got {len(sentences)} sentences but {len(scores)} scores.")
    if max_sentences is not None and max_sentences < 1:
        raise ValueError("max_sentences must be at least 1.")

    # Step 1: leave out very short sentences, unless the article has nothing longer.
    lengths = [len(tokenize_words(sentence)) for sentence in sentences]
    eligible = [i for i, n in enumerate(lengths) if n >= max(1, min_sentence_words)]
    if not eligible:
        eligible = [i for i, n in enumerate(lengths) if n > 0]
    if not eligible:
        return ""

    # Step 2: take sentences from best to worst score while they fit the limits.
    # Ties go to the earlier sentence.
    ranked = sorted(eligible, key=lambda i: (-scores[i], i))
    selected: list[int] = []
    seen: set[str] = set()
    total_words = 0
    for i in ranked:
        if max_sentences is not None and len(selected) >= max_sentences:
            break
        if max_words is not None and total_words + lengths[i] > max_words:
            continue
        if sentences[i] in seen:
            continue
        selected.append(i)
        seen.add(sentences[i])
        total_words += lengths[i]

    # Step 3: fall back to the best sentence, then restore the original article order.
    if not selected:
        selected = [ranked[0]]
    return f"{SENTENCE_END} ".join(sentences[i] for i in sorted(selected)) + SENTENCE_END


def save_summaries_jsonl(records: Sequence[dict[str, object]], path: Path | str) -> Path:
    """Save summary records to JSONL (UTF-8, readable Fidel)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return target
