"""Abstractive summarizer using the published mT5 XL-Sum checkpoint (inference only).

Supports two input modes:
- ``truncate`` : keep the first 512 tokens (original baseline; cuts 662/719 test articles).
- ``chunk``    : split long articles on sentence boundaries into <=512-token chunks,
                 summarize each chunk, then hierarchically summarize the combined
                 chunk summaries so the entire article is read.

Limitations: even with chunking, abstractive generation can state facts that are not in
the article. Always pair ROUGE with human faithfulness ratings.

Needs ``torch``, ``transformers`` and ``sentencepiece``, and in practice a GPU. Run it on
Colab with ``notebooks/mt5_summarization_colab.ipynb``, or from the repository root with:
    python -m summarization.mt5 --mode truncate
    python -m summarization.mt5 --mode chunk
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

from summarization.base import SENTENCE_END, save_summaries_jsonl, split_article
from utils.loader import load_data
from utils.preprocessor import clean_dataset, tokenize_words

MODEL_NAME = "csebuetnlp/mT5_multilingual_XLSum"
# Fixed revision, so results stay repeatable.
MODEL_REVISION = "2437a524effdbadc327ced84595508f1e32025b3"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
DEFAULT_OUTPUT = OUTPUT_DIR / "summaries_mt5.jsonl"
DEFAULT_CHUNKED_OUTPUT = OUTPUT_DIR / "summaries_mt5_chunked.jsonl"
MODES = ("truncate", "chunk")

# Settings from the model card and the model's config.json:
MAX_INPUT_TOKENS = 512
GENERATION = {"max_length": 84, "num_beams": 4, "no_repeat_ngram_size": 2, "length_penalty": 0.6}
# Token IDs that mT5 reserves for padding and for the end of a text.
PAD_ID, EOS_ID = 0, 1


class SentencePieceTokenizer:
    """Reads the model's own ``spiece.model`` file with the sentencepiece library.

    ``AutoTokenizer`` converts that file first, which fails on Colab when the installed
    protobuf is older than the one sentencepiece was built with.
    """

    def __init__(self, processor: Any) -> None:
        self.processor = processor

    def encode(self, text: str) -> list[int]:
        """Token IDs including the end-of-text token."""
        return self.processor.encode(text) + [EOS_ID]

    def decode(self, ids: Sequence[int]) -> str:
        """Text up to the end-of-text token, without special tokens."""
        ids = list(ids)
        if EOS_ID in ids:
            ids = ids[: ids.index(EOS_ID)]
        return self.processor.decode([i for i in ids if i != PAD_ID])


def load_model(device: str | None = None) -> tuple[Any, Any]:
    """Return the (tokenizer, model) pair, on the GPU if there is one."""
    # Imported here so the rest of the project works without these large packages.
    import sentencepiece
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForSeq2SeqLM

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    vocabulary = hf_hub_download(MODEL_NAME, "spiece.model", revision=MODEL_REVISION)
    tokenizer = SentencePieceTokenizer(sentencepiece.SentencePieceProcessor(model_file=vocabulary))
    # Keep full precision: mT5 is known to overflow in fp16.
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION, dtype=torch.float32
    )
    return tokenizer, model.to(device).eval()


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def _split_long_segment(text: str, tokenizer: Any, max_tokens: int) -> list[str]:
    """Fallback token splitter for a single sentence longer than ``max_tokens``."""
    ids = tokenizer.encode(text)
    if ids and ids[-1] == EOS_ID:
        ids = ids[:-1]
    step = max(1, max_tokens - 1)  # Reserve 1 slot for EOS_ID.
    return [tokenizer.decode(ids[i : i + step]).strip() for i in range(0, len(ids), step) if ids[i : i + step]]


def chunk_text_by_tokens(
    text: str,
    tokenizer: Any,
    max_tokens: int = MAX_INPUT_TOKENS,
    overlap_sentences: int = 0,
) -> list[str]:
    """Split text into chunks of at most ``max_tokens`` (incl. EOS) on sentence boundaries.

    - Uses ``split_article`` so BBC related-story bullets (``•``) are excluded and
      ``፡፡`` is normalized for splitting.
    - Checks exact tokenized chunk lengths (accounts for SentencePiece boundary merges).
    - If a single sentence exceeds ``max_tokens``, falls back to token slicing.
    """
    if max_tokens < 2:
        raise ValueError(f"max_tokens must be at least 2, got {max_tokens}.")
    if overlap_sentences < 0:
        raise ValueError(f"overlap_sentences must not be negative, got {overlap_sentences}.")

    cleaned = _normalize_whitespace(text)
    if not cleaned:
        return []
    if len(tokenizer.encode(cleaned)) <= max_tokens:
        return [cleaned]

    sentences = split_article(cleaned)
    if not sentences:
        return _split_long_segment(cleaned, tokenizer, max_tokens)

    # Restore Ethiopic full stops so sentence boundaries remain clear to mT5.
    units: list[str] = []
    for sent in sentences:
        piece = sent if sent.endswith(SENTENCE_END) else f"{sent}{SENTENCE_END}"
        if len(tokenizer.encode(piece)) <= max_tokens:
            units.append(piece)
        else:
            units.extend(_split_long_segment(piece, tokenizer, max_tokens))

    chunks: list[str] = []
    start = 0
    while start < len(units):
        end = start
        best = ""
        while end < len(units):
            candidate = " ".join(units[start : end + 1])
            if len(tokenizer.encode(candidate)) <= max_tokens:
                best = candidate
                end += 1
            else:
                break
        if not best:
            # Safety guard (units are already <= max_tokens individually).
            best = units[start]
            end = start + 1
        chunks.append(best)
        if end >= len(units):
            break
        # Optional sentence overlap between adjacent chunks; always advance by >= 1.
        next_start = max(start + 1, end - overlap_sentences)
        start = next_start

    return chunks


def _generate_batch_pass(
    texts: Sequence[str],
    tokenizer: Any,
    model: Any,
    batch_size: int = 16,
    max_input_tokens: int = MAX_INPUT_TOKENS,
    show_progress: bool = True,
) -> tuple[list[str], list[bool]]:
    """Run one length-sorted batched generation pass over ``texts``."""
    import torch

    cleaned = [_normalize_whitespace(text) for text in texts]
    order = sorted(range(len(cleaned)), key=lambda i: len(cleaned[i]))
    summaries = [""] * len(cleaned)
    truncated = [False] * len(cleaned)

    for start in range(0, len(order), batch_size):
        batch = order[start : start + batch_size]
        rows = []
        for i in batch:
            ids = tokenizer.encode(cleaned[i])
            truncated[i] = len(ids) > max_input_tokens
            rows.append(ids[: max_input_tokens - 1] + [EOS_ID] if truncated[i] else ids)

        width = max(len(row) for row in rows)
        padding = [width - len(row) for row in rows]
        input_ids = [row + [PAD_ID] * n for row, n in zip(rows, padding)]
        attention_mask = [[1] * len(row) + [0] * n for row, n in zip(rows, padding)]

        with torch.inference_mode():
            output = model.generate(
                input_ids=torch.tensor(input_ids, device=model.device),
                attention_mask=torch.tensor(attention_mask, device=model.device),
                decoder_start_token_id=PAD_ID,
                pad_token_id=PAD_ID,
                eos_token_id=EOS_ID,
                **GENERATION,
            )
        decoded = [tokenizer.decode(row) for row in output.tolist()]
        for i, summary in zip(batch, decoded):
            summaries[i] = summary.strip()
        if show_progress:
            print(f"\r{min(start + batch_size, len(order))}/{len(order)} items", end="", flush=True)
    if show_progress and order:
        print()
    return summaries, truncated


def generate_summaries(
    texts: Sequence[str],
    tokenizer: Any,
    model: Any,
    batch_size: int = 16,
    max_input_tokens: int = MAX_INPUT_TOKENS,
) -> tuple[list[str], list[bool]]:
    """Summarize texts in ``truncate`` mode and report which ones were cut."""
    return _generate_batch_pass(texts, tokenizer, model, batch_size, max_input_tokens)


def generate_chunked_summaries(
    texts: Sequence[str],
    tokenizer: Any,
    model: Any,
    batch_size: int = 16,
    max_input_tokens: int = MAX_INPUT_TOKENS,
    overlap_sentences: int = 0,
    max_passes: int = 3,
    _pass_fn: Callable[[Sequence[str]], tuple[list[str], list[bool]]] | None = None,
) -> tuple[list[str], list[bool], list[int]]:
    """Hierarchically summarize long articles using sentence-boundary chunking.

    Returns ``(summaries, truncated_flags, initial_chunk_counts)``.
    ``_pass_fn`` allows unit testing the orchestration without loading PyTorch/mT5.
    """
    run_pass = _pass_fn or (
        lambda batch: _generate_batch_pass(batch, tokenizer, model, batch_size, max_input_tokens)
    )

    current_texts = [_normalize_whitespace(t) for t in texts]
    initial_chunks = [
        chunk_text_by_tokens(t, tokenizer, max_input_tokens, overlap_sentences)
        for t in current_texts
    ]
    chunk_counts = [len(c) for c in initial_chunks]

    # Separate short single-chunk docs from multi-chunk docs so short docs take 1 pass.
    final_summaries = [""] * len(texts)
    final_truncated = [False] * len(texts)
    pending_indices = list(range(len(texts)))
    pending_chunks = initial_chunks

    for pass_idx in range(max_passes):
        flat_chunks: list[str] = []
        slices: list[tuple[int, int]] = []
        for chunks in pending_chunks:
            s = len(flat_chunks)
            flat_chunks.extend(chunks)
            slices.append((s, len(flat_chunks)))

        if pass_idx > 0:
            print(f"Chunked summarization reduce pass {pass_idx + 1} ({len(flat_chunks)} chunks)...")
        elif len(flat_chunks) > len(pending_indices):
            print(f"Chunked summarization pass 1 ({len(flat_chunks)} chunks for {len(pending_indices)} articles)...")

        chunk_summaries, chunk_truncated = run_pass(flat_chunks)

        next_pending: list[int] = []
        next_chunks: list[list[str]] = []

        for doc_idx, (s, e) in zip(pending_indices, slices):
            parts = [p.strip() for p in chunk_summaries[s:e] if p.strip()]
            was_cut = any(chunk_truncated[s:e])
            if e - s <= 1:
                final_summaries[doc_idx] = parts[0] if parts else ""
                final_truncated[doc_idx] = was_cut
                continue

            combined = " ".join(parts)
            rechunked = chunk_text_by_tokens(combined, tokenizer, max_input_tokens, overlap_sentences=0)
            if pass_idx == max_passes - 1 or not rechunked:
                # Last allowed pass: summarize combined text directly (even if truncated).
                next_pending.append(doc_idx)
                next_chunks.append([combined])
            else:
                next_pending.append(doc_idx)
                next_chunks.append(rechunked)

        pending_indices = next_pending
        pending_chunks = next_chunks
        if not pending_indices:
            break

    # If max_passes was reached while some docs still needed a final merge, run 1 final pass.
    if pending_indices:
        merged_texts = [" ".join(chunks) for chunks in pending_chunks]
        merged_sums, merged_cuts = run_pass(merged_texts)
        for doc_idx, summary, was_cut in zip(pending_indices, merged_sums, merged_cuts):
            final_summaries[doc_idx] = summary.strip()
            final_truncated[doc_idx] = was_cut

    return final_summaries, final_truncated, chunk_counts


def summarize_documents(
    documents: Sequence[dict[str, str]],
    tokenizer: Any,
    model: Any,
    batch_size: int = 16,
    mode: str = "truncate",
    max_input_tokens: int = MAX_INPUT_TOKENS,
    overlap_sentences: int = 0,
) -> list[dict[str, object]]:
    """Summarize articles and return standardized records (truncate or chunk mode)."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}. Expected one of {MODES}.")

    texts = [doc["text"] for doc in documents]
    if mode == "chunk":
        summaries, truncated, chunk_counts = generate_chunked_summaries(
            texts,
            tokenizer,
            model,
            batch_size=batch_size,
            max_input_tokens=max_input_tokens,
            overlap_sentences=overlap_sentences,
        )
        model_name = "mt5_chunked"
    else:
        summaries, truncated = generate_summaries(
            texts, tokenizer, model, batch_size=batch_size, max_input_tokens=max_input_tokens
        )
        chunk_counts = [1] * len(documents)
        model_name = "mt5"

    config: dict[str, object] = {
        "model_name": MODEL_NAME,
        "revision": MODEL_REVISION,
        "mode": mode,
        "max_input_tokens": max_input_tokens,
        **GENERATION,
    }
    if mode == "chunk":
        config["overlap_sentences"] = overlap_sentences

    return [
        {
            "id": doc["id"],
            "model": model_name,
            "config": config,
            "reference": doc["summary"],
            "prediction": summary,
            "num_input_words": len(tokenize_words(doc["text"])),
            "num_pred_words": len(tokenize_words(summary)),
            "input_truncated": cut,
            "num_chunks": n_chunks,
        }
        for doc, summary, cut, n_chunks in zip(documents, summaries, truncated, chunk_counts)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize the XL-Sum test split with mT5.")
    parser.add_argument("--mode", choices=MODES, default="truncate")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-input-tokens", type=int, default=MAX_INPUT_TOKENS)
    parser.add_argument(
        "--overlap-sentences",
        type=int,
        default=0,
        help="Overlapping sentences between adjacent chunks (chunk mode only).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of test articles (useful for smoke testing).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Default: outputs/summaries_mt5.jsonl (truncate) or summaries_mt5_chunked.jsonl (chunk).",
    )
    args = parser.parse_args()
    # Windows consoles may not default to UTF-8, which Amharic output needs.
    sys.stdout.reconfigure(encoding="utf-8")

    documents = clean_dataset(load_data("test"))
    if args.limit is not None:
        documents = documents[: args.limit]
    records = summarize_documents(
        documents,
        *load_model(),
        batch_size=args.batch_size,
        mode=args.mode,
        max_input_tokens=args.max_input_tokens,
        overlap_sentences=args.overlap_sentences,
    )
    default_out = DEFAULT_CHUNKED_OUTPUT if args.mode == "chunk" else DEFAULT_OUTPUT
    path = save_summaries_jsonl(records, args.output or default_out)
    n_trunc = sum(1 for r in records if r["input_truncated"])
    avg_chunks = sum(int(r["num_chunks"]) for r in records) / max(1, len(records))
    print(
        f"Saved {len(records)} summaries ({args.mode}) to {path} "
        f"(truncated={n_trunc}, avg_chunks={avg_chunks:.2f})"
    )


if __name__ == "__main__":
    main()
