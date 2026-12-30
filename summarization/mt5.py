"""Abstractive summarizer using the published mT5 XL-Sum checkpoint (inference only).

How it works:
1. Turn each article into tokens (word pieces) and keep the first 512, the model's limit.
2. Let mT5 write a summary in its own words, using the settings from its model card.
3. Turn the generated tokens back into text and save them in the shared record format.

Limitations: the end of a long article is not read, and the model can state facts that are
not in the article. The ``input_truncated`` field marks the articles that were cut.

Needs ``torch``, ``transformers`` and ``sentencepiece``, and in practice a GPU. Run it on
Colab with ``notebooks/mt5_summarization_colab.ipynb``, or from the repository root with
``python -m summarization.mt5``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

from summarization.base import save_summaries_jsonl
from utils.loader import load_data
from utils.preprocessor import clean_dataset, tokenize_words

MODEL_NAME = "csebuetnlp/mT5_multilingual_XLSum"
# Fixed revision, so results stay repeatable.
MODEL_REVISION = "2437a524effdbadc327ced84595508f1e32025b3"
DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "outputs" / "summaries_mt5.jsonl"

# Settings from the model card and the model's config.json:
# - max_length: longest summary, in tokens
# - num_beams: number of candidate summaries explored in parallel
# - no_repeat_ngram_size: never use the same pair of tokens twice, which avoids loops
# - length_penalty: how strongly summary length affects the choice between candidates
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


def generate_summaries(
    texts: Sequence[str], tokenizer: Any, model: Any, batch_size: int = 16
) -> tuple[list[str], list[bool]]:
    """Summarize texts and report which ones were cut at ``MAX_INPUT_TOKENS``."""
    import torch

    # Replace line breaks and repeated spaces with one space, as the model card does.
    texts = [" ".join(text.split()) for text in texts]
    # Similar lengths together means less padding; results go back in the input order.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    summaries = [""] * len(texts)
    truncated = [False] * len(texts)
    for start in range(0, len(order), batch_size):
        batch = order[start : start + batch_size]
        rows = []
        for i in batch:
            ids = tokenizer.encode(texts[i])
            truncated[i] = len(ids) > MAX_INPUT_TOKENS
            # A cut article must still end with the end-of-text token.
            rows.append(ids[: MAX_INPUT_TOKENS - 1] + [EOS_ID] if truncated[i] else ids)
        # Pad every row to the same length. The mask tells the model to ignore the padding.
        width = max(len(row) for row in rows)
        padding = [width - len(row) for row in rows]
        input_ids = [row + [PAD_ID] * n for row, n in zip(rows, padding)]
        attention_mask = [[1] * len(row) + [0] * n for row, n in zip(rows, padding)]
        # inference_mode turns off training features, which saves memory and time.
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
        # Put each summary back at the position of its article in the input.
        for i, summary in zip(batch, decoded):
            summaries[i] = summary.strip()
        print(f"\r{min(start + batch_size, len(order))}/{len(order)} articles", end="", flush=True)
    print()
    return summaries, truncated


def summarize_documents(
    documents: Sequence[dict[str, str]], tokenizer: Any, model: Any, batch_size: int = 16
) -> list[dict[str, object]]:
    """Summarize articles and return records in the same format as the TF-IDF summarizer."""
    summaries, truncated = generate_summaries(
        [doc["text"] for doc in documents], tokenizer, model, batch_size
    )
    config = {
        "model_name": MODEL_NAME,
        "revision": MODEL_REVISION,
        "max_input_tokens": MAX_INPUT_TOKENS,
        **GENERATION,
    }
    return [
        {
            "id": doc["id"],
            "model": "mt5",
            "config": config,
            "reference": doc["summary"],
            "prediction": summary,
            "num_input_words": len(tokenize_words(doc["text"])),
            "num_pred_words": len(tokenize_words(summary)),
            "input_truncated": cut,
        }
        for doc, summary, cut in zip(documents, summaries, truncated)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize the XL-Sum test split with mT5.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    # Windows consoles may not default to UTF-8, which Amharic output needs.
    sys.stdout.reconfigure(encoding="utf-8")

    documents = clean_dataset(load_data("test"))
    records = summarize_documents(documents, *load_model(), batch_size=args.batch_size)
    path = save_summaries_jsonl(records, args.output)
    print(f"Saved {len(records)} summaries to {path}")


if __name__ == "__main__":
    main()
