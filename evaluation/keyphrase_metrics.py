"""Keyphrase extraction evaluation (Precision, Recall, and F1).

Compares predicted keyphrases against the manually annotated gold phrases in
``annotations/keyphrase_annotation_template.jsonl``.

Reports two matching modes, both under raw and homophone-normalized text:
- ``exact``   : normalized predicted phrase equals normalized gold phrase.
- ``relaxed`` : greedy 1-to-1 matching allowing substring containment (with
                minimum length/ratio guards) or token Jaccard >= 0.5, so slight
                Amharic morphological/boundary differences still count honestly.

Each predicted phrase and each gold phrase can match at most once per article,
preventing duplicate/variant predictions from inflating Recall above 1.

Run from the repository root:
    python -m evaluation.keyphrase_metrics
    python -m evaluation.keyphrase_metrics --inputs outputs/keyphrases_tfidf.jsonl outputs/keyphrases_keybert.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from evaluation.rouge import confidence_interval
from utils.preprocessor import clean_text

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ANNOTATIONS = REPO_ROOT / "annotations" / "keyphrase_annotation_template.jsonl"
DEFAULT_OUTPUT = REPO_ROOT / "outputs" / "evaluation_keyphrases.json"
DEFAULT_CANDIDATE_INPUTS = (
    REPO_ROOT / "outputs" / "keyphrases_tfidf.jsonl",
    REPO_ROOT / "outputs" / "keyphrases_tfidf_hnorm.jsonl",
    REPO_ROOT / "outputs" / "keyphrases_keybert.jsonl",
)


def normalize_phrase(phrase: str, use_homophone_norm: bool = False) -> str:
    """Clean punctuation, collapse whitespace, and optionally fold Amharic homophones."""
    return clean_text(phrase, use_homophone_norm=use_homophone_norm)


def _dedup_normalized(phrases: Sequence[str], use_homophone_norm: bool) -> list[str]:
    """Normalize phrases and drop empties/duplicates while preserving order."""
    seen: set[str] = set()
    out: list[str] = []
    for phrase in phrases:
        norm = normalize_phrase(phrase, use_homophone_norm=use_homophone_norm)
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


def _prf(matched: int, num_pred: int, num_gold: int) -> tuple[float, float, float]:
    """Compute (precision, recall, f1) in [0, 1]."""
    precision = matched / num_pred if num_pred else 0.0
    recall = matched / num_gold if num_gold else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return precision, recall, f1


def _pair_relaxed_score(
    pred: str,
    gold: str,
    jaccard_threshold: float = 0.5,
    min_sub_len: int = 3,
    min_len_ratio: float = 0.4,
) -> float:
    """Return a positive match score if ``pred`` and ``gold`` match loosely, else 0.0."""
    if pred == gold:
        return 2.0  # Prioritize exact matches during 1-to-1 assignment.

    p_tokens = set(pred.split())
    g_tokens = set(gold.split())
    union = p_tokens | g_tokens
    jaccard = (len(p_tokens & g_tokens) / len(union)) if union else 0.0
    if jaccard >= jaccard_threshold:
        return 1.0 + jaccard

    shorter, longer = (pred, gold) if len(pred) <= len(gold) else (gold, pred)
    if (
        len(shorter) >= min_sub_len
        and (len(shorter) / len(longer)) >= min_len_ratio
        and shorter in longer
    ):
        return len(shorter) / len(longer)

    return 0.0


def match_keyphrases(
    predicted: Sequence[str],
    gold: Sequence[str],
    mode: str = "exact",
    use_homophone_norm: bool = False,
    jaccard_threshold: float = 0.5,
    min_sub_len: int = 3,
    min_len_ratio: float = 0.4,
) -> dict[str, object]:
    """Match predicted vs. gold keyphrases for a single article (1-to-1)."""
    if mode not in ("exact", "relaxed"):
        raise ValueError(f"Unknown mode {mode!r}. Expected 'exact' or 'relaxed'.")

    norm_pred = _dedup_normalized(predicted, use_homophone_norm)
    norm_gold = _dedup_normalized(gold, use_homophone_norm)
    pairs: list[tuple[str, str]] = []

    if mode == "exact":
        gold_set = set(norm_gold)
        for p in norm_pred:
            if p in gold_set:
                pairs.append((p, p))
    else:
        candidates: list[tuple[float, int, int]] = []
        for pi, p in enumerate(norm_pred):
            for gi, g in enumerate(norm_gold):
                score = _pair_relaxed_score(
                    p, g, jaccard_threshold=jaccard_threshold,
                    min_sub_len=min_sub_len, min_len_ratio=min_len_ratio,
                )
                if score > 0.0:
                    candidates.append((score, pi, gi))
        # Greedy highest-score 1-to-1 assignment (exact matches first).
        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
        used_p: set[int] = set()
        used_g: set[int] = set()
        for _, pi, gi in candidates:
            if pi in used_p or gi in used_g:
                continue
            used_p.add(pi)
            used_g.add(gi)
            pairs.append((norm_pred[pi], norm_gold[gi]))

    precision, recall, f1 = _prf(len(pairs), len(norm_pred), len(norm_gold))
    return {
        "matched": len(pairs),
        "num_pred": len(norm_pred),
        "num_gold": len(norm_gold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pairs": pairs,
    }


def evaluate_predictions(
    gold_by_id: dict[str, list[str]],
    preds_by_id: dict[str, list[str]],
    mode: str = "exact",
    use_homophone_norm: bool = False,
) -> dict[str, object]:
    """Evaluate predictions across all annotated articles (macro + micro P/R/F1 x 100)."""
    article_ids = [doc_id for doc_id in gold_by_id if doc_id in preds_by_id]
    if not article_ids:
        raise ValueError("No overlapping article IDs between annotations and predictions.")

    per_article = []
    total_matched = 0
    total_pred = 0
    total_gold = 0

    for doc_id in article_ids:
        res = match_keyphrases(
            preds_by_id[doc_id],
            gold_by_id[doc_id],
            mode=mode,
            use_homophone_norm=use_homophone_norm,
        )
        per_article.append({"id": doc_id, **res})
        total_matched += res["matched"]
        total_pred += res["num_pred"]
        total_gold += res["num_gold"]

    micro_p, micro_r, micro_f1 = _prf(total_matched, total_pred, total_gold)
    p_arr = np.array([r["precision"] * 100 for r in per_article])
    r_arr = np.array([r["recall"] * 100 for r in per_article])
    f_arr = np.array([r["f1"] * 100 for r in per_article])

    return {
        "num_articles": len(article_ids),
        "total_matched": total_matched,
        "total_predicted": total_pred,
        "total_gold": total_gold,
        "macro": {
            "precision": round(float(p_arr.mean()), 2),
            "precision_ci95": [round(v, 2) for v in confidence_interval(p_arr)],
            "recall": round(float(r_arr.mean()), 2),
            "recall_ci95": [round(v, 2) for v in confidence_interval(r_arr)],
            "f1": round(float(f_arr.mean()), 2),
            "f1_ci95": [round(v, 2) for v in confidence_interval(f_arr)],
        },
        "micro": {
            "precision": round(micro_p * 100, 2),
            "recall": round(micro_r * 100, 2),
            "f1": round(micro_f1 * 100, 2),
        },
        "per_article": per_article,
    }


def load_annotations(path: Path) -> dict[str, list[str]]:
    """Load gold keyphrases keyed by article ID."""
    gold: dict[str, list[str]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} line {line_no}: {exc}") from exc
            phrases = record.get("gold_keyphrases") or []
            if phrases:
                gold[str(record["id"])] = [str(p) for p in phrases]
    return gold


def load_predictions(path: Path) -> tuple[str, dict[str, list[str]]]:
    """Load predicted keyphrases keyed by article ID and return (model_name, preds)."""
    preds: dict[str, list[str]] = {}
    model_name = path.stem
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            record = json.loads(raw)
            model_name = str(record.get("model", model_name))
            items = record.get("keyphrases") or []
            preds[str(record["id"])] = [
                str(item["phrase"]) if isinstance(item, dict) else str(item)
                for item in items
            ]
    return model_name, preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate keyphrase extraction with P/R/F1.")
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument(
        "--inputs",
        type=Path,
        nargs="*",
        help="Prediction JSONL files. Defaults to all existing standard outputs/*.jsonl files.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--show-samples",
        type=int,
        default=3,
        help="Number of sample articles to print with matched/missed phrases.",
    )
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    gold_by_id = load_annotations(args.annotations)
    inputs = args.inputs if args.inputs else [p for p in DEFAULT_CANDIDATE_INPUTS if p.exists()]
    if not inputs:
        raise SystemExit("No keyphrase prediction files found. Pass --inputs explicitly.")

    report: dict[str, object] = {
        "annotations": args.annotations.name,
        "num_annotated_articles": len(gold_by_id),
        "avg_gold_per_article": round(
            sum(len(v) for v in gold_by_id.values()) / len(gold_by_id), 2
        ),
        "scale": "P/R/F1 x 100",
        "relaxed_rules": {
            "jaccard_threshold": 0.5,
            "min_sub_len": 3,
            "min_len_ratio": 0.4,
            "assignment": "greedy 1-to-1 (exact prioritized)",
        },
        "models": {},
    }

    models_out: dict[str, object] = report["models"]  # type: ignore[assignment]
    for path in inputs:
        model_name, preds_by_id = load_predictions(path)
        entry: dict[str, object] = {"file": path.name}
        for norm_key, use_hnorm in (("raw", False), ("homophone_norm", True)):
            entry[norm_key] = {}
            for mode in ("exact", "relaxed"):
                metrics = evaluate_predictions(
                    gold_by_id, preds_by_id, mode=mode, use_homophone_norm=use_hnorm
                )
                # Keep JSON summary compact (omit full per_article list only if desired; keep stats + matches).
                entry[norm_key][mode] = {k: v for k, v in metrics.items() if k != "per_article"}
                if mode == "relaxed" and not use_hnorm:
                    entry["_sample_relaxed"] = metrics["per_article"][: args.show_samples]
                    entry["_preds_by_id"] = preds_by_id
        models_out[model_name] = entry

    # Print comparison tables
    print(f"Annotated articles: {len(gold_by_id)} (avg {report['avg_gold_per_article']} gold phrases/article)")
    for norm_key in ("raw", "homophone_norm"):
        for mode in ("exact", "relaxed"):
            print(f"\n[{norm_key} | {mode}]  Macro P / R / F1 (x100)  |  Micro P / R / F1")
            print(f"{'model':22}{'Macro P':>10}{'Macro R':>10}{'Macro F1':>18}  |{'Micro P':>9}{'Micro R':>9}{'Micro F1':>10}{'TP/P/G':>14}")
            for model_name, entry in models_out.items():
                m = entry[norm_key][mode]
                ma, mi = m["macro"], m["micro"]
                ci = ma["f1_ci95"]
                counts = f"{m['total_matched']}/{m['total_predicted']}/{m['total_gold']}"
                print(
                    f"{model_name:22}{ma['precision']:>10.2f}{ma['recall']:>10.2f}"
                    f"{ma['f1']:>7.2f} [{ci[0]:.1f},{ci[1]:.1f}]  |"
                    f"{mi['precision']:>9.2f}{mi['recall']:>9.2f}{mi['f1']:>10.2f}{counts:>14}"
                )

    # Print sample qualitative matches for the first model
    first_model = next(iter(models_out))
    first_entry = models_out[first_model]
    if args.show_samples > 0:
        print(f"\n--- Sample relaxed matches ({first_model}, raw) ---")
        preds_map = first_entry["_preds_by_id"]
        for row in first_entry["_sample_relaxed"]:
            doc_id = row["id"]
            print(f"\n[{doc_id}] P={row['precision']*100:.1f} R={row['recall']*100:.1f} F1={row['f1']*100:.1f}")
            print(f"  Gold   : {gold_by_id[doc_id]}")
            print(f"  Pred   : {preds_map[doc_id]}")
            print(f"  Matched: {row['pairs']}")

    # Strip internal preview keys before writing JSON
    for entry in models_out.values():
        entry.pop("_sample_relaxed", None)
        entry.pop("_preds_by_id", None)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
