"""Interactive Streamlit demo for Amharic News Summarization & Keyphrase Extraction.

Run from the repository root:
    streamlit run app.py
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import streamlit as st

from evaluation.keyphrase_metrics import load_annotations, match_keyphrases
from evaluation.rouge import rouge_scores
from keyphrases.tfidf import TfIdf_KeyphraseExtractor, fit_tfidf_vectorizer
from summarization.tfidf import summarize_documents
from utils.loader import load_data
from utils.preprocessor import clean_dataset, tokenize_words

REPO_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = REPO_ROOT / "outputs"
ANNOTATIONS_PATH = REPO_ROOT / "annotations" / "keyphrase_annotation_template.jsonl"

SUMMARY_SOURCES = [
    ("tfidf", "TF-IDF", OUTPUT_DIR / "summaries_tfidf.jsonl"),
    ("tfidf_position", "TF-IDF + Early Sentences", OUTPUT_DIR / "summaries_tfidf_position.jsonl"),
    ("mt5", "mT5 (Truncated, 512 tok)", OUTPUT_DIR / "summaries_mt5.jsonl"),
    ("mt5_chunked", "mT5 (Chunked, Map-Reduce)", OUTPUT_DIR / "summaries_mt5_chunked.jsonl"),
]
ROUGE_SOURCES = [
    ("tfidf", "TF-IDF", OUTPUT_DIR / "evaluation_rouge_tfidf.json"),
    ("tfidf_position", "TF-IDF + Early", OUTPUT_DIR / "evaluation_rouge_tfidf_position.json"),
    ("mt5_chunked", "mT5 (Chunked)", OUTPUT_DIR / "evaluation_rouge_mt5_chunked.json"),
    ("mt5", "mT5 (Truncated)", OUTPUT_DIR / "evaluation_rouge_mt5.json"),
]
KEYPHRASE_SOURCES = [
    ("tfidf", "TF-IDF", OUTPUT_DIR / "keyphrases_tfidf.jsonl"),
    ("tfidf_homophone_norm", "TF-IDF (Homophone Norm)", OUTPUT_DIR / "keyphrases_tfidf_hnorm.jsonl"),
    ("keybert", "KeyBERT (LaBSE)", OUTPUT_DIR / "keyphrases_keybert.jsonl"),
]


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@st.cache_data
def load_test_articles() -> dict[str, dict]:
    return {doc["id"]: doc for doc in clean_dataset(load_data("test", verbose=False))}


@st.cache_data
def load_gold_keyphrases() -> dict[str, list[str]]:
    if not ANNOTATIONS_PATH.exists():
        return {}
    return load_annotations(ANNOTATIONS_PATH)


@st.cache_data
def load_all_summaries() -> dict[str, dict[str, dict]]:
    data: dict[str, dict[str, dict]] = {}
    for key, _, path in SUMMARY_SOURCES:
        if path.exists():
            data[key] = {r["id"]: r for r in _read_jsonl(path)}
    return data


@st.cache_data
def load_all_keyphrases() -> dict[str, dict[str, list[dict]]]:
    data: dict[str, dict[str, list[dict]]] = {}
    for key, _, path in KEYPHRASE_SOURCES:
        if path.exists():
            data[key] = {r["id"]: r.get("keyphrases", []) for r in _read_jsonl(path)}
    return data


@st.cache_data
def load_rouge_reports() -> dict[str, dict]:
    reports: dict[str, dict] = {}
    for key, _, path in ROUGE_SOURCES:
        if path.exists():
            reports[key] = json.loads(path.read_text(encoding="utf-8"))
    return reports


@st.cache_data
def load_keyphrase_report() -> dict | None:
    path = OUTPUT_DIR / "evaluation_keyphrases.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def load_human_report() -> dict | None:
    path = OUTPUT_DIR / "evaluation_human.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource
def get_live_tfidf_models(use_homophone_norm: bool):
    train_texts = [d["text"] for d in clean_dataset(load_data("train", verbose=False))]
    sum_vec, _ = fit_tfidf_vectorizer(
        train_texts,
        ngram_range=(1, 1),
        use_stopwords=True,
        use_homophone_norm=use_homophone_norm,
    )
    kp_vec, _ = fit_tfidf_vectorizer(
        train_texts,
        ngram_range=(1, 3),
        min_df=2,
        max_df=0.95,
        use_stopwords=False,
        use_homophone_norm=use_homophone_norm,
        sublinear_tf=True,
    )
    return sum_vec, TfIdf_KeyphraseExtractor(kp_vec, ngram_range=(1, 3), use_stopwords=True)


@st.cache_resource
def get_live_keybert():
    from keyphrases.keybert import KeyBERTExtractor, load_encoder

    return KeyBERTExtractor(load_encoder(), known_phrases=None, diversity=0.5)


def render_badges(phrases: list[str], matched_set: set[str] | None = None) -> str:
    chips = []
    for ph in phrases:
        if matched_set and ph in matched_set:
            bg, fg, border = "#dcfce7", "#166534", "#86efac"
        else:
            bg, fg, border = "#f1f5f9", "#1e293b", "#cbd5e1"
        chips.append(
            f"<span style='display:inline-block;padding:4px 10px;margin:3px 4px 3px 0;"
            f"border-radius:999px;background:{bg};color:{fg};border:1px solid {border};"
            f"font-size:0.9rem;'>{html.escape(ph)}</span>"
        )
    return "".join(chips)


def render_explorer_tab() -> None:
    articles = load_test_articles()
    gold_map = load_gold_keyphrases()
    summaries = load_all_summaries()
    keyphrases = load_all_keyphrases()

    col_f1, col_f2, col_f3 = st.columns([1.2, 1.5, 1])
    with col_f1:
        subset = st.radio(
            "Article set",
            ["30 annotated (with gold keyphrases)", "All 719 test articles"],
            horizontal=False,
        )
    with col_f2:
        query = st.text_input("Search by ID or Amharic keyword", "")
    with col_f3:
        use_hnorm = st.checkbox("Homophone-normalized metrics", value=False)

    pool_ids = sorted(gold_map.keys()) if subset.startswith("30") else list(articles.keys())
    if query.strip():
        q = query.strip().lower()
        pool_ids = [
            doc_id
            for doc_id in pool_ids
            if q in doc_id.lower()
            or q in articles[doc_id]["title"].lower()
            or q in articles[doc_id]["text"].lower()
        ]

    if not pool_ids:
        st.warning("No matching articles found.")
        return

    selected_id = st.selectbox(
        f"Select article ({len(pool_ids)} matches)",
        pool_ids,
        format_func=lambda i: f"{i} — {articles[i]['title'][:70]}",
    )
    doc = articles[selected_id]
    n_words = len(tokenize_words(doc["text"]))

    st.subheader(doc["title"])
    st.caption(f"ID: `{doc['id']}`  |  Words: **{n_words}**  |  [BBC Amharic source]({doc['url']})")
    with st.expander("Read full article", expanded=False):
        st.write(doc["text"])

    st.markdown("#### Human Reference Summary")
    st.info(doc["summary"])

    st.markdown("#### Generated Summaries (Side by Side)")
    available = [(k, lbl) for k, lbl, _ in SUMMARY_SOURCES if k in summaries and selected_id in summaries[k]]
    cols = st.columns(2)
    for idx, (model_key, label) in enumerate(available):
        rec = summaries[model_key][selected_id]
        r = rouge_scores(doc["summary"], rec["prediction"], use_homophone_norm=use_hnorm)
        meta_parts = [f"{rec['num_pred_words']} words"]
        if rec.get("num_chunks", 1) > 1:
            meta_parts.append(f"{rec['num_chunks']} chunks")
        if rec.get("input_truncated"):
            meta_parts.append("truncated at 512 tok")
        with cols[idx % 2]:
            with st.container(border=True):
                st.markdown(f"**{label}**  \n<span style='color:#64748b;font-size:0.85rem;'>{' · '.join(meta_parts)}</span>", unsafe_allow_html=True)
                st.write(rec["prediction"])
                m1, m2, m3 = st.columns(3)
                m1.metric("ROUGE-1", f"{r['rouge1']*100:.1f}")
                m2.metric("ROUGE-2", f"{r['rouge2']*100:.1f}")
                m3.metric("ROUGE-L", f"{r['rougeL']*100:.1f}")

    st.markdown("#### Extracted Keyphrases")
    gold = gold_map.get(selected_id)
    if gold:
        st.markdown("**Gold (human-annotated)**")
        st.markdown(render_badges(gold), unsafe_allow_html=True)

    kp_avail = [(k, lbl) for k, lbl, _ in KEYPHRASE_SOURCES if k in keyphrases and selected_id in keyphrases[k]]
    if kp_avail:
        kp_cols = st.columns(len(kp_avail))
        for col, (kp_key, label) in zip(kp_cols, kp_avail):
            items = keyphrases[kp_key][selected_id]
            phrases = [item["phrase"] for item in items]
            matched_display: set[str] = set()
            with col:
                with st.container(border=True):
                    st.markdown(f"**{label}**")
                    if gold:
                        ex = match_keyphrases(phrases, gold, mode="exact", use_homophone_norm=use_hnorm)
                        rl = match_keyphrases(phrases, gold, mode="relaxed", use_homophone_norm=use_hnorm)
                        matched_norms = {p for p, _ in rl["pairs"]}
                        from utils.preprocessor import clean_text

                        matched_display = {
                            p for p in phrases if clean_text(p, use_homophone_norm=use_hnorm) in matched_norms
                        }
                        st.caption(
                            f"Exact F1: **{ex['f1']*100:.1f}** · Relaxed F1: **{rl['f1']*100:.1f}** "
                            f"(P {rl['precision']*100:.0f} / R {rl['recall']*100:.0f})"
                        )
                    st.markdown(render_badges(phrases, matched_display), unsafe_allow_html=True)
        if gold:
            st.caption("Green badges indicate a relaxed 1-to-1 match against a gold phrase.")


def render_dashboard_tab() -> None:
    rouge_reports = load_rouge_reports()
    kp_report = load_keyphrase_report()
    human_report = load_human_report()
    summaries = load_all_summaries()

    norm_key = "homophone_norm" if st.toggle("Use homophone-normalized evaluation", value=False) else "raw"

    st.subheader("1. Summarization — ROUGE F1 × 100 (719 Test Articles)")
    if rouge_reports:
        rows = []
        # Include lead & random once from any available report
        sample_rep = next(iter(rouge_reports.values()))[norm_key]
        for ref_name, label in (("random", "Random sentences"), ("lead", "First sentences (Lead)")):
            if ref_name in sample_rep:
                rows.append(
                    {
                        "Method": label,
                        "ROUGE-1": sample_rep[ref_name]["rouge1"]["f1"],
                        "ROUGE-2": sample_rep[ref_name]["rouge2"]["f1"],
                        "ROUGE-L": sample_rep[ref_name]["rougeL"]["f1"],
                    }
                )
        for key, label, _ in ROUGE_SOURCES:
            if key in rouge_reports:
                m = rouge_reports[key][norm_key][key]
                rows.append(
                    {
                        "Method": label,
                        "ROUGE-1": m["rouge1"]["f1"],
                        "ROUGE-2": m["rouge2"]["f1"],
                        "ROUGE-L": m["rougeL"]["f1"],
                    }
                )
        st.dataframe(rows, use_container_width=True, hide_index=True)
        chart_data = {r["Method"]: r["ROUGE-1"] for r in rows}
        st.bar_chart(chart_data)

        # Truncated vs Chunked insight
        if "mt5_chunked" in summaries and "mt5" in summaries:
            chunk_rows = list(summaries["mt5_chunked"].values())
            single = [
                rouge_scores(r["reference"], r["prediction"], norm_key == "homophone_norm")["rouge1"] * 100
                for r in chunk_rows
                if r.get("num_chunks", 1) == 1
            ]
            multi = [
                rouge_scores(r["reference"], r["prediction"], norm_key == "homophone_norm")["rouge1"] * 100
                for r in chunk_rows
                if r.get("num_chunks", 1) > 1
            ]
            st.markdown("##### Why Map-Reduce Chunking Scored Lower Than Truncation")
            c1, c2, c3 = st.columns(3)
            c1.metric("Single-chunk mT5 (n=100)", f"{sum(single)/len(single):.2f}", "1 pass")
            c2.metric("Multi-chunk mT5 (n=619)", f"{sum(multi)/len(multi):.2f}", f"{sum(multi)/len(multi) - sum(single)/len(single):.2f} vs single")
            c3.metric("Truncated articles", "0 / 719", "down from 662 / 719")
            st.caption(
                "BBC Amharic articles follow an inverted-pyramid structure (main facts in the first ~512 tokens). "
                "Re-summarizing mini-summaries in a second mT5 pass introduces double-summarization mismatch and cascading hallucinations."
            )
    else:
        st.info("No ROUGE JSON reports found in `outputs/`. Run `python -m evaluation.rouge`.")

    st.divider()
    st.subheader("2. Keyphrase Extraction — Precision / Recall / F1 × 100 (30 Annotated Articles)")
    if kp_report:
        mode = st.radio("Matching mode", ["relaxed", "exact"], horizontal=True)
        kp_rows = []
        label_map = {k: lbl for k, lbl, _ in KEYPHRASE_SOURCES}
        for model_name, entry in kp_report["models"].items():
            m = entry[norm_key][mode]
            ma, mi = m["macro"], m["micro"]
            kp_rows.append(
                {
                    "Model": label_map.get(model_name, model_name),
                    "Macro P": ma["precision"],
                    "Macro R": ma["recall"],
                    "Macro F1": ma["f1"],
                    "95% CI": f"[{ma['f1_ci95'][0]:.1f}, {ma['f1_ci95'][1]:.1f}]",
                    "Micro F1": mi["f1"],
                    "TP / Pred / Gold": f"{m['total_matched']} / {m['total_predicted']} / {m['total_gold']}",
                }
            )
        st.dataframe(kp_rows, use_container_width=True, hide_index=True)
        st.bar_chart({r["Model"]: r["Macro F1"] for r in kp_rows})
        st.caption(
            "KeyBERT (LaBSE) wins decisively on **Exact Match** (4.89 vs. 2.86) and produces more complete multi-word phrases "
            "(2.13 vs. 1.42 words/phrase). On **Relaxed Match**, both tie statistically (~15–16 F1). "
            "Homophone normalization lifts both extractors."
        )
    else:
        st.info("No keyphrase evaluation found. Run `python -m evaluation.keyphrase_metrics`.")

    st.divider()
    st.subheader("3. Human Summary Evaluation (Faithfulness & Quality)")
    if human_report:
        st.json(human_report)
    else:
        st.info(
            "Human ratings have not been scored yet. Complete `annotations/summary_rating_sheet.xlsx` "
            "and run `python -m evaluation.human score` to display results here automatically."
        )


def render_live_tab() -> None:
    st.subheader("Try Your Own Amharic News Article")
    st.caption("TF-IDF runs instantly on CPU. KeyBERT (LaBSE) is optional and uses your local cached model.")

    default_text = ""
    articles = load_test_articles()
    if articles and st.button("Load a sample test article"):
        first = next(iter(articles.values()))
        st.session_state["live_input"] = first["text"]

    text = st.text_area(
        "Paste an Amharic news article",
        value=st.session_state.get("live_input", default_text),
        height=200,
    )
    c1, c2, c3, c4 = st.columns(4)
    max_sents = c1.slider("Max sentences", 1, 3, 2)
    max_words = c2.slider("Max words", 20, 60, 35)
    pos_power = c3.slider("Early-sentence bias", 0.0, 1.5, 0.75, 0.25)
    top_k = c4.slider("Keyphrases", 5, 10, 8)

    opt1, opt2 = st.columns(2)
    use_hnorm = opt1.checkbox("Homophone normalization (TF-IDF)", value=False)
    run_kb = opt2.checkbox("Also run KeyBERT (LaBSE) — slower first call", value=False)

    if st.button("Analyze Article", type="primary"):
        if not text.strip():
            st.warning("Please paste an Amharic article first.")
            return
        with st.spinner("Running TF-IDF summarization & keyphrase extraction..."):
            sum_vec, kp_ext = get_live_tfidf_models(use_hnorm)
            doc = [{"id": "live", "text": text, "summary": ""}]
            res = summarize_documents(
                doc,
                sum_vec,
                score_mode="sum" if pos_power > 0 else "mean",
                max_sentences=max_sents,
                max_words=max_words,
                position_power=pos_power,
            )[0]
            tfidf_kps = kp_ext.extract(text, top_k=top_k)

        st.markdown("#### TF-IDF Extractive Summary")
        st.success(res["prediction"])
        st.caption(f"{res['num_pred_words']} words (from {res['num_input_words']} input words)")

        st.markdown("#### TF-IDF Keyphrases")
        st.markdown(render_badges([k["phrase"] for k in tfidf_kps]), unsafe_allow_html=True)

        if run_kb:
            try:
                with st.spinner("Encoding with LaBSE (KeyBERT)..."):
                    kb_ext = get_live_keybert()
                    kb_res = kb_ext.extract_batch(doc, top_k=top_k)[0]["keyphrases"]
                st.markdown("#### KeyBERT (LaBSE) Keyphrases")
                st.markdown(render_badges([k["phrase"] for k in kb_res]), unsafe_allow_html=True)
            except Exception as exc:
                st.error(f"Could not run KeyBERT locally: {exc}")


def main() -> None:
    st.set_page_config(
        page_title="Amharic News Summarization & Keyphrases",
        layout="wide",
    )
    st.title("Amharic News Summarization & Keyphrase Extraction")
    st.caption(
        "XL-Sum Amharic (719 test articles · 30 manually annotated keyphrase articles) — "
        "comparing TF-IDF baselines against mT5 and KeyBERT (LaBSE)."
    )

    tab1, tab2, tab3 = st.tabs(
        ["Results Explorer", "Metrics Dashboard", "Try Your Own Article"]
    )
    with tab1:
        render_explorer_tab()
    with tab2:
        render_dashboard_tab()
    with tab3:
        render_live_tab()


if __name__ == "__main__":
    main()
