# Amharic News Summarization and Keyphrase Extraction

This project takes an Amharic news article and produces:

1. **a short summary**, and
2. **8 keyphrases** that show what the article is about.

It compares simple word-counting methods (TF-IDF) with pretrained language models
(mT5 and LaBSE) on BBC Amharic news.

## Methods

| Task | Method | How it works |
| :--- | :--- | :--- |
| Summary | TF-IDF | Copies the sentences with the most important words (up to 2 sentences and 35 words) |
| Summary | TF-IDF + early sentences | The same, but prefers sentences near the start of the article |
| Summary | mT5 | Writes a new summary with `csebuetnlp/mT5_multilingual_XLSum` |
| Keyphrases | TF-IDF | Picks phrases that are frequent in the article but rare in other articles |
| Keyphrases | KeyBERT | Picks phrases closest in meaning to the article, using `sentence-transformers/LaBSE` |

## Data

The Amharic part of XL-Sum: 5,761 training, 719 validation and 719 test articles.
See [docs/dataset.md](docs/dataset.md) for details.

## Summarization results

ROUGE F1 × 100 on the 719 test articles, using this project's Amharic tokenizer. Higher is better.

| Method | ROUGE-1 | ROUGE-2 | ROUGE-L |
| :--- | ---: | ---: | ---: |
| Random sentences | 7.85 | 1.66 | 6.70 |
| TF-IDF | 9.96 | 2.44 | 8.50 |
| First sentences | 11.80 | 3.29 | 9.94 |
| TF-IDF + early sentences | 12.00 | 3.42 | 10.03 |
| **mT5** | **20.10** | **7.39** | **18.08** |

- mT5 is clearly the best method.
- TF-IDF + early sentences is not clearly better than simply taking the first sentences.

## Keyphrase results

Not scored yet. This needs keyphrases written by people for the 30 articles in
`annotations/keyphrase_annotation_template.jsonl`.

## Setup

Needs Python 3.12 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Mac or Linux
pip install "nltk>=3.10.4" "scikit-learn>=1.10.0" openpyxl
```

mT5 and KeyBERT also need `torch`, `transformers`, `sentencepiece` and
`sentence-transformers`. The easiest way to run them is on Google Colab with the notebooks below.

## How to run

Run these from the project folder. Results are saved in `outputs/`.

```bash
# Dataset statistics
python main.py --stage stats

# TF-IDF keyphrases
python main.py --stage keyphrases-tfidf

# TF-IDF summaries
python -m summarization.tfidf

# TF-IDF summaries that prefer early sentences
python -m summarization.tfidf --score-mode sum --position-power 0.75 --output outputs/summaries_tfidf_position.jsonl

# mT5 summaries and KeyBERT keyphrases (large downloads)
python -m summarization.mt5
python -m keyphrases.keybert

# ROUGE scores for a summary file
python -m evaluation.rouge --input outputs/summaries_mt5.jsonl --output outputs/evaluation_rouge_mt5.json
```

### Google Colab notebooks

| Notebook | What it runs | GPU |
| :--- | :--- | :--- |
| `notebooks/tfidf_summarization_colab.ipynb` | TF-IDF summaries (first version) | Not needed |
| `notebooks/mt5_summarization_colab.ipynb` | mT5 summaries and scores | Needed |
| `notebooks/keybert_keyphrases_colab.ipynb` | KeyBERT keyphrases | Optional, but much faster |

## Human evaluation

ROUGE only counts matching words, so people also need to check whether the summaries are true.

1. Rate the summaries in `annotations/summary_rating_sheet.xlsx`. The sheet does not say
   which method wrote each one. Do not open the key file before you finish.
2. Count the ratings with `python -m evaluation.human score`.

## Project structure

```text
datasets/        Amharic XL-Sum articles
utils/           Loading, cleaning, stopwords and statistics
summarization/   TF-IDF and mT5 summarizers
keyphrases/      TF-IDF and KeyBERT keyphrase extractors
evaluation/      ROUGE scores and human ratings
annotations/     Files for people to fill in
notebooks/       Google Colab notebooks
docs/            Dataset documentation
outputs/         Results (created when you run the code, not stored in git)
```

## Limitations

- mT5 can write facts that are wrong or not in the article.
- mT5 reads only the first 512 tokens, which cut 662 of the 719 test articles.
- mT5 was already trained on the XL-Sum training articles, while TF-IDF only learned word counts from them.
- Human ratings and human-written keyphrases are not finished yet.

## Data license and citation

XL-Sum is shared under CC BY-NC-SA 4.0, for non-commercial use. The articles are from BBC Amharic.

> Hasan et al. (2021). *XL-Sum: Large-Scale Multilingual Abstractive Summarization for 44 Languages*.
> Findings of ACL-IJCNLP 2021.


