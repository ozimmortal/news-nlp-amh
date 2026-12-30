# Project progress

Last updated: 29 December 2026

**Current stage: human evaluation (rating the summaries and writing keyphrases)**

## Completed tasks

### 1. Data

- [x] Amharic XL-Sum dataset added and checked: 5,761 training, 719 validation and 719 test articles
- [x] Text cleaning, sentence splitting and stopwords
- [x] Dataset documentation

### 2. TF-IDF keyphrases

- [x] TF-IDF word weights
- [x] 8 keyphrases for each of the 719 test articles, in a normal and a spelling-normalized version

### 3. Summarization

- [x] TF-IDF summaries (ROUGE-1: 9.96)
- [x] Stray BBC headlines removed from the TF-IDF summaries
- [x] TF-IDF summaries that prefer early sentences (ROUGE-1: 12.00)
- [x] mT5 summaries (ROUGE-1: 20.10, the best method)
- [x] Colab notebooks for TF-IDF and mT5

### 4. Evaluation tools

- [x] ROUGE scores for all summary methods
- [x] Side-by-side comparison of all summaries
- [x] Excel sheet for group members to rate the summaries, and a script to count the ratings

### 5. KeyBERT keyphrases

- [x] KeyBERT code and Colab notebook
- [x] 8 keyphrases for each of the 719 test articles
- [x] First comparison of TF-IDF and KeyBERT keyphrases

### Documents

- [x] README
