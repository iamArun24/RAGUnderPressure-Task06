# RAGUnderPressure Task 06 — Meaning Beats Words

Sentence-embedding retrieval compared with a TF-IDF baseline on the 60-question
NCERT Biology benchmark from
[opencodeiiita/RAGUnderPressure](https://github.com/opencodeiiita/RAGUnderPressure).

Both retrievers rank the **same** passage file, produced by the project's own
extractor, so the only difference between the two runs is the ranking method.
`qrels.jsonl` and `metadata.jsonl` are never opened by the code.

## Result

| Metric | TF-IDF | Sentence embeddings (all-MiniLM-L6-v2) |
| --- | ---: | ---: |
| Page Recall@1 | 0.6317 | 0.6033 |
| Page Recall@3 | 0.8117 | 0.8033 |
| Page Recall@5 | 0.9067 | 0.8500 |
| Page Recall@10 | 0.9383 | 0.9500 |

50 answerable questions, 10 unsupported questions excluded, 0 missing results in
both runs. TF-IDF wins at 1, 3 and 5; the dense model only wins at 10.

## What is in here

| File | Purpose |
| --- | --- |
| `retrieve.py` | Both retrievers behind one CLI: `--method tfidf` or `--method dense`. |
| `test_retrieval.py` | Four tests: a paraphrase search, blank queries, a made-up term, determinism. |
| `requirements.txt` | Pinned dependencies, CPU-only PyTorch. |

## Setup

Python 3.12.10.

```sh
git clone https://github.com/opencodeiiita/RAGUnderPressure.git
cd RAGUnderPressure
python -m venv .venv && . .venv/bin/activate
pip install -r /path/to/this/repo/requirements.txt
cp /path/to/this/repo/retrieve.py /path/to/this/repo/test_retrieval.py .
```

Download the `NCERT_RAG_DATA` folder from the Drive link in the project's
`data/README.md` and place it beside `scripts/`. Then extract the page-level
passages with the project's own extractor:

```sh
python scripts/extract_pages.py --output generated/task06-passages.jsonl
```

Expect 32 documents, 480 physical pages inspected, 480 passages written and 0
extraction failures. `python scripts/validate_retrieval.py --passages
generated/task06-passages.jsonl` prints `Valid passages: 480`.

## Run both retrievers

```sh
python retrieve.py --method tfidf \
  --passages generated/task06-passages.jsonl \
  --questions benchmarks/text/v1/questions.jsonl \
  --output generated/task06-tfidf-results.jsonl \
  --explain generated/task06-tfidf-scores.json

python retrieve.py --method dense \
  --passages generated/task06-passages.jsonl \
  --questions benchmarks/text/v1/questions.jsonl \
  --output generated/task06-dense-results.jsonl \
  --explain generated/task06-dense-scores.json
```

## Validate and score

```sh
python scripts/validate_retrieval.py --passages generated/task06-passages.jsonl --results generated/task06-tfidf-results.jsonl
python scripts/evaluate_retrieval.py --questions benchmarks/text/v1/questions.jsonl --qrels benchmarks/text/v1/qrels.jsonl --passages generated/task06-passages.jsonl --results generated/task06-tfidf-results.jsonl --benchmark-version text-v1 --json-output generated/task06-tfidf-report.json

python scripts/validate_retrieval.py --passages generated/task06-passages.jsonl --results generated/task06-dense-results.jsonl
python scripts/evaluate_retrieval.py --questions benchmarks/text/v1/questions.jsonl --qrels benchmarks/text/v1/qrels.jsonl --passages generated/task06-passages.jsonl --results generated/task06-dense-results.jsonl --benchmark-version text-v1 --json-output generated/task06-dense-report.json
```

Both validators print `Valid ranked results: 60`.

## Tests

```sh
python -m unittest test_retrieval -v
```

Four tests, all passing in about 31 seconds:

- **Normal search.** "Which organelle is the powerhouse of the cell?" puts a
  mitochondrion page first with embeddings, while TF-IDF's top page is about the
  plasma membrane.
- **Blank queries.** `""`, `"   "` and `"\n\t "` return `[]` from both methods.
- **Made-up term.** `cryptochlorophyllase` returns `[]` from TF-IDF and 10 scored
  passages from the dense retriever.
- **Determinism.** A repeated query returns an identical, duplicate-free ranking.

## Method notes

- **Passages.** 480 page-sized passages from the project extractor, one per
  physical PDF page, each citing exactly one official Page ID.
- **TF-IDF.** `TfidfVectorizer(lowercase=True, stop_words="english",
  ngram_range=(1, 2), sublinear_tf=True, min_df=1, norm="l2")`, 77,778 features.
  Scores are cosine similarities; passages scoring exactly zero are dropped, so a
  query with no vocabulary overlap returns `[]`.
- **Dense.** `sentence-transformers/all-MiniLM-L6-v2`, 384 dimensions,
  `max_seq_length=256`. Passages and questions are L2-normalised, so the dot
  product is cosine similarity. A blank query returns `[]`; there is no
  similarity threshold, so any other query returns 10 passages.
- **Tie-breaking.** Descending score, then `passage_id` ascending.

## Not in this repository

PDFs, extracted passages, model weights, embeddings, vector indexes and
generated result files stay local. They are not committed here.
