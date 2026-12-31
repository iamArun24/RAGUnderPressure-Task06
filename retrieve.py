"""Task 06: sentence-embedding retrieval vs a TF-IDF baseline on NCERT Biology pages.

Both methods rank the exact same passage file, so the only difference between
the two runs is the ranking method. Only question text and passage text are used
for ranking; qrels.jsonl and metadata.jsonl are never opened here.

    python retrieve.py --method tfidf --passages generated/task06-passages.jsonl \
        --questions benchmarks/text/v1/questions.jsonl \
        --output generated/task06-tfidf-results.jsonl

    python retrieve.py --method dense --passages generated/task06-passages.jsonl \
        --questions benchmarks/text/v1/questions.jsonl \
        --output generated/task06-dense-results.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

TOP_K = 10
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_passages(path: Path) -> tuple[list[str], list[str]]:
    rows = read_jsonl(path)
    ids = [row["passage_id"] for row in rows]
    texts = [row["text"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate passage_id in passage file")
    return ids, texts


def load_questions(path: Path) -> tuple[list[str], list[str]]:
    rows = read_jsonl(path)
    return [row["question_id"] for row in rows], [row["question"] for row in rows]


def is_blank(query: str) -> bool:
    return not query or not query.strip()


def rank(scores: list[float], passage_ids: list[str], k: int = TOP_K, positive_only: bool = False) -> list[str]:
    """Rank by descending score, then passage_id ascending, so runs are reproducible."""
    candidates = [
        (-float(score), pid)
        for score, pid in zip(scores, passage_ids)
        if not positive_only or float(score) > 0.0
    ]
    candidates.sort()
    return [pid for _, pid in candidates[:k]]


def build_vectorizer():
    from sklearn.feature_extraction.text import TfidfVectorizer

    return TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1,
        norm="l2",
        token_pattern=r"(?u)\b\w[\w-]+\b",
    )


class TfidfRetriever:
    """Cosine similarity over sublinear TF-IDF vectors; [] when no term matches."""

    def __init__(self, passage_texts: list[str]) -> None:
        self.vectorizer = build_vectorizer()
        self.matrix = self.vectorizer.fit_transform(passage_texts)

    @property
    def vocabulary_size(self) -> int:
        return len(self.vectorizer.vocabulary_)

    def search(self, query: str, passage_ids: list[str], k: int = TOP_K) -> list[str]:
        if is_blank(query):
            return []
        scores = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel().tolist()
        return rank(scores, passage_ids, k=k, positive_only=True)

    def scores(self, query: str, passage_ids: list[str]) -> dict[str, float]:
        if is_blank(query):
            return {}
        values = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel().tolist()
        return {pid: round(value, 6) for pid, value in zip(passage_ids, values)}


class DenseRetriever:
    """Cosine similarity over L2-normalised sentence embeddings; [] only for a blank query."""

    def __init__(self, passage_texts: list[str], model_name: str = MODEL_NAME, batch_size: int = 32) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.model.max_seq_length = 256
        self.matrix = self.model.encode(
            passage_texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    @property
    def dimension(self) -> int:
        return int(self.matrix.shape[1])

    def search(self, query: str, passage_ids: list[str], k: int = TOP_K) -> list[str]:
        if is_blank(query):
            return []
        vector = self.model.encode([query], normalize_embeddings=True, convert_to_numpy=True)
        scores = (self.matrix @ vector[0]).tolist()
        return rank(scores, passage_ids, k=k)

    def scores(self, query: str, passage_ids: list[str]) -> dict[str, float]:
        if is_blank(query):
            return {}
        vector = self.model.encode([query], normalize_embeddings=True, convert_to_numpy=True)
        values = (self.matrix @ vector[0]).tolist()
        return {pid: round(value, 6) for pid, value in zip(passage_ids, values)}


def build(method: str, passage_texts: list[str], model: str, batch_size: int):
    if method == "tfidf":
        return TfidfRetriever(passage_texts)
    return DenseRetriever(passage_texts, model_name=model, batch_size=batch_size)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", choices=("tfidf", "dense"), required=True)
    parser.add_argument("--passages", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k", type=int, default=TOP_K)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--explain", type=Path, help="Optional JSON dump of per-query scores")
    args = parser.parse_args(argv)

    passage_ids, passage_texts = load_passages(args.passages)
    question_ids, questions = load_questions(args.questions)

    retriever = build(args.method, passage_texts, args.model, args.batch_size)
    if args.method == "tfidf":
        print(f"TF-IDF vocabulary size: {retriever.vocabulary_size}")
    else:
        print(f"Model: {args.model}")
        print(f"Vector dimension: {retriever.dimension}")
        print(f"Max sequence length: {retriever.model.max_seq_length}")

    rows = []
    explain = {}
    for qid, question in zip(question_ids, questions):
        rows.append({"question_id": qid, "passage_ids": retriever.search(question, passage_ids, k=args.k)})
        explain[qid] = {"query": question, "scores": retriever.scores(question, passage_ids)}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    if args.explain:
        args.explain.write_text(json.dumps(explain, ensure_ascii=False), encoding="utf-8")

    non_empty = sum(1 for row in rows if row["passage_ids"])
    print(f"Passages: {len(passage_ids)}")
    print(f"Questions ranked: {len(rows)}")
    print(f"Queries with at least one match: {non_empty}")
    print(f"Output: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
