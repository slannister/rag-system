"""Compare candidate and reranked evidence on a small, labeled Chinese corpus."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from chunks_to_vs import (
    EMBEDDING_MAX_LENGTH,
    RERANKER_MODEL,
    load_chunks_from_directories,
    load_index,
    rerank_with_cross_encoder,
    retrieve_basic,
)

EXAMPLES = Path(__file__).resolve().parent / "examples"


def terms(text):
    return {ch for ch in text.casefold() if ch.isalnum()}


def bigrams(text):
    return set(zip(text, text[1:]))


class CharacterIndex:
    def __init__(self, chunks):
        self.rows = [
            (SimpleNamespace(page_content=row["content"], metadata=row["metadata"]), terms(row["content"]))
            for row in chunks
        ]

    def similarity_search_with_score(self, query, k):
        words = terms(query)
        hits = [
            (doc, 1 - len(words & tokens) / math.sqrt(len(words) * len(tokens)))
            for doc, tokens in self.rows if words & tokens
        ]
        return sorted(hits, key=lambda hit: hit[1])[:k]


class BigramReranker:
    def predict(self, pairs):
        return [len(bigrams(q) & bigrams(text)) for q, text in pairs]


def search(index, reranker, query):
    candidates = retrieve_basic(index, query, k=5)
    ranked = rerank_with_cross_encoder(query, candidates, reranker, top_n_final=3)
    return candidates["results"], ranked["results"]


def reciprocal_rank(hits, expected):
    """Reciprocal rank at three, with zero credit outside the cutoff."""
    for rank, hit in enumerate(hits[:3], start=1):
        if hit["metadata"]["chunk_id"] == expected:
            return 1 / rank
    return 0.0


def evaluate(index, reranker, cases):
    ranks = {"candidate": [], "reranked": []}
    for case in cases:
        first, final = search(index, reranker, case["query"])
        left = reciprocal_rank(first, case["expected"])
        right = reciprocal_rank(final, case["expected"])
        ranks["candidate"].append(left)
        ranks["reranked"].append(right)
        print(f"{case['query']} [{case['expected']}]  RR@3 {left:.3f} -> {right:.3f}")
    return {
        stage: {"Hit@1": mean(rr == 1 for rr in values), "MRR@3": mean(values)}
        for stage, values in ranks.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", help="Inspect evidence instead of scoring the labeled queries.")
    parser.add_argument("--neural", action="store_true", help="Load E5 and BGE models (may download weights).")
    args = parser.parse_args()
    directory = str(EXAMPLES / "chunks")
    if args.neural:
        from sentence_transformers import CrossEncoder

        print("Neural retrieval · E5 / BGE")
        index = load_index(directory)
        reranker = CrossEncoder(RERANKER_MODEL, max_length=EMBEDDING_MAX_LENGTH)
    else:
        print("Offline retrieval · character cosine / bigram overlap")
        index = CharacterIndex(load_chunks_from_directories([directory]))
        reranker = BigramReranker()

    if args.query is not None:
        _, results = search(index, reranker, args.query)
        if not results:
            print("No matching evidence.")
        for hit in results:
            print(f"{hit['final_rank']}. [{hit['metadata']['chunk_id']}] {hit['content']}")
        return

    cases = json.loads((EXAMPLES / "questions.json").read_text(encoding="utf-8"))
    metrics = evaluate(index, reranker, cases)
    for stage, scores in metrics.items():
        print(f"{stage:10}  Hit@1 {scores['Hit@1']:.3f}  MRR@3 {scores['MRR@3']:.3f}  n={len(cases)}")


if __name__ == "__main__":
    main()
