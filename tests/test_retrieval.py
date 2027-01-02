import copy
import json
import unittest
from types import SimpleNamespace

from chunks_to_vs import process_metadata, rerank_with_cross_encoder, retrieve_basic


class RetrievalTest(unittest.TestCase):
    def setUp(self):
        self.docs = [
            SimpleNamespace(page_content="退票", metadata={"chunk_id": "refund"}),
            SimpleNamespace(page_content="改票", metadata={"chunk_id": "change"}),
        ]
        self.store = SimpleNamespace(
            similarity_search_with_score=lambda query, k: list(zip(self.docs, [0.1, 0.3]))[:k]
        )

    def test_rerank_preserves_first_stage_and_links_to_source(self):
        initial = retrieve_basic(self.store, "改票", 2)
        snapshot = copy.deepcopy(initial)
        reranker = SimpleNamespace(predict=lambda pairs: [int(q == text) for q, text in pairs])
        final = rerank_with_cross_encoder("改票", initial, reranker, 1)
        self.assertEqual(initial, snapshot)
        self.assertEqual(len(final["results"]), 1)
        hit = final["results"][0]
        self.assertEqual((hit["rank"], hit["final_rank"]), (2, 1))
        self.assertEqual(hit["metadata"]["chunk_id"], "change")
        self.assertEqual(hit["score_cosine_distance"], 0.3)
        self.assertEqual(hit["rerank_score"], 1)
        json.dumps(final, allow_nan=False)

    def test_ties_keep_search_order_and_large_cutoff_is_safe(self):
        initial = retrieve_basic(self.store, "票", 3)
        reranker = SimpleNamespace(predict=lambda pairs: [0, 0])
        final = rerank_with_cross_encoder("票", initial, reranker, 3)
        self.assertEqual([hit["content"] for hit in final["results"]], ["退票", "改票"])

    def test_empty_search_keeps_final_cutoff_and_skips_prediction(self):
        self.docs.clear()
        initial = retrieve_basic(self.store, "票", 2)
        final = rerank_with_cross_encoder("票", initial, None, 1)
        self.assertEqual(final, {"query": "票", "results": [], "top_k_requested": 1})

    def test_reject_invalid_cutoffs(self):
        for n in (0, -1):
            with self.assertRaises(ValueError):
                retrieve_basic(self.store, "票", n)
            with self.assertRaises(ValueError):
                rerank_with_cross_encoder("票", {"results": []}, None, n)

    def test_reject_missing_extra_or_nonfinite_scores(self):
        initial = retrieve_basic(self.store, "票", 2)
        for scores in ([1], [1, 2, 3], [float("nan"), 0], [0, float("inf")]):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                scorer = SimpleNamespace(predict=lambda pairs: scores)
                rerank_with_cross_encoder("票", initial, scorer, 1)

    def test_chroma_metadata_filters_null_but_keeps_zero(self):
        data = {"page": 0, "source": None, "section": ["A", "B"]}
        self.assertEqual(process_metadata(data), {"page": 0, "section": "A | B"})
