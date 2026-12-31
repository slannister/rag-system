import json
import unittest
from unittest.mock import patch

from chunks_to_vs import index_directory, load_index
from retrieval_eval import EXAMPLES, BigramReranker, CharacterIndex, reciprocal_rank, search


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        self.chunks = json.loads((EXAMPLES / "chunks/library.json").read_text(encoding="utf-8"))

    def test_cache_key_ignores_key_order_and_tracks_changes(self):
        key = index_directory(self.chunks)
        self.chunks[0] = dict(reversed(self.chunks[0].items()))
        self.assertEqual(index_directory(self.chunks), key)
        self.chunks[0]["content"] += " Updated"
        self.assertNotEqual(index_directory(self.chunks), key)
        edited_key = index_directory(self.chunks)
        with patch("chunks_to_vs.EMBEDDING_MODEL", "another/model"):
            self.assertNotEqual(index_directory(self.chunks), edited_key)

    def test_missing_corpus_stops_before_model_initialization(self):
        with self.assertRaises(ValueError):
            load_index(str(EXAMPLES / "missing"))

    def test_query_matches_evidence_and_unknown_terms_have_no_hits(self):
        index = CharacterIndex(self.chunks)
        _, hits = search(index, BigramReranker(), "研究室要提前多久預約？")
        self.assertIn("提前三天", hits[0]["content"])
        self.assertEqual(reciprocal_rank(hits, "room"), 1)
        self.assertEqual(search(index, BigramReranker(), "xyz"), ([], []))

    def test_reciprocal_rank_for_second_and_absent(self):
        hits = [{"metadata": {"chunk_id": key}} for key in ["room", "hold"]]
        self.assertEqual(reciprocal_rank(hits, "hold"), 0.5)
        self.assertEqual(reciprocal_rank(hits, "loan"), 0)
        hits.extend([{"metadata": {"chunk_id": key}} for key in ["food", "loan"]])
        self.assertEqual(reciprocal_rank(hits, "loan"), 0)

    def test_fixture_has_unique_ids_and_all_labels_exist(self):
        ids = {item["metadata"]["chunk_id"] for item in self.chunks}
        cases = json.loads((EXAMPLES / "questions.json").read_text(encoding="utf-8"))
        self.assertEqual(len(ids), len(self.chunks))
        self.assertEqual({case["expected"] for case in cases}, ids)
        self.assertEqual(len({case["query"] for case in cases}), len(cases))
