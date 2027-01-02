import io
import json
import unittest
from unittest.mock import Mock

from qa_api import LibraryDemo, MAX_BYTES, ModelQA, application


class ApiTest(unittest.TestCase):
    def setUp(self):
        self.app = application(LibraryDemo())

    def request(self, payload=None, path="/api/ask", method="POST"):
        data = json.dumps(payload).encode()
        headers = Mock()
        response = self.app({
            "REQUEST_METHOD": method, "PATH_INFO": path,
            "CONTENT_TYPE": "application/json", "CONTENT_LENGTH": str(len(data)),
            "wsgi.input": io.BytesIO(data),
        }, headers)
        status, fields = headers.call_args.args
        self.assertEqual(dict(fields)["Cache-Control"], "no-store")
        return int(status[:3]), json.loads(b"".join(response))

    def test_offline_preview_and_ranked_sources_match(self):
        status, info = self.request(path="/api/status", method="GET")
        self.assertEqual((status, info["mode"]), (200, "offline"))
        code, result = self.request({"question": "研究室要提前多久預約？"})
        self.assertEqual(code, 200)
        self.assertIsNone(result["answer"])
        self.assertEqual(result["sources"][0]["id"], "room")
        self.assertIn(result["sources"][0], info["preview"])
        self.assertIn("提前三天", result["sources"][0]["text"])

    def test_single_character_overlap_is_not_returned_as_evidence(self):
        _, data = self.request({"question": "書xyz"})
        self.assertEqual(data["sources"], [])

    def test_invalid_input(self):
        for data in (None, {}, {"question": "  "}, {"question": 1}, {"question": "x" * 1001},
                     {"question": "x", "history": [{}]}, {"question": "x", "extra": "x" * MAX_BYTES}):
            with self.subTest(data_type=type(data)):
                self.assertEqual(self.request(data)[0], 400)
        self.assertEqual(self.request(path="/other")[0], 404)

    def test_model_uses_history_and_returns_only_public_fields(self):
        engine = ModelQA.__new__(ModelQA)
        engine.to_simplified = engine.to_traditional = Mock(convert=str)
        engine.chain = Mock()
        doc = Mock(page_content="原文", metadata={"source": "指南", "private": "hidden"})
        engine.chain.invoke.return_value = {"answer": "答案", "documents": [doc]}
        self.app = application(engine)
        self.assertEqual(self.request(path="/api/status", method="GET")[1]["preview"], [])
        _, result = self.request({"question": "追問", "history": [{"question": "前一題", "answer": "之前的回答"}]})
        engine.chain.invoke.assert_called_once_with({"question": "追問", "chat_history": "使用者：前一題\n助手：之前的回答"})
        self.assertEqual(result, {"mode": "neural", "answer": "答案", "sources": [
            {"id": "", "source": "指南", "text": "原文"}
        ]})
