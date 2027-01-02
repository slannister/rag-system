import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


@unittest.skipUnless(find_spec("langchain"), "Install the chat dependencies to test the chain")
class ChainTest(unittest.TestCase):
    def test_sources_match_generation_context_in_one_retrieval(self):
        from langchain_core.runnables import RunnableLambda
        from qa_chat import CustomRerankRetriever, build_chain
        from retrieval_eval import BigramReranker, CharacterIndex

        chunks = [
            {"content": "預約研究室", "metadata": {"chunk_id": "room"}},
            {"content": "預約圖書", "metadata": {"chunk_id": "book"}},
        ]
        retrieve = CustomRerankRetriever(
            vectorstore=CharacterIndex(chunks), reranker=BigramReranker(),
            base_retrieval_k=2, final_top_n=1,
        )
        echo_prompt = RunnableLambda(lambda prompt: prompt.to_string())
        chain = build_chain(retrieve, echo_prompt, with_sources=True)
        with TemporaryDirectory() as folder, patch("qa_chat.RETRIEVAL_DIR", Path(folder)):
            result = chain.invoke({"question": "研究室", "chat_history": ""})
            self.assertEqual(len(list(Path(folder).glob("*.json"))), 1)
        self.assertEqual(len(result["documents"]), 1)
        self.assertEqual(result["documents"][0].metadata["chunk_id"], "room")
        self.assertIn("預約研究室", result["answer"])
        self.assertNotIn("預約圖書", result["answer"])

    def test_fusion_treats_braces_in_query_as_user_text(self):
        from types import SimpleNamespace
        from langchain_core.documents import Document
        from langchain_core.runnables import RunnableLambda
        from chunks_to_vs import retrieve_with_rag_fusion

        def rewrite(prompt):
            self.assertIn("{研究室}", prompt.to_string())
            return "1. 場地預約"

        store = SimpleNamespace(similarity_search=lambda q, k: [Document(page_content=q)])
        result = retrieve_with_rag_fusion("{研究室}", store, RunnableLambda(rewrite), 1, 2)
        self.assertEqual(result["generated_queries"], ["場地預約", "{研究室}"])
        self.assertEqual(len(result["results"]), 2)

    def test_no_evidence_skips_generation_and_returns_text_by_default(self):
        from langchain_core.runnables import RunnableLambda
        from qa_chat import build_chain

        chain = build_chain(
            RunnableLambda(lambda _: []),
            RunnableLambda(lambda _: self.fail("unexpected generation")),
        )
        self.assertEqual(chain.invoke({"question": "?", "chat_history": ""}), "在提供的文件中找不到答案")


@unittest.skipUnless(find_spec("chromadb") and find_spec("langchain_community"), "Install Chroma to test persistence")
class IndexTest(unittest.TestCase):
    def test_create_and_reopen_in_existing_empty_directory(self):
        from chunks_to_vs import create_or_load_chroma_vectorstore, retrieve_basic

        class TinyEmbeddings:
            def embed_documents(self, texts):
                return [self.embed_query(text) for text in texts]

            def embed_query(self, text):
                return [float("借" in text), float("換" in text)]

        rows = [
            {"content": "借書", "metadata": {"chunk_id": "loan", "page": None}},
            {"content": "換書", "metadata": {"chunk_id": "exchange"}},
        ]
        with TemporaryDirectory() as folder, patch.dict("os.environ", {"ANONYMIZED_TELEMETRY": "False"}):
            for _ in range(2):
                index = create_or_load_chroma_vectorstore(folder, rows, TinyEmbeddings())
                hits = retrieve_basic(index, "借", k=4)["results"]
                self.assertEqual([hit["metadata"]["chunk_id"] for hit in hits], ["loan", "exchange"])
