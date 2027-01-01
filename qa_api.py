"""Loopback-only development API for the Next.js document reader."""

import argparse
import json
import logging
from http import HTTPStatus
from wsgiref.simple_server import make_server

from retrieval_eval import EXAMPLES, BigramReranker, CharacterIndex, search

MAX_BYTES = 96 * 1024


def passage(text, metadata):
    return {
        "id": str(metadata.get("chunk_id") or metadata.get("section_title") or ""),
        "source": str(metadata.get("source") or "文件"),
        "text": text,
    }


class LibraryDemo:
    def __init__(self):
        chunks = json.loads((EXAMPLES / "chunks/library.json").read_text(encoding="utf-8"))
        self.index = CharacterIndex(chunks)
        self.reranker = BigramReranker()
        self.status = {
            "mode": "offline",
            "preview": [passage(row["content"], row["metadata"]) for row in chunks],
        }

    def ask(self, question, history):
        _, hits = search(self.index, self.reranker, question)
        sources = [
            passage(hit["content"], hit["metadata"])
            for hit in hits if hit["rerank_score"] > 0
        ]
        return {"mode": "offline", "answer": None, "sources": sources}


class ModelQA:
    status = {"mode": "neural", "preview": []}

    def __init__(self):
        import opencc
        from qa_chat import build_chain, build_llm, build_retriever

        self.to_simplified = opencc.OpenCC("tw2s")
        self.to_traditional = opencc.OpenCC("s2twp")
        self.chain = build_chain(build_retriever(), build_llm(), with_sources=True)

    def ask(self, question, history):
        result = self.chain.invoke({
            "question": self.to_simplified.convert(question),
            "chat_history": self.to_simplified.convert(history),
        })
        return {
            "mode": "neural",
            "answer": self.to_traditional.convert(result["answer"]),
            "sources": [passage(doc.page_content, doc.metadata) for doc in result["documents"]],
        }


def parse_request(environ):
    if environ.get("CONTENT_TYPE", "").split(";")[0].strip().lower() != "application/json":
        raise ValueError
    length = int(environ.get("CONTENT_LENGTH") or 0)
    if not 0 < length <= MAX_BYTES:
        raise ValueError
    payload = json.loads(environ["wsgi.input"].read(length).decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError
    question = payload.get("question")
    if not isinstance(question, str) or not 0 < len(question.strip()) <= 1000:
        raise ValueError
    history = payload.get("history", [])
    if not isinstance(history, list) or len(history) > 4:
        raise ValueError
    lines = []
    for turn in history:
        if not isinstance(turn, dict):
            raise ValueError
        for key, speaker in (("question", "使用者"), ("answer", "助手")):
            value = turn.get(key)
            if not isinstance(value, str) or len(value) > 4096:
                raise ValueError
            lines.append(f"{speaker}：{value}")
    return question.strip(), "\n".join(lines)


def application(engine):
    def app(environ, start_response):
        def reply(status, body):
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            start_response(f"{status.value} {status.phrase}", [
                ("Content-Type", "application/json; charset=utf-8"),
                ("Cache-Control", "no-store"),
                ("Content-Length", str(len(data))),
            ])
            return [data]

        route = (environ["REQUEST_METHOD"], environ["PATH_INFO"])
        if route == ("GET", "/api/status"):
            return reply(HTTPStatus.OK, engine.status)
        if route != ("POST", "/api/ask"):
            return reply(HTTPStatus.NOT_FOUND, {"error": "找不到此路徑。"})
        try:
            question, history = parse_request(environ)
        except (ValueError, RecursionError):
            return reply(HTTPStatus.BAD_REQUEST, {"error": "請檢查問題格式或縮短問題。"})
        try:
            return reply(HTTPStatus.OK, engine.ask(question, history))
        except Exception:
            logging.exception("Document search failed")
            return reply(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "文件查詢失敗，請檢查後端服務。"})

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neural", action="store_true", help="Load E5, BGE and Qwen at startup.")
    args = parser.parse_args()
    engine = ModelQA() if args.neural else LibraryDemo()
    with make_server("127.0.0.1", 8765, application(engine)) as server:
        print(f"Serving {engine.status['mode']} on http://127.0.0.1:8765", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
