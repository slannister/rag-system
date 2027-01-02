# Folio · Chinese document QA with Next.js

Ask a question in Chinese and inspect the exact passages behind each result. The [Next.js App Router frontend](web/app/page.tsx) uses TypeScript and a [local Python API](qa_api.py). Start with a small offline collection, then switch the same interface to your own documents and a local Qwen model.

繁體中文文件問答系統。先試著問「研究室要提前多久預約？」。點選「核對原文」查看來源與段落編號。啟用本機模型後，可在同一個對話中追問，並逐則核對回答。

## Try it in 30 seconds

[Download the standalone demo](demo/index.html) using GitHub's Download raw file button, then open the HTML in a browser. No account, Python service or model is required.

點選「研究室要提前多久預約？」核對「場地須知」的原文，再選擇自己的 TXT 或 Markdown 文件，輸入文件裡的關鍵字。切換文件或重新整理會清空對話。

The browser reader accepts one UTF-8 text or Markdown file up to 256 KiB. It splits nonempty lines into numbered passages and returns up to three matches using character pairs and words. It never sends the chosen file or its queries to the Python API. The browser demo shows excerpts. Use the separate neural mode below for generated answers. The evaluation scores below apply to the Python fixture only.

```mermaid
flowchart TD
    A[React reader] --> B[Private file or browser demo]
    A --> C[Python API]
    B --> D[Local matching]
    C --> E[Offline library]
    C --> F[Chroma and reranker]
    F --> G[Qwen]
    D --> H[Reader with sources]
    E --> H
    G --> H
```

Recreate the portable version with `cd web && node scripts/build-demo.mjs` after installing the frontend. The build script uses esbuild 0.28.1 through npx. Run `node --test tests/reader.test.mjs` from the project root with Node.js 24.

## Start the web app

Use Python 3.11 or later for the API. The default demo uses only the standard library and eight fictional library policies. It needs no credentials or model weights.

In the first terminal, run the API from the repository root.

```bash
python3 qa_api.py
```

In a second terminal, use Node.js 24 and pnpm 11 to start Next.js.

```bash
cd web
pnpm install --frozen-lockfile
pnpm dev --hostname 127.0.0.1
```

Open [Folio](http://127.0.0.1:3000/) and choose `研究室要提前多久預約？`. Look for the passage `room` from 場地須知. Offline mode lists passages with overlapping character pairs and skips generation. Use Shift+Enter to insert a line break and Enter to submit. Refreshing clears browser conversations. In model mode, retrieval logs on disk can still contain queries and document text.

### Local API

[Next.js rewrites](web/next.config.mjs) forward two same-origin requests to the Python service at `127.0.0.1:8765`. Keep both processes on loopback. This single-request development server has no authentication.

- `GET /api/status` returns the current `mode` and a `preview` of the example corpus. The preview is empty in model mode.
- `POST /api/ask` takes JSON with a `question` of up to 1,000 characters and an optional `history` of up to four question/answer pairs. The response includes `mode`, `answer` (null offline), and ranked `sources` with `id`, `source`, and `text`.

## Try retrieval at the command line

Run these commands at the repository root.

```bash
python3 retrieval_eval.py --query "研究室要提前多久預約？"
python3 retrieval_eval.py
python3 -m unittest discover -s tests -v
```

The first result should be `[room] 研究室可提前三天線上預約，每次使用兩小時。` The demo returns ranked evidence. The chat application below adds answer generation.

### What the scores mean

[Sixteen questions](examples/questions.json) each point to one of [eight synthetic library policies](examples/chunks/library.json). Both modes run the same candidate formatting, reranking, and metric code. The offline mode uses cosine similarity between sets of characters. It reranks up to five candidates by the number of shared character pairs. Ties preserve the original order.

| Offline stage | Hit@1 | MRR@3 |
| --- | ---: | ---: |
| Character cosine | 0.875 | 0.906 |
| Bigram overlap | 0.875 | 0.906 |

The expected passage ranked first for 14 questions, second for one, and outside the top three for one. Hit@1 counts first-place matches. MRR@3 averages the reciprocal of the expected passage's rank and scores misses as zero.

The second stage did not improve either score. Try `圖書館的卡片弄丟了怎麼辦？` and compare it with the policy wording `借書證遺失`. The vocabulary gap is a useful test for a semantic retriever. These figures describe this small lexical example only. They say nothing about neural retrieval accuracy or generated answers.

## Run the model pipeline

Stop the offline API with Ctrl+C and leave Next.js running. Use a fresh Python 3.11 environment. The first model run downloads weights from Hugging Face and creates a local index. Start with the synthetic corpus.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export RAG_CHUNKS_DIR=examples/chunks
python retrieval_eval.py --neural
python qa_api.py --neural
```

Once the models are ready, refresh Folio and check for 本機模型. The previous Streamlit interface remains in `app.py` for compatibility. For terminal chat, run `python qa_chat.py` in the same environment. The neural evaluation always uses the example corpus, with five candidates and three final passages, so you can compare the two retrieval modes without loading Qwen.

| Step | Chat behavior |
| --- | --- |
| Index | `intfloat/multilingual-e5-large-instruct` embeds chunks for cosine search in Chroma. |
| Retrieve | Chroma returns up to 200 candidates. `BAAI/bge-reranker-base` scores question and passage pairs and selects up to five. |
| Answer | `Qwen/Qwen2.5-1.5B-Instruct` receives the question, history, and selected passages. Empty retrieval skips generation. |
| Inspect | The web app displays the passages from that same retrieval. A retrieved passage alone cannot prove that a generated claim is correct. |

### Use your own documents

Set `RAG_CHUNKS_DIR` to a folder of UTF-8 JSON arrays matching [the sample](examples/chunks/library.json). Give each passage a non-empty `content` string and a unique `metadata.chunk_id`. Without the variable, the loader tries `chunkFile_SecLevel_split_v2` first, then `chunkFile_SecLevel_split`.

Restart the chat process after editing the corpus. The index directory includes a digest of the chunks, embedding model name, and sequence length. Changing those inputs builds a new index and leaves earlier directories intact. The first run after upgrading also rebuilds legacy indexes.

Chat logs and retrieved text stay in `qa_logs/` by default. Keep logs, indexes, and private corpora outside version control. CLI tracing requires a separate Langfuse installation, credentials, and `RAG_ENABLE_LANGFUSE=1`. The separate `evaluate_ragas.py` experiment requires Ragas, Datasets, a configured external judge, and a labeled dataset. It can send document text to that provider.

## Verify changes

From `web/`, check the frontend and serve the production build locally with the Python API running.

```bash
pnpm build
pnpm typecheck
pnpm start --hostname 127.0.0.1
```

The standard library tests check the API, ranking, invalid scores, source IDs, cache identity, and the fixture labels. Run the same test command after installing the chat dependencies to include LangChain and Chroma integration tests. Those tests use fixed embeddings and a local prompt reader so they never need model downloads.
