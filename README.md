# Chinese document QA with inspectable retrieval

Ask a question in Chinese and inspect the exact passages supplied to the language model. The Streamlit app and the command-line chat share a Chroma index, a two-stage retriever, and a local Qwen generator.

繁體中文文件問答系統。你可以先用內建的圖書館範例測試檢索排序，再啟動模型版，展開每則回答下方的「檢視檢索段落」核對原文。

## Try retrieval offline

Run these commands at the repository root with Python 3.11 or later. The default demo needs only the standard library. It runs without model weights, credentials, or private documents.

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

Use a fresh Python 3.11 environment. The first model run downloads weights from Hugging Face and creates a local index. Start with the synthetic corpus.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export RAG_CHUNKS_DIR=examples/chunks
python retrieval_eval.py --neural
python -m streamlit run app.py
```

For terminal chat, run `python qa_chat.py` in the same environment. The neural evaluation always uses the example corpus, with five candidates and three final passages, so you can compare the two retrieval modes without loading Qwen.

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

The standard library tests check ranking, invalid scores, source IDs, cache identity, and the fixture labels. Run the same test command after installing the chat dependencies to include LangChain and Chroma integration tests. Those tests use fixed embeddings and a local prompt reader so they never need model downloads.
