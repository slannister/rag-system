import warnings
import opencc
import json
from pathlib import Path
from datetime import datetime
from flask import Flask, request, jsonify, render_template

import chunks_to_vs  # 匯入您的資料處理模組
from typing import List
from sentence_transformers import CrossEncoder
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain.schema import Document

from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain_community.llms.huggingface_pipeline import HuggingFacePipeline
from langchain.prompts import PromptTemplate
from langchain.schema.runnable import RunnableLambda
from langchain.schema.output_parser import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# --- 全域變數和初始化 ---
# 確保在應用程式啟動時只執行一次

# 1. 參數設定
CHUNK_DIRECTORIES = ["./chunkFile_SecLevel_split"]
EMBEDDING_MODEL = "intfloat/multilingual-e5-large-instruct"
EMBEDDING_MAX_LENGTH = 512
PERSIST_DIRECTORY = f"./chroma_store_{EMBEDDING_MODEL.split('/')[1]}"
LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
RERANKER_MODEL = "BAAI/bge-reranker-base"
BASE_RETRIEVAL_K = 200
FINAL_TOP_N = 5

# 繁簡轉換器
cc_t2s = opencc.OpenCC("tw2s")
cc_s2tw = opencc.OpenCC("s2twp")

# 日誌設定
LOG_DIR = Path("./user_qa_logs")
TS0 = datetime.now().strftime("%Y%m%d_%H%M%S")
CHAT_LOG_PATH = LOG_DIR / f"chat_history_{TS0}.jsonl"
RETRIEVAL_DIR = LOG_DIR / "retrieval"
LOG_DIR.mkdir(parents=True, exist_ok=True)
RETRIEVAL_DIR.mkdir(parents=True, exist_ok=True)

def _ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def append_jsonl(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")

# 2. 自訂檢索器
class CustomRerankRetriever(BaseRetriever):
    vectorstore: any
    reranker: CrossEncoder
    base_retrieval_k: int
    final_top_n: int

    class Config:
        arbitrary_types_allowed = True

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> List[Document]:
        retrieved_data = chunks_to_vs.retrieve_basic(
            vectorstore=self.vectorstore, query=query, k=self.base_retrieval_k
        )
        reranked_data = chunks_to_vs.rerank_with_cross_encoder(
            query=query, retrieved_data=retrieved_data, reranker=self.reranker, top_n_final=self.final_top_n
        )
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"retrieval_{ts}.json"
        chunks_to_vs.save_retrieval_results(
            data_to_save=reranked_data, output_filepath=filename, output_dir=RETRIEVAL_DIR
        )
        final_docs = [
            Document(page_content=item.get('content', ''), metadata=item.get('metadata', {}))
            for item in reranked_data.get('results', [])
        ]
        return final_docs

# 3. LLM 和 RAG 鏈的建立函式
def build_llm(llm_model_name: str):
    print(f"正在從 Hugging Face Hub 載入 LLM: {llm_model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(llm_model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        llm_model_name, torch_dtype="auto", device_map="auto", trust_remote_code=True
    )
    pipe = pipeline(
        "text-generation", model=model, tokenizer=tokenizer, max_new_tokens=1024,
        temperature=0.1, top_p=0.95, repetition_penalty=1.15, return_full_text=False
    )
    llm = HuggingFacePipeline(pipeline=pipe)
    print("LLM 載入完成。")
    return llm

def build_prompt():
    return PromptTemplate(
        input_variables=["context", "question", "chat_history"],
        template="""
### 角色
你是嚴謹的文件問答助手。

### 歷史對話
{chat_history}

### 規則
- 僅可依據 <context>…</context> 回答；不得使用外部知識。
- 若上下文不足以回答，請回答：「我不知道」或「在提供的文件中找不到答案」。
- 回答請使用中文。

### Context
<context>
{context}
</context>

### Question
{question}

### Answer
"""
    )

def build_chain(retriever, llm):
    prompt = build_prompt()
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    return (
        {
            "question": RunnableLambda(lambda x: x["question"]),
            "chat_history": RunnableLambda(lambda x: x["chat_history"]),
            "context": RunnableLambda(lambda x: x["question"]) | retriever | format_docs,
        }
        | prompt
        | llm
        | StrOutputParser()
    )

def format_chat_history_for_prompt(history):
    lines = []
    for msg in history:
        if msg['type'] == 'human':
            lines.append(f"使用者：{msg['content']}")
        elif msg['type'] == 'ai':
            lines.append(f"助手：{msg['content']}")
    return "\n".join(lines).strip()

# --- 載入模型和建立 RAG 鏈 ---
print("--- 正在準備資料和向量庫 ---")
chunks = chunks_to_vs.load_chunks_from_directories(CHUNK_DIRECTORIES)
embedding_model = chunks_to_vs.initialize_embedding_model(EMBEDDING_MODEL, EMBEDDING_MAX_LENGTH)
vectorstore = chunks_to_vs.create_or_load_chroma_vectorstore(
    persist_directory=PERSIST_DIRECTORY, chunks=chunks, embedding_model=embedding_model
)

print("\n--- 正在建立檢索器 (Retriever) ---")
reranker_model = CrossEncoder(RERANKER_MODEL, max_length=EMBEDDING_MAX_LENGTH)
custom_retriever = CustomRerankRetriever(
    vectorstore=vectorstore, reranker=reranker_model,
    base_retrieval_k=BASE_RETRIEVAL_K, final_top_n=FINAL_TOP_N
)

print("\n--- 正在建立問答鏈 (QA Chain) ---")
llm = build_llm(LLM_MODEL)
chain = build_chain(custom_retriever, llm)

print("\n--- 應用程式準備完成，等待請求 ---")


# --- Flask 應用程式 ---
app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json()
    user_input = data.get("question", "").strip()
    chat_history = data.get("history", []) # 從前端接收歷史紀錄

    if not user_input:
        return jsonify({"error": "問題不可為空"}), 400

    # 繁轉簡
    user_s = cc_t2s.convert(user_input)

    # 格式化歷史紀錄
    chat_history_text = format_chat_history_for_prompt(chat_history)

    # 執行鏈
    raw_output = chain.invoke({"question": user_s, "chat_history": chat_history_text})
    answer_s = str(raw_output)

    # 簡轉繁
    answer_tw = cc_s2tw.convert(answer_s)

    # 記錄日誌
    append_jsonl(CHAT_LOG_PATH, {
        "timestamp": _ts(),
        "user_input_tw": user_input,
        "answer_tw": answer_tw,
        "chat_history": chat_history # 記錄當前的對話歷史
    })

    return jsonify({"answer": answer_tw})

if __name__ == "__main__":
    # 注意：在生產環境中，應使用 Gunicorn 或 uWSGI 等 WSGI 伺服器
    app.run(host="0.0.0.0", port=5000, debug=False)