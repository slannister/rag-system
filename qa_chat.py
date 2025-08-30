import opencc
import json
from pathlib import Path
from datetime import datetime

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
from langchain.memory import ConversationBufferMemory
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

from huggingface_hub import hf_hub_download
from langchain_community.llms.llamacpp import LlamaCpp  # 直接輸出文字的 LLM 介面

from langfuse.langchain import CallbackHandler

from dotenv import load_dotenv
load_dotenv()  # 把 .env 的內容放進 process env

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

LOG_DIR = Path("./qa_logs")
# LOG_DIR = Path("./user_qa_logs")
TS0 = datetime.now().strftime("%Y%m%d_%H%M%S")        # 每次執行獨立時間
CHAT_LOG_PATH = LOG_DIR / f"chat_history_{TS0}.jsonl" # 對話紀錄（JSONL）
RETRIEVAL_DIR = LOG_DIR / "retrieval"                 # 每次檢索結果（JSON）
LOG_DIR.mkdir(parents=True, exist_ok=True)            
RETRIEVAL_DIR.mkdir(parents=True, exist_ok=True)     

def _ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def append_jsonl(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)  # 保險
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")

class CustomRerankRetriever(BaseRetriever):
    """
    一個自訂的 Retriever，它封裝了 retrieve_basic 和 rerank_with_cross_encoder 的邏輯。
    """
    vectorstore: any
    reranker: CrossEncoder
    base_retrieval_k: int
    final_top_n: int

    class Config:
        # 允許在 Pydantic 模型中使用像 CrossEncoder 這樣的自訂類型
        arbitrary_types_allowed = True

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        """
        LangChain Retriever 的核心實作方法。
        """
        # 步驟 1: 呼叫您在 chunks_to_vs.py 中定義的基礎檢索函式
        retrieved_data = chunks_to_vs.retrieve_basic(
            vectorstore=self.vectorstore,
            query=query,
            k=self.base_retrieval_k
        )

        # 步驟 2: 呼叫您在 chunks_to_vs.py 中定義的重排函式
        reranked_data = chunks_to_vs.rerank_with_cross_encoder(
            query=query,
            retrieved_data=retrieved_data,
            reranker=self.reranker,
            top_n_final=self.final_top_n
        )

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"retrieval_{ts}.json"
        chunks_to_vs.save_retrieval_results(
            data_to_save=reranked_data,
            output_filepath=filename,
            output_dir=RETRIEVAL_DIR   # 你原本的資料夾
        )
        # 步驟 3: 將重排後的字典結果轉換回 LangChain 的 Document 物件列表
        final_docs = []
        for item in reranked_data.get('results', []):
            doc = Document(
                page_content=item.get('content', ''),
                metadata=item.get('metadata', {})
            )
            final_docs.append(doc)

        return final_docs
    
def build_llm(llm_model_name: str):
    print(f"正在從 Hugging Face Hub 載入 LLM: {llm_model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(llm_model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        llm_model_name,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True,
    )
    pipe = pipeline(
        "text-generation", 
        model=model, 
        tokenizer=tokenizer, 
        max_new_tokens=1024,
        temperature=0.1, 
        top_p=0.95, 
        repetition_penalty=1.15, 
        return_full_text=False
    )
    llm = HuggingFacePipeline(pipeline=pipe)
    print("LLM 載入完成。")
    return llm

def build_llm_from_gguf(repo_id: str, 
                        filename: str,
                        ):
    """ GGUF 專用的 LLM 建構 """
    # 直接從 HF 抓 gguf 檔
    model_path = hf_hub_download(repo_id=repo_id, filename=filename)
    llm = LlamaCpp(
        model_path=model_path,
        n_ctx=4096,
        n_gpu_layers=-1,   # Apple Silicon 可設 >0 用 Metal
        temperature=0.1,
        max_tokens=1024,
        repeat_penalty=1.15,
        verbose=False,
    )
    return llm

def build_prompt():
    prompt_template_text = """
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
    return PromptTemplate(
        input_variables=["context", "question", "chat_history"],
        template=prompt_template_text,
    )

def build_chain(retriever, llm):
    prompt = build_prompt()
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    chain = (
        {
            "question": RunnableLambda(lambda x: x["question"]),
            "chat_history": RunnableLambda(lambda x: x["chat_history"]),
            "context": RunnableLambda(lambda x: x["question"]) | retriever | format_docs,
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain

def format_chat_history_for_prompt(messages):
    if isinstance(messages, str): 
        return messages
    
    lines = []
    for msg in messages or []:
        if isinstance(msg, HumanMessage): 
            lines.append(f"使用者：{msg.content}")
        elif isinstance(msg, AIMessage): 
            lines.append(f"助手：{msg.content}")
        else: 
            lines.append(str(msg))
    return "\n".join(lines).strip()

def run_chat_loop(chain, memory: ConversationBufferMemory, langfuse_handler: CallbackHandler):
    cc_t2s = opencc.OpenCC("tw2s")
    cc_s2tw = opencc.OpenCC("s2twp")

    print("\n===== 進入對話模式（輸入 exit/quit 結束）=====\n")
    while True:
        try:
            user_input = input("使用者> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n離開對話。")
            break
        if user_input.lower() in {"exit", "quit"}:
            print("助手> 掰掰～")
            break
        if not user_input: 
            continue

        # 繁轉簡
        user_s = cc_t2s.convert(user_input)

        # 取出 memory 並格式化
        mem_vars = memory.load_memory_variables({})
        chat_history_text = format_chat_history_for_prompt(mem_vars.get("chat_history", []))

        # 執行鏈：鏈的輸入是一個 dict，內含 question 與 chat_history      
        # raw_output = chain.invoke({"question": user_s, "chat_history": chat_history_text})
        
        # --- 修改 chain.invoke() 呼叫 ---
        # 執行鏈：鏈的輸入是一個 dict，內含 question 與 chat_history
        # 透過 config 參數傳入 callbacks
        # print("正在執行問答鏈並傳送追蹤至 Langfuse...")
        raw_output = chain.invoke(
            {"question": user_s, "chat_history": chat_history_text},
            config={
                "callbacks": [langfuse_handler],
                # (可選) 附加額外元數據到這次追蹤
                "metadata": {
                    "user_input_original_tw": user_input,
                    "langfuse_session_id": f"chat-session-{TS0}", # 將 session_id 也加入 metadata 方便篩選
                }
            }
        )
        # -------------------------------

        answer_s = str(raw_output)

        # 存回記憶（用簡體存，也可改回原文）
        memory.save_context({"question": user_s}, {"answer": answer_s})
        
        # 簡轉繁後輸出
        answer_tw = cc_s2tw.convert(answer_s)
        print(f"助手> {answer_tw}\n")

        append_jsonl(CHAT_LOG_PATH, {
            "timestamp": _ts(),
            "user_input_tw": user_input,
            "answer_tw": answer_tw
        })

def main():
    # ---------- 1) 參數設定 ----------
    CHUNK_DIRECTORIES = [
                        #  "./chunkFile_DocLevel", 
                        #  "./chunkFile_SecLevel",
                         "./chunkFile_SecLevel_split"
                         ]
    EMBEDDING_MODEL = "intfloat/multilingual-e5-large-instruct"
    EMBEDDING_MAX_LENGTH = 512
    PERSIST_DIRECTORY = f"./chroma_store_{EMBEDDING_MODEL.split('/')[1]}"
    LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
    RERANKER_MODEL = "BAAI/bge-reranker-base"
    
    BASE_RETRIEVAL_K = 200  # 初步檢索的數量
    FINAL_TOP_N = 5        # 經過 Reranker 後最終交給 LLM 的數量

    # ---------- 2) 使用匯入的模組準備資料和向量庫 ----------
    chunks = chunks_to_vs.load_chunks_from_directories(CHUNK_DIRECTORIES)

    embedding_model = chunks_to_vs.initialize_embedding_model(EMBEDDING_MODEL, EMBEDDING_MAX_LENGTH)
    vectorstore = chunks_to_vs.create_or_load_chroma_vectorstore(
        persist_directory=PERSIST_DIRECTORY, chunks=chunks, embedding_model=embedding_model
    )

    # ---------- 3) 建立整合您自訂函式的檢索器 (Retriever) ----------
    print("\n--- 正在建立整合您自訂函式的檢索器 (Retriever) ---")
    
    print(f"正在初始化 Reranker 模型: '{RERANKER_MODEL}'...")
    reranker_model = CrossEncoder(RERANKER_MODEL, max_length=EMBEDDING_MAX_LENGTH)
    print("Reranker 模型初始化成功。")
    
    # 初始化您的自訂 Retriever
    custom_retriever = CustomRerankRetriever(
        vectorstore=vectorstore,
        reranker=reranker_model,
        base_retrieval_k=BASE_RETRIEVAL_K,
        final_top_n=FINAL_TOP_N
    )
    print("已成功建立使用您自訂流程的檢索器。")

    # ---------- 4) 建立問答鏈 (QA Chain) ----------
    print("\n--- 正在建立問答鏈 (QA Chain) ---")
    llm = build_llm(LLM_MODEL)
    # 將您的自訂 retriever 傳入鏈中
    chain = build_chain(custom_retriever, llm)

    # ---------- 5) 建立對話記憶 ----------
    memory = ConversationBufferMemory(
        memory_key="chat_history", input_key="question",
        output_key="answer", return_messages=True
    )

    # +++ LANGFUSE 整合：初始化 Handler +++
    # 我們使用 TS0 來建立一個獨特的 session_id，這樣在 Langfuse UI 中可以輕鬆地找到這次完整的對話
    print("\n--- 正在初始化 Langfuse 追蹤 ---")
    langfuse_handler = CallbackHandler()
    print("Langfuse Handler 初始化成功。")

    # ---------- 6) 啟動互動式對話 ----------
    # run_chat_loop(chain, memory)
    run_chat_loop(chain, memory, langfuse_handler)

if __name__ == "__main__":
    main()