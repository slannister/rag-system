import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, List

from dotenv import load_dotenv
from langchain.memory import ConversationBufferMemory
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnablePassthrough

import chunks_to_vs

load_dotenv()

LOG_DIR = Path("./qa_logs")
# LOG_DIR = Path("./user_qa_logs")
TS0 = datetime.now().strftime("%Y%m%d_%H%M%S")        # 每次執行獨立時間
CHAT_LOG_PATH = LOG_DIR / f"chat_history_{TS0}.jsonl" # 對話紀錄（JSONL）
RETRIEVAL_DIR = LOG_DIR / "retrieval"                 # 每次檢索結果（JSON）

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
    vectorstore: Any
    reranker: Any
    base_retrieval_k: int
    final_top_n: int

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        """
        LangChain Retriever 的核心實作方法。
        """
        # 初步檢索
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

        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"retrieval_{ts}.json"
        chunks_to_vs.save_retrieval_results(
            data_to_save=reranked_data,
            output_filepath=filename,
            output_dir=RETRIEVAL_DIR   # 你原本的資料夾
        )
        # 保留檢索來源
        final_docs = []
        for item in reranked_data.get('results', []):
            doc = Document(
                page_content=item.get('content', ''),
                metadata=item.get('metadata', {})
            )
            final_docs.append(doc)

        return final_docs


def build_retriever():
    from sentence_transformers import CrossEncoder

    return CustomRerankRetriever(
        vectorstore=chunks_to_vs.load_index(),
        reranker=CrossEncoder(chunks_to_vs.RERANKER_MODEL, max_length=chunks_to_vs.EMBEDDING_MAX_LENGTH),
        base_retrieval_k=200,
        final_top_n=5,
    )


def build_llm(llm_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"):
    from langchain_community.llms.huggingface_pipeline import HuggingFacePipeline
    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

    print(f"正在從 Hugging Face Hub 載入 LLM: {llm_model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(llm_model_name)
    model = AutoModelForCausalLM.from_pretrained(
        llm_model_name,
        torch_dtype="auto",
        device_map="auto",
    )
    pipe = pipeline(
        "text-generation", 
        model=model, 
        tokenizer=tokenizer, 
        max_new_tokens=1024,
        # temperature=0.1, 
        # top_p=0.95, 
        repetition_penalty=1.15, 
        return_full_text=False,
        do_sample=False
    )
    llm = HuggingFacePipeline(pipeline=pipe)
    print("LLM 載入完成。")
    return llm

def build_llm_from_gguf(repo_id: str, 
                        filename: str,
                        ):
    """ GGUF 專用的 LLM 建構 """
    from huggingface_hub import hf_hub_download
    from langchain_community.llms.llamacpp import LlamaCpp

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

def build_chain(retriever, llm, *, with_sources=False):
    """Return a string by default, or the answer and the documents used to generate it."""
    retrieve = RunnableLambda(lambda x: x["question"]) | retriever
    context = RunnableLambda(lambda x: "\n\n".join(doc.page_content for doc in x["documents"]))
    generate = RunnablePassthrough.assign(context=context) | build_prompt() | llm | StrOutputParser()
    answer = RunnableBranch(
        (lambda x: not x["documents"], lambda _: "在提供的文件中找不到答案"),
        generate,
    )
    chain = RunnablePassthrough.assign(documents=retrieve)
    if with_sources:
        return chain.assign(answer=answer)
    return chain | answer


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

def run_chat_loop(chain, memory: ConversationBufferMemory, langfuse_handler=None):
    import opencc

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

        raw_output = chain.invoke(
            {"question": user_s, "chat_history": chat_history_text},
            config={
                "callbacks": [langfuse_handler] if langfuse_handler else [],
                # (可選) 附加額外元數據到這次追蹤
                "metadata": {
                    "user_input_original_tw": user_input,
                    "langfuse_session_id": f"chat-session-{TS0}", # 將 session_id 也加入 metadata 方便篩選
                }
            }
        )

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
    chain = build_chain(build_retriever(), build_llm())
    memory = ConversationBufferMemory(
        memory_key="chat_history", input_key="question",
        output_key="answer", return_messages=True
    )
    handler = None
    if os.getenv("RAG_ENABLE_LANGFUSE") == "1":
        from langfuse.langchain import CallbackHandler

        handler = CallbackHandler()
    run_chat_loop(chain, memory, handler)


if __name__ == "__main__":
    main()
