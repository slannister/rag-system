#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
執行方式：
    python qa_chat_conversational.py
"""

import os
import sys
import warnings
import opencc
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain_community.llms.huggingface_pipeline import HuggingFacePipeline
from langchain.prompts import PromptTemplate
from langchain.schema.runnable import RunnablePassthrough, RunnableLambda
from langchain.schema.output_parser import StrOutputParser

from langchain.memory import ConversationBufferMemory
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

from retrieval_module import (
    find_md_files,
    create_chunks_from_files,
    chunks_to_documents,
    create_retriever,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)


def build_llm(llm_model_name: str):
    """建立 HF 文字生成管線並包成 LangChain LLM。"""
    print(f"正在從 Hugging Face Hub 載入模型: {llm_model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(llm_model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        llm_model_name,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=1024,
        temperature=0.1,
        top_p=0.95,
        repetition_penalty=1.15,
        return_full_text=False,
    )
    llm = HuggingFacePipeline(pipeline=pipe)
    print("模型載入完成。")
    return llm


def build_prompt():
    """建立能接收 chat_history 的 Prompt。"""
    prompt_template_text = """
# 角色
你是一个严谨的文档问答助手。

# 对话历史（供你理解上下文；如与文件来源冲突，以文件来源为准）
{chat_history}

# 任务规则
1. 你的唯一任务是根据下面提供的“文件来源”来回答用户的“问题”。
2. 回答内容必须完全引自“文件来源”，不得包含任何外部信息或个人推断。
3. 如果信息不足，无法回答，你的标准回答是：“根据提供的资料，我无法回答这个问题。”
4. 所有回答都必须使用简体中文。

# 文件来源
{context}

# 问题
{question}

# 回答
"""
    return PromptTemplate(
        input_variables=["context", "question", "chat_history"],
        template=prompt_template_text,
    )


def build_chain(retriever, llm):
    """建立可多輪使用的 LCEL 鏈，確保 retriever 只收到 question 字串。"""
    prompt = build_prompt()

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {
            # 僅將 question 字串送進各處
            "question": RunnableLambda(lambda x: x["question"]),
            "chat_history": RunnableLambda(lambda x: x["chat_history"]),
            "context": RunnableLambda(lambda x: x["question"]) | retriever | format_docs,
        }
        | prompt
        | llm
        | StrOutputParser()   # 確保輸出為純字串
    )
    return chain


def format_chat_history_for_prompt(messages):
    """
    將 memory 裡的訊息轉成可放進 prompt 的純文字。
    """
    if isinstance(messages, str):
        return messages

    lines = []
    for msg in messages or []:
        if isinstance(msg, HumanMessage):
            lines.append(f"使用者：{msg.content}")
        elif isinstance(msg, AIMessage):
            lines.append(f"助手：{msg.content}")
        elif isinstance(msg, BaseMessage):
            role = msg.type or "訊息"
            lines.append(f"{role}：{msg.content}")
        else:
            lines.append(str(msg))
    return "\n".join(lines).strip()


def ensure_text(o) -> str:
    """將任意物件轉為字串（保險起見）。"""
    if isinstance(o, str):
        return o
    if isinstance(o, dict):
        # 常見欄位名稱
        for key in ("text", "answer", "output"):
            if key in o and isinstance(o[key], str):
                return o[key]
        # 退而求其次：取第一個值
        try:
            first_val = next(iter(o.values()))
            return ensure_text(first_val)
        except Exception:
            return str(o)
    return str(o)


def run_chat_loop(chain, retriever, memory: ConversationBufferMemory):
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
            print("掰掰～")
            break
        if not user_input:
            continue

        # 繁轉簡
        user_s = cc_t2s.convert(user_input)

        # 取出 memory 並格式化
        mem_vars = memory.load_memory_variables({})  # {"chat_history": [messages]}
        chat_history_msgs = mem_vars.get("chat_history", [])
        chat_history_text = format_chat_history_for_prompt(chat_history_msgs)

        # 執行鏈：鏈的輸入是一個 dict，內含 question 與 chat_history
        raw_output = chain.invoke({"question": user_s, "chat_history": chat_history_text})
        answer_s = ensure_text(raw_output)  # 保證為字串

        # 存回記憶（用簡體存，也可改回原文）
        memory.save_context({"question": user_s}, {"answer": answer_s})

        # 簡轉繁後輸出
        answer_tw = cc_s2tw.convert(answer_s)
        print(f"助手> {answer_tw}\n")


def main():
    # ---------- 1) 檔案與文件載入 ----------
    ROOT_DIR = "./clean_markdownFile"
    if not os.path.exists(ROOT_DIR):
        print(f"錯誤：找不到資料夾 '{ROOT_DIR}'。請確認你的 Markdown 檔案都放在這個資料夾底下。")
        sys.exit(1)

    files_to_process = [os.path.join(ROOT_DIR, name) for name in os.listdir(ROOT_DIR)]
    md_files = find_md_files(files_to_process)
    chunks = create_chunks_from_files(md_files)
    filename_to_fullpath = {os.path.basename(p): p for p in md_files}
    docs = chunks_to_documents(chunks, filename_to_fullpath)
    print(f"已從 {len(md_files)} 個檔案中，建立 {len(docs)} 個 LangChain Document。")

    # ---------- 2) 參數設定 ----------
    EMBEDDING_MODEL = "intfloat/multilingual-e5-large-instruct"
    LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"  # 你可改 "Qwen/Qwen3-4B-Instruct-2507"
    K1_FOR_RETRIEVAL = 1

    print("\n--- 正在建立文件檢索器 (Retriever) ---")
    retriever = create_retriever(
        docs=docs,
        embedding_model_name=EMBEDDING_MODEL,
        persist_dir_base="./chroma_store",
        k=K1_FOR_RETRIEVAL,
    )

    print("\n--- 正在建立問答鏈 (QA Chain) ---")
    llm = build_llm(LLM_MODEL)
    chain = build_chain(retriever, llm)

    # ---------- 3) 建立對話記憶 ----------
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        input_key="question",
        output_key="answer",
        return_messages=True,
    )

    # ---------- 4) 啟動互動式對話 ----------
    run_chat_loop(chain, retriever, memory)


if __name__ == "__main__":
    main()
