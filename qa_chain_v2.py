import os
import opencc

from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain_community.llms.huggingface_pipeline import HuggingFacePipeline
from langchain.prompts import PromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# 匯入您原有的模組，我們將重複使用其中的函數
from retrieval_module import (
    find_md_files,
    create_chunks_from_files,
    chunks_to_documents,
    create_retriever,
)

def create_qa_chain(retriever, llm_model_name: str):
    """
    建立並回傳一個完整的 RAG 問答鏈。

    Args:
        retriever: LangChain 的 retriever 物件。
        llm_model_name (str): 要從 Hugging Face Hub 下載的生成式模型名稱。

    Returns:
        A LangChain runnable sequence (the QA chain).
    """
    print(f"正在從 Hugging Face Hub 載入模型: {llm_model_name}...")
    
    # 1. 載入 Hugging Face 模型和 Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(llm_model_name)
    model = AutoModelForCausalLM.from_pretrained(
        llm_model_name,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True  # 對於某些模型是必要的
    )

    # 2. 建立一個 text-generation pipeline
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=1024,  # 設定生成答案的最大長度
        temperature=0.1,      # 溫度設低一點，讓回答更具確定性
        top_p=0.95,
        repetition_penalty=1.15,
        # do_sample=False,       
        return_full_text=False
    )
    
    # 3. 將 pipeline 包裝成 LangChain 可用的 LLM
    llm = HuggingFacePipeline(pipeline=pipe)
    print("模型載入完成。")

    # 4. 設計提示模板 (Prompt Template)
    # 這個模板是 RAG 的精髓，它指導 LLM 如何利用檢索到的上下文。
    prompt_template_text = """
    # 角色
    你是一个严谨的文档问答助手。

    # 任务规则
    1.  你的唯一任务是根据下面提供的“文件来源”来回答用户的“问题”。
    2.  回答内容必须完全引自“文件来源”，不得包含任何外部信息或个人推断。
    3.  如果信息不足，无法回答，你的标准回答是：“根据提供的资料，我无法回答这个问题。”
    4.  所有回答都必须使用简体中文。

    # 文件来源
    {context}

    # 问题
    {question}

    # 回答
    """
    
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=prompt_template_text,
    )

    # 5. 使用 LangChain Expression Language (LCEL) 建立鏈
    # 這是一個現代且推薦的作法
    def format_docs(docs):
        # 將檢索到的文件內容合併成一個字串
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain


if __name__ == "__main__":
    # --- 1. 文件載入與分割 ---
    ROOT_DIR = "./clean_markdownFile"
    if not os.path.exists(ROOT_DIR):
        print(f"錯誤：找不到資料夾 '{ROOT_DIR}'。請確認您的 Markdown 檔案都放在這個資料夾底下。")
        exit()
        
    files_to_process = [os.path.join(ROOT_DIR, name) for name in os.listdir(ROOT_DIR)]
    md_files = find_md_files(files_to_process)

    chunks = create_chunks_from_files(md_files)
    filename_to_fullpath = {os.path.basename(p): p for p in md_files}
    
    docs = chunks_to_documents(chunks, filename_to_fullpath)
    print(f"已從 {len(md_files)} 個檔案中，建立 {len(docs)} 個 LangChain Document。")

    # --- 2. 參數設定 ---
    USER_QUERY = "內部稽核在一月執行可以？"
    cc_t2s = opencc.OpenCC('tw2s')
    user_query_simplified = cc_t2s.convert(USER_QUERY)
    K1_FOR_RETRIEVAL = 1  # 檢索最相關的文件給 LLM 參考
    
    # 用於建立向量資料庫的 Embedding 模型
    EMBEDDING_MODEL = "intfloat/multilingual-e5-large-instruct" 
    
    # 用於生成答案的 LLM 模型
    LLM_GENERATION_MODEL = "Qwen/Qwen2.5-1.5B-Instruct" 
    # LLM_GENERATION_MODEL = "Qwen/Qwen3-4B-Instruct-2507" 

    # --- 3. 建立檢索器 (Retriever) ---
    print("\n--- 正在建立文件檢索器 (Retriever) ---")
    retriever = create_retriever(
        docs=docs,
        embedding_model_name=EMBEDDING_MODEL,
        persist_dir_base="./chroma_store",
        k=K1_FOR_RETRIEVAL
    )
    
    # --- 4. 建立並執行 QA 鏈 ---
    print("\n--- 正在建立問答鏈 (QA Chain) ---")
    qa_chain = create_qa_chain(retriever, LLM_GENERATION_MODEL)
    
    print("\n--- 執行問答鏈 ---")
    print(f"使用者問題: {USER_QUERY}")
    
    # .invoke() 是執行鏈的標準方法
    answer = qa_chain.invoke(user_query_simplified)
    
    print("\n--- AI 生成的答案 ---")
    cc = opencc.OpenCC('s2twp') 
    traditional_answer = cc.convert(answer)
    print(traditional_answer)
