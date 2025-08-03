import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain_community.llms import HuggingFacePipeline
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

def get_llm(model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"):
    """
    設定並返回一個基於本地 HuggingFace Pipeline 的語言模型實例。
    此版本已優化，以提高在 macOS 上的載入成功率，並提供詳細錯誤提示。

    Args:
        model_name (str): 本地 Hugging Face 模型的名稱。

    Returns:
        HuggingFacePipeline: 本地語言模型實例。
    """
    print(f"--- 載入本地模型: {model_name} ---")
    try:
        # 檢查並使用可用的硬體加速 (MPS for Mac)
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"使用裝置: {device}")
        
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype="auto",
            trust_remote_code=True,
            low_cpu_mem_usage=True
        )
        
        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=512,
        )
        print("本地模型載入成功。")
        return HuggingFacePipeline(pipeline=pipe)
    except Exception as e:
        print(f"載入本地模型時發生錯誤：{e}")
        return None

def build_qa_chain(vector_store):
    """
    建立一個檢索問答 (RetrievalQA) 鏈。

    Args:
        vector_store: 向量資料庫實例。

    Returns:
        RetrievalQA: 檢索問答鏈實例。
    """
    print("--- 建立 RetrievalQA 鏈 ---")
    llm = get_llm()
    if not llm:
        print("錯誤：無法載入語言模型，QA 鏈建立失敗。")
        return None
        
    prompt_template = """
    <|im_start|>system
    你是一位專業助理，請根據下列內容回答問題，不要編造答案。
    <|im_end|>
    <|im_start|>user
    文件內容：
    {context}

    問題：
    {question}
    <|im_end|>
    <|im_start|>assistant
    """

    PROMPT = PromptTemplate(
        template=prompt_template, input_variables=["context", "question"]
    )
    
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever(search_kwargs={"k": 5}),
        chain_type_kwargs={"prompt": PROMPT},
        return_source_documents=True
    )
    print("RetrievalQA 鏈建立成功。")
    # lst = qa_chain.retriever.get_relevant_documents("實驗室應有人員,不考慮其所負的其他責任,具有所需的授權與資源執行其任務") # 看一下找出來的是哪些文件
    # print(lst)
    return qa_chain
