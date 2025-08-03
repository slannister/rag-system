# 引入必要的函式庫
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_community.llms import HuggingFacePipeline
import os

# 假設您有一個名為 'doc.txt' 的文件
# 內容包含一些資訊和來源
doc_content = """
# 管理政策
## 資料保密
實驗室所有管理及技術上相關資料均應保密。
- 管理文件、資料與記錄。
- 結果報告（包含測試分析紀錄表）。
- 採購資料（報價單、合約...）。
- 其他經管理階層開會討論所認定之資料。

# 人員管理
所有人員均需接受教育訓練。
- 新進人員訓練。
- 定期在職訓練。
- 安全規範講習。
"""

# 將文件內容寫入 'doc.txt'
with open("doc.txt", "w", encoding="utf-8") as f:
    f.write(doc_content)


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

def setup_rag_system_with_metadata(llm):
    """
    建立一個包含 metadata 處理的 RAG 系統。

    Args:
        llm: 語言模型實例。

    Returns:
        RetrievalQA: 檢索問答鏈實例。
    """
    print("--- 開始設定 RAG 系統 (含 metadata) ---")

    # 1. 資料載入與切分
    # 在這裡，我們將 'source' 作為 metadata 載入
    loader = TextLoader("doc.txt", encoding="utf-8")
    documents = loader.load()

    # 針對 markdown 格式進行切分
    # 這裡我們使用 RecursiveCharacterTextSplitter，但更進階的切分器
    # 可以在切分時自動保留標題等資訊
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
    docs = text_splitter.split_documents(documents)

    # 增加 metadata 到每個切塊
    for i, doc in enumerate(docs):
        doc.metadata = {
            "source": f"doc.txt",
            "chunk_id": i + 1,
            # 可以從文件內容中提取更多資訊，例如：
            # "document_section": "資料保密"
        }
        print(f"切塊 {doc.metadata['chunk_id']} 內容: {doc.page_content}")
        print(f"切塊 {doc.metadata['chunk_id']} metadata: {doc.metadata}")
        print("-" * 20)

    # 2. Embedding 與向量資料庫建立
    # 這裡使用 BGE Embedding 模型
    embedding_model = HuggingFaceBgeEmbeddings(model_name="BAAI/bge-large-zh-v1.5")

    # 建立向量資料庫
    vector_store = Chroma.from_documents(docs, embedding_model)
    print("向量資料庫建立完成。")

    # 3. 建立帶有檢索功能的 QA 鏈
    # 這一步至關重要，我們需要調整 Prompt Template
    # 讓它能將 metadata 納入考量

    # 調整 Prompt Template，加入 {source} 變數
    prompt_template = """
    ### Instruction: 你是一個基於提供的文件內容回答問題的助手。
    請根據下面的上下文（context）來回答問題（question）。
    如果無法從提供的上下文找到答案，請誠實地回答你不知道。
    不要編造答案。

    每個上下文都會標註來源，請在回答時也引用來源。
    例如: "根據 [doc.txt] 的內容，..."

    ### 上下文:
    {context}

    ### 問題:
    {question}

    答案:
    """

    PROMPT = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    # 使用 from_chain_type 建立 RetrievalQA 鏈，並傳入 llm 參數
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever(search_kwargs={"k": 2}),
        chain_type_kwargs={"prompt": PROMPT}
    )

    print("--- RAG 系統設定完成 ---")
    return qa_chain

# 在實際應用中，您會在這裡呼叫這個函式並傳入您的 LLM
if __name__ == "__main__":
    # 1. 載入 LLM 模型
    llm = get_llm()
    if not llm:
        print("無法載入 LLM 模型，退出程式。")
    else:
        # 2. 建立 RAG 系統
        qa_chain = setup_rag_system_with_metadata(llm)

        # 3. 執行查詢
        question = "實驗室需要保密的文件有哪些？"
        print(f"\n問題: {question}")
        response = qa_chain.invoke({"query": question})
        print(f"答案: {response['result']}")

        question2 = "所有人員均需接受哪些訓練？"
        print(f"\n問題: {question2}")
        response2 = qa_chain.invoke({"query": question2})
        print(f"答案: {response2['result']}")

    # 刪除測試文件
    os.remove("doc.txt")
    print("\n測試文件 doc.txt 已刪除。")
