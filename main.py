from document_loader import load_and_split_documents_markdown_indent
from vector_store import get_embeddings, load_or_create_vector_store
from qa_chain import build_qa_chain
from dotenv import load_dotenv
import os
from datetime import datetime

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# 加載 .env 文件中的環境變數
load_dotenv()

# 每次執行建立一個新的 log 檔案
LOG_DIR = "rag_logs"
os.makedirs(LOG_DIR, exist_ok=True)
log_filename = f"log_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.md"
log_path = os.path.join(LOG_DIR, log_filename)

def log_qa_interaction(query, retrieved_docs, answer, log_file=log_path):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"## 🕒 {timestamp}\n")
        f.write(f"**使用者問題**：{query}\n\n")

        f.write("**🔍 檢索段落預覽：**\n")
        for i, doc in enumerate(retrieved_docs):
            score = doc.metadata.get("score", "N/A")
            preview = doc.metadata.get("preview", doc.page_content[:80].replace('\n', ' '))
            f.write(f"- 段落 {i+1}（Score: {score}）: {preview}...\n")

        f.write(f"\n**🤖 回答：**\n{answer}\n\n---\n\n")

def preview_retrieved_docs(retriever, query):
    # print(f"\n🔎 [檢索中] 使用者提問：{query}")
    results = retriever.get_relevant_documents(query)
    if not results:
        # print("⚠️ 無檢索結果。")
        return
    
    # print(f"🔹 共檢索到 {len(results)} 筆資料：")
    for i, doc in enumerate(results):
        score = doc.metadata.get('score', 'N/A')
        preview = doc.metadata.get('preview', doc.page_content[:80].replace('\n', ' '))
        # print(f"\n🔸 段落 {i+1}")
        # print(f"  └─ 相似度分數: {score}")
        # print(f"  └─ 摘要: {preview}...")

def main():
    """
    執行完整的 RAG (Retrieval-Augmented Generation) 流程。
    """
    print("--- 啟動 RAG 流程 ---")
    
    # 1. 載入並切分文件
    # 假設您的 Markdown 檔案位於 'markdownFile/' 目錄下
    # file_path = "./markdownFile/KTL-QM-01_管理政策.md"
    # docs_split = load_and_split_documents_markdown_indent(file_path)
    # if not docs_split:
    #     return

    all_docs = []
    folder_path = "./markdownFile/"

    for filename in os.listdir(folder_path):
        if filename.endswith(".md"):
            file_path = os.path.join(folder_path, filename)
            print(f"載入文件：{filename}")
            docs = load_and_split_documents_markdown_indent(file_path)
            all_docs.extend(docs)

    if not all_docs:
        print("⚠️ 沒有載入任何文件")
        return

    # 2. 獲取嵌入模型
    embeddings, model_name = get_embeddings(model_name="Qwen/Qwen3-Embedding-0.6B") # BAAI/bge-large-zh-v1.5, Qwen/Qwen3-Embedding-8B
    if not embeddings:
        return
        
    # # 3. 載入或創建向量資料庫
    # vector_store = load_or_create_vector_store(docs_split, 
    #                                            embeddings, 
    #                                            model_name=model_name)
    
    vector_store = load_or_create_vector_store(all_docs, 
                                               embeddings, 
                                               model_name=model_name)

    if not vector_store:
        return

    # 4. 建立問答鏈
    qa_chain = build_qa_chain(vector_store)
    if not qa_chain:
        return
    
    # 5. 進行問答
    print("\n--- RAG 系統已準備就緒，您可以開始提問了！(輸入 'exit' 離開) ---")
    while True:
        user_question = input("您的問題: ")
        if user_question.lower() == 'exit':
            print("感謝您的使用，再見！")
            break

        print("正在處理問題...")
        try:
            # 使用 invoke 函式來執行問答鏈
            answer = qa_chain.invoke(user_question, return_only_outputs=False)
            retrieved_docs = answer.get('source_documents', [])
            print("\n--- 回答 ---")
            print(answer['result'])

            # 顯示檢索摘要 + 寫入 log
            preview_retrieved_docs(qa_chain.retriever, user_question)
            log_qa_interaction(user_question, retrieved_docs, answer['result'])
        except Exception as e:
            print(f"處理問題時發生錯誤：{e}")

if __name__ == "__main__":
    main()
