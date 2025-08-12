from document_loader import load_and_split_documents_markdown_indent
from document_loader_v2 import create_chunks_from_files
from vector_store import get_embeddings, load_or_create_vector_store
from qa_chain import build_qa_chain
import os
from datetime import datetime

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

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
    results = retriever.get_relevant_documents(query)
    
    for i, doc in enumerate(results):
        score = doc.metadata.get('score', 'N/A')
        preview = doc.metadata.get('preview', doc.page_content[:80].replace('\n', ' '))

def main():
    """
    執行完整的 RAG (Retrieval-Augmented Generation) 流程。
    """
    print("--- 啟動 RAG 流程 ---")

    all_docs = []
    # file_path = "./markdownFile/KTL-QM-01_管理政策.md"
    # all_docs.extend(load_and_split_documents_markdown_indent(file_path))

    # folder_path = "./clean_markdownFile/"
    # for filename in os.listdir(folder_path):
    #     if filename.endswith(".md"):
    #         file_path = os.path.join(folder_path, filename)
    #         # print(f"載入文件：{file_path}")
    #         document_chunks = load_and_split_documents_markdown_indent(file_path)
    #         all_docs.extend(document_chunks)

    files_to_process = [os.path.join("./clean_markdownFile", md_file)
                         for md_file in os.listdir("./clean_markdownFile")]
    # 執行 chunk 創建函式
    document_chunks = create_chunks_from_files(files_to_process)
    all_docs.extend(document_chunks)
    
    # 獲取嵌入模型
    embeddings, model_name = get_embeddings(model_name="Qwen/Qwen3-Embedding-0.6B")
    vector_store = load_or_create_vector_store(all_docs, embeddings, model_name=model_name)

    # 建立問答鏈
    qa_chain = build_qa_chain(vector_store)

    # 進行問答
    print("\n--- RAG 系統已準備就緒，您可以開始提問了！(輸入 'exit' 離開) ---")
    while True:
        user_question = input("您的問題: ")
        if user_question.lower() == 'exit':
            print("感謝您的使用，再見！")
            break

        print("正在處理問題...")
        try:
            # 使用 invoke 函式來執行問答鏈
            answer = qa_chain.invoke(user_question, return_only_outputs=True)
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
