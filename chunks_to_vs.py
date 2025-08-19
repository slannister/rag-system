import os
import json
from typing import List, Dict, Any
from datetime import datetime

import torch
from langchain.schema import Document
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# --- Metadata 處理函式 ---
def _flatten_value(v: Any) -> Any:
    """將 metadata 的值轉為 Chroma 支援的基本型別（字串、數字、布林值）。"""
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, list):
        return " | ".join([str(_flatten_value(x)) for x in v])
    if isinstance(v, dict):
        items = []
        for k, vv in v.items():
            items.append(f"{k}={_flatten_value(vv)}")
        return "; ".join(items)
    return str(v)

def process_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """遍歷 metadata 字典，並將其中所有複雜的值扁平化為字串。"""
    processed_meta = {}
    if not metadata:
        return processed_meta
    for k, v in metadata.items():
        processed_meta[k] = _flatten_value(v)
    return processed_meta

# --- 1. 從目錄載入 Chunks ---
def load_chunks_from_directory(directory_path: str) -> List[Dict[str, Any]]:
    all_chunks = []
    print(f"從 '{directory_path}' 目錄開始載入檔案...")
    if not os.path.isdir(directory_path):
        print(f"錯誤：目錄 '{directory_path}' 不存在。")
        return []
    for filename in os.listdir(directory_path):
        if filename.endswith('.json'):
            file_path = os.path.join(directory_path, filename)
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, list):
                    all_chunks.extend(data)
    print(f"總共載入 {len(all_chunks)} 個 chunks。\n")
    return all_chunks

# --- 2. 初始化 Hugging Face 嵌入模型 ---
def initialize_embedding_model(model_name: str) -> HuggingFaceEmbeddings:
    print(f"正在初始化嵌入模型: '{model_name}'...")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model_kwargs = {'device': device}
    encode_kwargs = {'normalize_embeddings': True}
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )
    print("模型初始化成功。\n")
    return embeddings

# --- 3. 創建或載入 Chroma 向量儲存庫 ---
def create_or_load_chroma_vectorstore(
    persist_directory: str,
    chunks: List[Dict[str, Any]],
    embedding_model: HuggingFaceEmbeddings
) -> Chroma:
    """
    如果 Chroma 向量儲存庫已存在，則從本地載入；
    否則，創建一個新的（使用 Cosine Similarity）並保存到本地。
    """
    documents = [
        Document(
            page_content=chunk.get('content', ''),
            metadata=process_metadata(chunk.get('metadata', {}))
        )
        for chunk in chunks
    ]
    if not documents:
        print("錯誤：沒有可用的文件來創建或更新向量儲存庫。")
        return None

    if os.path.exists(persist_directory):
        print(f"從 '{persist_directory}' 載入已存在的 Chroma 向量儲存庫...")
        vectorstore = Chroma(
            persist_directory=persist_directory,
            embedding_function=embedding_model
        )
        print("Chroma 向量儲存庫載入成功。\n")
        return vectorstore
    
    print(f"向量儲存庫不存在於 '{persist_directory}'，正在創建新的儲存庫...")
    
    # 在創建時透過 collection_metadata 指定空間度量為 "cosine"
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"}
    )
    print(f"新的 Chroma 向量儲存庫已成功創建 (使用 Cosine Similarity) 並保存至 '{persist_directory}'。\n")
    return vectorstore

# --- 4. 【檢索並儲存結果】 ---
def retrieve_and_save_results(
    vectorstore: Chroma,
    query: str,
    k: int,
    output_filepath: str
) -> Dict[str, Any]:
    """對給定的查詢執行相似度搜尋，將包含排名等完整資訊的結果儲存到 JSON 檔案，並回傳。"""
    print(f"正在對查詢進行檢索: '{query}'")
    print(f"檢索前 {k} 個最相關的文件...")

    results_with_scores = vectorstore.similarity_search_with_score(query, k=k)

    # 格式化檢索出的文件列表
    results_list = []
    for i, (doc, score) in enumerate(results_with_scores, 1):
        results_list.append({
            'rank': i,
            'score_cosine_distance': score,
            'content': doc.page_content,
            'metadata': doc.metadata
        })

    # 建立包含所有資訊的頂層物件
    final_data_to_save = {
        'query': query,
        'top_k_requested': k,
        'results': results_list
    }

    if not results_list:
        print("找不到任何相關的文件。")
    
    # 確保 rag_logs 目錄存在
    output_dir = "rag_logs"
    os.makedirs(output_dir, exist_ok=True)
    full_path = os.path.join(output_dir, output_filepath)

    # 儲存到 JSON 檔案
    try:
        with open(full_path, 'w', encoding='utf-8') as f:
            json.dump(final_data_to_save, f, ensure_ascii=False, indent=4)
        print(f"檢索結果已成功儲存至 '{full_path}'\n")
    except Exception as e:
        print(f"儲存結果失敗: {e}\n")

    return final_data_to_save

# --- 主程式執行流程 ---
if __name__ == "__main__":
    # --- 參數設定 ---
    CHUNKS_DIRECTORY = "./chunkFile_2"
    PERSIST_DIRECTORY = "./chroma_db_cos" 
    MODEL_NAME = "intfloat/multilingual-e5-large-instruct"

    # --- 步驟 1-3: 載入/創建向量儲存庫 ---
    chunks = load_chunks_from_directory(CHUNKS_DIRECTORY)
    embedding_model = initialize_embedding_model(MODEL_NAME)
    vectorstore = create_or_load_chroma_vectorstore(
        persist_directory=PERSIST_DIRECTORY,
        chunks=chunks,
        embedding_model=embedding_model
    )

    # --- 步驟 4: 呼叫新函式執行檢索 ---
    user_query = "管理審查應該是什麼時候執行"
    top_k = 50
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"retrieval_results_{timestamp}.json"

    retrieved_results = retrieve_and_save_results(
        vectorstore=vectorstore,
        query=user_query,
        k=top_k,
        output_filepath=output_filename
    )
