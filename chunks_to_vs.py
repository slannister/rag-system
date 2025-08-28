import os
import json
from typing import List, Dict, Any
from datetime import datetime
import re

import torch
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_huggingface.llms import HuggingFacePipeline
from langchain.schema import Document, StrOutputParser
from langchain.prompts import ChatPromptTemplate
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from sentence_transformers import CrossEncoder

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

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
def load_chunks_from_directories(directory_paths: List[str]) -> List[Dict[str, Any]]:
    """
    從一個或多個指定目錄中讀取所有 JSON 檔案，並將其內容（chunks）合併到一個列表中。

    Args:
        directory_paths (List[str]): 包含 chunk JSON 檔案的多個目錄路徑列表。

    Returns:
        List[Dict[str, Any]]: 包含所有來源 chunks 的單一列表。
    """
    all_chunks = []
    print(f"開始從 {len(directory_paths)} 個來源目錄載入檔案...")

    # 遍歷您提供的每一個目錄路徑
    for directory_path in directory_paths:
        if not os.path.isdir(directory_path):
            print(f"警告：找不到目錄 '{directory_path}'，已跳過。")
            continue

        print(f"  - 正在處理目錄: '{directory_path}'")
        files_found = 0
        for filename in os.listdir(directory_path):
            if filename.endswith('.json'):
                files_found += 1
                file_path = os.path.join(directory_path, filename)
                with open(file_path, 'r', encoding='utf-8') as f:
                    try:
                        data = json.load(f)
                        if isinstance(data, list):
                            all_chunks.extend(data)
                    except json.JSONDecodeError:
                        print(f"    警告：檔案 '{filename}' 格式錯誤，無法解析 JSON。")
        if files_found == 0:
            print(f"    注意：在目錄 '{directory_path}' 中未找到任何 .json 檔案。")

    print(f"\n總共載入 {len(all_chunks)} 個 chunks。\n")
    return all_chunks

# --- 2. 初始化 Hugging Face 模型 ---
def initialize_embedding_model(model_name: str, max_length: int) -> HuggingFaceEmbeddings:
    # print(f"正在初始化嵌入模型: '{model_name}'...")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model_kwargs = {'device': device,  
                    "trust_remote_code": True}
    encode_kwargs = {'normalize_embeddings': True}
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )
    embeddings.client.max_seq_length = max_length
    # print("模型初始化成功。\n")
    return embeddings

def initialize_llm_model(model_name: str) -> HuggingFacePipeline:
    # print(f"正在從 Hugging Face Hub 載入生成式 LLM: '{model_name}'...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, 
                                              trust_remote_code=True,)
    model = AutoModelForCausalLM.from_pretrained(model_name, 
                                                 torch_dtype="auto",
                                                 device_map="auto",
                                                 trust_remote_code=True,)
    pipe = pipeline("text-generation", 
                    model=model, 
                    tokenizer=tokenizer, 
                    max_new_tokens=256, 
                    do_sample=False,
                    repetition_penalty=1.1,
                    return_full_text=False)
    
    hf_llm = HuggingFacePipeline(pipeline=pipe)
    # print(f"生成式 LLM '{model_name}' 載入成功\n")
    # print(f"device set at {model.device}")
    return hf_llm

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
        # print(f"從 '{persist_directory}' 載入已存在的 Chroma 向量儲存庫...")
        vectorstore = Chroma(
            persist_directory=persist_directory,
            embedding_function=embedding_model
        )
        # print("Chroma 向量儲存庫載入成功。\n")
        return vectorstore
    
    print(f"向量儲存庫不存在於 '{persist_directory}'，正在創建新的儲存庫...")
    
    # 在創建時透過 collection_metadata 指定空間度量為 "cosine"
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"}
    )
    # print(f"新的 Chroma 向量儲存庫已成功創建 (使用 Cosine Similarity) 並保存至 '{persist_directory}'。\n")
    return vectorstore

# --- 4. 【檢索並儲存結果】 ---
def retrieve_basic(
    vectorstore: Chroma,
    query: str,
    k: int
) -> Dict[str, Any]:
    """
    執行基礎的相似度搜尋，並回傳格式化後的結果字典。
    """
    # print(f"正在執行基礎檢索: '{query}' (Top {k})")
    results_with_scores = vectorstore.similarity_search_with_score(query, k=k)

    results_list = []
    for i, (doc, score) in enumerate(results_with_scores, 1):
        results_list.append({
            'rank': i,
            'score_cosine_distance': score,
            'content': doc.page_content,
            'metadata': doc.metadata
        })

    # 建立包含所有資訊的頂層物件並回傳
    final_data = {
        'query': query,
        'top_k_requested': k,
        'results': results_list
    }
    return final_data

def retrieve_with_rag_fusion(
    query: str,
    vectorstore: Chroma,
    llm: HuggingFacePipeline,
    k_retrieval: int,
    top_n_final: int
) -> Dict[str, Any]:
    """
    執行 'Multi-Query + RAG-Fusion' 流程，並回傳最終結果字典。
    """
    # --- STAGE 1 & 2: 生成查詢並獨立檢索 (邏輯不變) ---
    # print("--- [階段 1/3] 開始生成子查詢 ---")
    template = f"""
    你是一位「換句話說的高手」，擅長將原始查詢用不同角度與語意改寫成多個查詢，提升檢索多樣性與召回效果。

    ***請遵守以下規則：***
    - 請生成 5 條不同表述的查詢（每條聚焦澄清語意或切入角度不同）
    - 請以「純查詢文字」形式輸出每一條，之間僅用換行分隔，開頭不要有數字編號、標點、引號或其他多餘說明

    原始查詢：{query}

    輸出查詢：
    """
    prompt = ChatPromptTemplate.from_template(template)
    generate_queries_chain = prompt | llm | StrOutputParser() | (lambda x: [line.strip() for line in x.split('\n') if line.strip()])
    sub_queries = generate_queries_chain.invoke({"query": query})
    postprocess_sub_queries = [re.sub(r'^\d+\. ', '', sq) for sq in sub_queries[:5]]
    postprocess_sub_queries.append(query)
    # print("成功生成以下子查詢:")
    for q in postprocess_sub_queries:
        print(f"{q}")

    # print("\n--- [階段 2/3] 開始對每個子查詢進行獨立檢索 ---")
    all_results = [vectorstore.similarity_search(q, k=k_retrieval) for q in postprocess_sub_queries]
    # print(f"已完成 {len(all_results)} 個列表的檢索。")

    # --- STAGE 3: 倒數排名融合 (RRF) (邏輯不變) ---
    # print("\n--- [階段 3/3] 開始執行倒數排名融合 (RRF) ---")
    RRF_K = 60
    fused_scores = {}
    for docs in all_results:
        for rank, doc in enumerate(docs, 1):
            if doc.page_content not in fused_scores:
                fused_scores[doc.page_content] = {"doc": doc, "score": 0}
            fused_scores[doc.page_content]["score"] += 1 / (RRF_K + rank)

    reranked_results = sorted(fused_scores.values(), key=lambda x: x["score"], reverse=True)
    final_docs = reranked_results[:top_n_final]
    # print(f"RRF 完成，已選出 Top {len(final_docs)} 份最相關文件。")

    # --- 格式化結果 ---
    results_list = []
    for i, item in enumerate(final_docs, 1):
        results_list.append({
            'final_rank': i,
            'rag_fusion_score': item['score'],
            'content': item['doc'].page_content,
            'metadata': item['doc'].metadata
        })

    final_data_to_return = {
        'query': query,
        'top_k_requested': top_n_final,
        'generated_queries': postprocess_sub_queries,
        'results': results_list
    }
    
    return final_data_to_return

# --- 5. Cross-Encoder 重排函式 ---
def rerank_with_cross_encoder(
    query: str,
    retrieved_data: Dict[str, Any],
    reranker: CrossEncoder,
    top_n_final: int
) -> Dict[str, Any]:
    """
    使用 Cross-Encoder 對第一階段的檢索結果進行重排。

    Args:
        query: 使用者的原始查詢。
        retrieved_data: 從 retrieve_basic 或 retrieve_with_rag_fusion 得到的結果字典。
        reranker: 已初始化的 CrossEncoder 模型。
        top_n_final: 最終需要回傳的 top-N 筆結果。

    Returns:
        一個包含重排後結果的新字典。
    """
    # print("\n--- [精排階段] 開始執行 Cross-Encoder 重排 ---")
    
    candidate_docs = retrieved_data.get('results', [])
    if not candidate_docs:
        # print("沒有候選文件可供重排。")
        return retrieved_data

    # 準備 Cross-Encoder 的輸入
    reranker_inputs = [[query, doc['content']] for doc in candidate_docs]
    
    # 預測相關度分數
    scores = reranker.predict(reranker_inputs)
    
    # 將分數加入到文件中
    for doc, score in zip(candidate_docs, scores):
        doc['rerank_score'] = float(score)

    # 根據 rerank_score 進行降序排序
    sorted_candidates = sorted(candidate_docs, key=lambda x: x['rerank_score'], reverse=True)
    
    # 選取最終的 Top-N 結果
    final_results = sorted_candidates[:top_n_final]

    # 更新排名
    for i, doc in enumerate(final_results, 1):
        doc['final_rank'] = i
    
    # print(f"重排完成，已選出 Top {len(final_results)} 份最相關文件。")

    # 建立一個新的結果字典並回傳
    reranked_data = retrieved_data.copy()
    reranked_data['results'] = final_results
    reranked_data['top_k_requested'] = top_n_final
    
    return reranked_data

def save_retrieval_results(
    data_to_save: Dict[str, Any],
    output_filepath: str,
    output_dir: str = "retrieval_logs"
) -> None:
    """
    將檢索結果的字典儲存為 JSON 檔案。

    Args:
        data_to_save: 包含查詢和結果的字典。
        output_filepath: 輸出的檔案名稱。
        output_dir: 儲存檔案的目錄名稱。
    """
    if not data_to_save or not data_to_save.get('results', []):
        print("沒有結果可以儲存。")
        return

    # 確保輸出目錄存在
    os.makedirs(output_dir, exist_ok=True)
    full_path = os.path.join(output_dir, output_filepath)

    # 儲存到 JSON 檔案
    try:
        with open(full_path, 'w', encoding='utf-8') as f:
            json.dump(data_to_save, f, ensure_ascii=False, indent=4)
        # print(f"檢索結果已成功儲存至 '{full_path}'\n")
    except Exception as e:
        print(f"儲存結果失敗: {e}\n")

# --- 主程式執行流程 ---
if __name__ == "__main__":
    # --- 參數設定 ---
    CHUNK_DIRECTORIES = [
        # "./chunkFile_DocLevel",
        # "./chunkFile_SecLevel",
        "./chunkFile_SecLevel_split"
    ]
    EMBEDDING_MODEL = "intfloat/multilingual-e5-large-instruct"
    EMBEDDING_MAX_LENGTH = 512
    PERSIST_DIRECTORY = f"./chroma_store_{EMBEDDING_MODEL.split('/')[1]}"
    LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
    RERANKER_MODEL = "BAAI/bge-reranker-base"
    WITH_RAG_FUSION = False
    RERANK = True

    BASE_RETRIEVAL_K = 200 # 基本的檢索數量
    TOP_K_FINAL = 100      # 融合後的檢索數量
    FINAL_TOP_N = 5        # Rerank 後的最後檢索數量

    user_query = "教育續練該如何規劃"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"retrieval_results_{timestamp}.json"

    # --- 載入/創建向量儲存庫 ---
    chunks = load_chunks_from_directories(CHUNK_DIRECTORIES)
    embedding_model = initialize_embedding_model(EMBEDDING_MODEL, EMBEDDING_MAX_LENGTH)
    vectorstore = create_or_load_chroma_vectorstore(
        persist_directory=PERSIST_DIRECTORY,
        chunks=chunks,
        embedding_model=embedding_model
    )

    llm = initialize_llm_model(LLM_MODEL)
    
    if RERANK:
        # print(f"正在初始化 Reranker 模型: '{RERANKER_MODEL}'...")
        reranker = CrossEncoder(RERANKER_MODEL, max_length=512)
    
    if not WITH_RAG_FUSION: # 使用基礎檢索
        retrieved_data = retrieve_basic(
                vectorstore=vectorstore,
                query=user_query,
                k=BASE_RETRIEVAL_K
            )
    else: # 使用 RAG-Fusion 檢索
        retrieved_data = retrieve_with_rag_fusion(
            query=user_query,
            vectorstore=vectorstore,
            llm=llm,
            k_retrieval=BASE_RETRIEVAL_K,
            top_n_final=TOP_K_FINAL
        )
    
    # 預設要儲存的資料為第一階段的結果
    data_to_save = retrieved_data

    # 重排 (Rerank)
    if RERANK:
        reranked_data = rerank_with_cross_encoder(
            query=user_query,
            retrieved_data=retrieved_data,
            reranker=reranker,
            top_n_final=FINAL_TOP_N
        )
        # 將要儲存的資料更新為重排後的結果
        data_to_save = reranked_data

    save_retrieval_results(
        data_to_save=data_to_save,
        output_filepath=output_filename,
    )