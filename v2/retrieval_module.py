import torch
from typing import List, Dict, Tuple
from langchain.docstore.document import Document
from langchain.schema.retriever import BaseRetriever # 新增 type hint
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from sentence_transformers.cross_encoder import CrossEncoder

import os
import datetime

from document_loader_v2 import create_chunks_from_files


def find_md_files(path_list: List[str]) -> List[str]:
    """
    從給定的路徑列表中遞歸尋找所有 .md 結尾的 Markdown 檔案。

    Args:
        path_list (List[str]): 一個包含檔案或目錄路徑的列表。

    Returns:
        List[str]: 所有找到的 Markdown 檔案的絕對路徑列表，並已去除重複項。
    """
    files = []
    for p in path_list:
        if os.path.isdir(p):
            for root, _, names in os.walk(p):
                for name in names:
                    if name.lower().endswith(".md"):
                        files.append(os.path.join(root, name))
        else:
            if p.lower().endswith(".md"):
                files.append(p)
    # de-dup while preserving order
    seen = set()
    ordered = []
    for fp in files:
        if fp not in seen:
            ordered.append(fp)
            seen.add(fp)
    return ordered


def doc_id_from_name(filename: str) -> str:
    """
    從檔名中提取一個簡潔的文件 ID。
    例如：'ProjectA_Internal_Audit.md' -> 'ProjectA'
    """
    stem = os.path.splitext(os.path.basename(filename))[0]
    return stem.split("_")[0] if "_" in stem else stem


def chunks_to_documents(chunks: List[Dict], source_lookup: Dict[str, str]) -> List[Document]:
    """
    將由 `create_chunks_from_files` 產生的字典列表，轉換為 LangChain 框架中標準的 Document 物件列表。
    這樣做可以讓後續的 LangChain 元件（如向量資料庫）直接使用。

    Args:
        chunks (List[Dict]): 格式為 [{ 'source': <檔名>, 'content': <文字> }, ...] 的列表。
        source_lookup (Dict[str, str]): 一個將檔名映射到其完整路徑的字典。

    Returns:
        List[Document]: LangChain 的 Document 物件列表，每個物件都包含了內容和豐富的元數據。
    """
    docs: List[Document] = []
    for c in chunks:
        file_name = c.get("source", "unknown.md")
        stem = os.path.splitext(file_name)[0]
        abs_path = os.path.abspath(source_lookup.get(file_name, file_name))
        meta = {
            "file_name": file_name,
            "file_stem": stem,
            "doc_id": doc_id_from_name(file_name),
            "source_path": abs_path,
        }
        docs.append(Document(page_content=c.get("content", ""), metadata=meta))
    return docs


def get_embeddings(model_name):
    """
    初始化並回傳 Hugging Face 的嵌入模型。

    Args:
        model_name (str): Hugging Face Hub 上的模型名稱。

    Returns:
        Tuple[HuggingFaceEmbeddings, str]: (LangChain 的嵌入模型實例, 模型名稱)
    """
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={
            "model_kwargs": {"torch_dtype": torch.float16},
        },
        encode_kwargs={"normalize_embeddings": True},
    )
    return embeddings, model_name


def load_or_create_vector_store(
    docs: List[Document],
    embeddings: HuggingFaceEmbeddings,
    model_name: str,
    persist_dir_base: str = "./chroma_store",
):
    """
    載入現有的向量資料庫，如果不存在則創建一個新的。

    Args:
        docs (list[Document]): 文件（或區塊）列表。
        embeddings (HuggingFaceEmbeddings): 嵌入模型實例。
        model_name (str): 嵌入模型名，用於區分不同的 persist 目錄。
        persist_dir_base (str): 向量資料庫的基底儲存路徑。

    Returns:
        Chroma: 向量資料庫實例。
    """
    persist_dir = f"{persist_dir_base}_{model_name.replace('/', '_')}"

    if os.path.exists(persist_dir) and os.listdir(persist_dir):
        print(f"偵測到現有的向量資料庫，正在從 '{persist_dir}' 載入...")
        try:
            vector_store = Chroma(
                persist_directory=persist_dir,
                embedding_function=embeddings,
            )
            print("向量資料庫載入成功。")
            return vector_store
        except Exception as e:
            print(f"從 '{persist_dir}' 載入失敗，正在重新創建。錯誤訊息：{e}")
            vector_store = Chroma.from_documents(
                documents=docs,
                embedding=embeddings,
                persist_directory=persist_dir,
            )
            vector_store.persist()
            print("向量資料庫創建成功。")
            return vector_store
    else:
        print(f"找不到現有的向量資料庫，正在創建一個新的並儲存到 '{persist_dir}'...")
        vector_store = Chroma.from_documents(
            documents=docs,
            embedding=embeddings,
            persist_directory=persist_dir,
        )
        vector_store.persist()
        print("向量資料庫創建成功。")
        return vector_store


def create_retriever(
    docs: List[Document],
    embedding_model_name: str, 
    persist_dir_base: str, 
    k: int
) -> BaseRetriever:
    """
    建立並回傳一個 LangChain Retriever 物件。
    這是 RAG 流程中的核心元件，它封裝了「根據查詢從向量資料庫中檢索文件」的邏輯。
    這個函數將會被問答鏈 (QA Chain) 所呼叫。

    Args:
        docs (List[Document]): LangChain Document 列表，僅在需要新建資料庫時使用。
        embedding_model_name (str): Hugging Face 嵌入模型的名稱。
        persist_dir_base (str): 向量資料庫的基底儲存路徑。
        k (int): 檢索時要回傳的 top-k 文件數量。

    Returns:
        BaseRetriever: LangChain 的檢索器實例。
    """
    embeddings, model_name = get_embeddings(embedding_model_name)
    vector_store = load_or_create_vector_store(
        docs=docs,
        embeddings=embeddings, 
        model_name=model_name, 
        persist_dir_base=persist_dir_base
    )
    return vector_store.as_retriever(search_kwargs={'k': k})


def rerank_documents(
    query: str, 
    docs: List[Document], 
    cross_encoder_model_name: str, 
    k2: int
) -> Tuple[List[Document], List[float]]:
    """
    使用 Cross-Encoder 對第一階段檢索出的文件進行更精準的重排序。
    Cross-Encoder 會同時考慮查詢和文件內容，相關性判斷通常比 Bi-Encoder 更準確，但計算成本更高。

    Args:
        query (str): 使用者的原始查詢。
        docs (List[Document]): 第一階段檢索器回傳的文件列表。
        cross_encoder_model_name (str): Hugging Face Hub 上的 Cross-Encoder 模型名稱。
        k2 (int): 最終要保留的 top-k2 文件數量。

    Returns:
        Tuple[List[Document], List[float]]: (重排序後的文件列表, 對應的相關性分數列表)
    """
    if not docs:
        return [], []
        
    print(f"執行第二階段：Cross-Encoder 重排序 (k2={k2})...")
    cross_encoder = CrossEncoder(cross_encoder_model_name)
    
    doc_query_pairs = [[query, doc.page_content] for doc in docs]
    scores = cross_encoder.predict(doc_query_pairs)
    
    # 將文件、分數配對並排序
    docs_with_scores = list(zip(docs, scores))
    reranked_docs_with_scores = sorted(docs_with_scores, key=lambda x: x[1], reverse=True)
    
    # 選出前 k2 名
    top_k2 = reranked_docs_with_scores[:k2]
    if not top_k2:
        return [], []
        
    final_docs, final_scores = zip(*top_k2)
    return list(final_docs), list(final_scores)


def format_docs_for_markdown(docs: List[Document], stage_name: str, scores: List[float] = None) -> str:
    """
    將檢索到的文件列表格式化成易於閱讀的 Markdown 報告字串。

    Args:
        docs (List[Document]): 文件列表。
        stage_name (str): 此階段的名稱（例如 "第一階段檢索結果"）。
        scores (List[float], optional): 與文件對應的相關性分數列表。

    Returns:
        str: 格式化後的 Markdown 字串。
    """
    markdown_parts = [f"## {stage_name}\n"]

    if not docs:
        markdown_parts.append("> 在此階段中沒有找到任何文件。\n")
        return "".join(markdown_parts)

    for i, doc in enumerate(docs):
        markdown_parts.append(f"### 📌 結果 {i+1}\n")

        file_name = doc.metadata.get('file_name', 'N/A')
        doc_id = doc.metadata.get('doc_id', 'N/A')
        
        markdown_parts.append(f"**來源檔案 (Source):** `{file_name}` (ID: `{doc_id}`)\n")

        if scores:
            markdown_parts.append(f"**相關性分數 (Score):** `{scores[i]:.4f}`\n")

        content_snippet = doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content
        
        markdown_parts.append("\n> **文件內容預覽 (Content Preview):**\n")
        blockquote_content = "\n".join([f"> {line}" for line in content_snippet.split('\n')])
        markdown_parts.append(f"{blockquote_content}\n\n")
    
    return "\n".join(markdown_parts)


def run_pipeline_and_save_markdown(
    query: str, k1: int, k2: int, output_filename: str,
    embedding_model_name: str, crossencoder_model_name: str,
    persist_dir_base: str, enable_reranking: bool
):
    """
    執行完整的「檢索 -> (可選)重排序」流程，並將詳細結果儲存成 Markdown 報告。
    這個函數主要用於離線分析和評估檢索系統的效果。
    """
    all_markdown_content = []

    print("初始化檢索器...")
    retriever = create_retriever(
        docs=docs,
        embedding_model_name=embedding_model_name,
        persist_dir_base=persist_dir_base,
        k=k1
    )
    
    print(f"執行第一階段：向量檢索 (k={k1})...")
    retrieved_docs = retriever.invoke(query)
    
    all_markdown_content.append(f"# RAG 檢索結果報告\n**Query:** `{query}`\n---\n")

    if enable_reranking:
        # 將第一階段結果寫入報告
        stage1_md = format_docs_for_markdown(retrieved_docs, f"📄 第一階段：向量檢索結果 (Top-{len(retrieved_docs)})")
        all_markdown_content.append(stage1_md)
        all_markdown_content.append("---\n")
        
        # 執行第二階段重排序
        final_docs, final_scores = rerank_documents(query, retrieved_docs, crossencoder_model_name, k2)
        stage2_md = format_docs_for_markdown(final_docs, f"🎯 第二階段：Cross-Encoder 重排序結果 (Top-{len(final_docs)})", scores=final_scores)
        all_markdown_content.append(stage2_md)
    else:
        # 只顯示第一階段結果
        print("已跳過第二階段 (Cross-Encoder 重排序)。")
        final_md = format_docs_for_markdown(retrieved_docs, f"📄 檢索結果 (Top-{len(retrieved_docs)})")
        all_markdown_content.append(final_md)
    
    try:
        # 請確保 rag_logs 資料夾存在
        log_dir = "/Users/chiaying/rag-project/rag_logs"
        os.makedirs(log_dir, exist_ok=True)
        with open(os.path.join(log_dir, output_filename), 'w', encoding='utf-8') as f:
            f.write("\n".join(all_markdown_content))
        print(f"\n✅ 檢索報告已成功儲存至檔案： {os.path.join(log_dir, output_filename)}")
    except IOError as e:
        print(f"\n❌ 儲存檔案失敗：{e}")


if __name__ == "__main__":
    ROOT_DIR = "./clean_markdownFile"
    files_to_process = [os.path.join(ROOT_DIR, name) for name in os.listdir(ROOT_DIR)]
    md_files = find_md_files(files_to_process)

    chunks = create_chunks_from_files(md_files)
    filename_to_fullpath = {os.path.basename(p): p for p in md_files}
    
    docs = chunks_to_documents(chunks, filename_to_fullpath)
    print(f"Converted to {len(docs)} LangChain Documents.")

    # --- 參數設定 ---
    USER_QUERY = "內稽應該要在什麼時候執行？"
    K1 = 1
    K2 = 3
    ENABLE_RERANKING = False

    # --- 動態生成帶有時間戳記的檔名 ---
    base_filename = "retrieval_results"
    timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename_with_timestamp = f"{base_filename}_{timestamp_str}.md"

    # --- 參數檢查 ---
    if ENABLE_RERANKING and (K2 > K1):
        raise ValueError(f"當啟用重排序時，k2 ({K2}) 的值不能大於 k1 ({K1})")

    # --- 執行主流程 ---
    run_pipeline_and_save_markdown(
        query=USER_QUERY,
        k1=K1,
        k2=K2,
        output_filename=output_filename_with_timestamp,
        embedding_model_name="intfloat/multilingual-e5-large-instruct",
        crossencoder_model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        persist_dir_base="./chroma_store",
        enable_reranking=ENABLE_RERANKING
    )