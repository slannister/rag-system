import os
import json
from transformers import AutoTokenizer
from typing import List, Dict, Any

# --- 1. 參數設定 (請根據您的專案進行調整) ---

# 使用與您建立向量時完全相同的 Embedding 模型名稱
EMBEDDING_MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"

# 存放 JSON Chunk 檔案的資料夾路徑列表
CHUNK_DIRECTORIES = [
    "./chunkFile_DocLevel",
    "./chunkFile_SecLevel",
    "./chunkFile_SecLevel_split"
]

# 您要檢查的 Token 上限 (對應 e5-large 模型)
TOKEN_LIMIT = 512

# --- 2. 輔助函式 (與您專案中使用的函式相同) ---

def load_chunks_from_directories(directory_paths: List[str]) -> List[Dict[str, Any]]:
    """從指定目錄中讀取所有 JSON 檔案並合併其內容。"""
    all_chunks = []
    print(f"開始從 {len(directory_paths)} 個來源目錄載入 chunk 檔案...")

    for directory_path in directory_paths:
        if not os.path.isdir(directory_path):
            print(f"警告：找不到目錄 '{directory_path}'，已跳過。")
            continue

        print(f"  - 正在處理目錄: '{directory_path}'")
        for filename in os.listdir(directory_path):
            if filename.endswith('.json'):
                file_path = os.path.join(directory_path, filename)
                with open(file_path, 'r', encoding='utf-8') as f:
                    try:
                        data = json.load(f)
                        if isinstance(data, list):
                            for chunk in data:
                                if 'metadata' not in chunk:
                                    chunk['metadata'] = {}
                                # 在這裡為每個 chunk 加上來源檔案名與資料夾名
                                chunk['metadata']['source_file'] = filename
                                chunk['metadata']['source_folder'] = directory_path
                            all_chunks.extend(data)
                    except json.JSONDecodeError:
                        print(f"    警告：檔案 '{filename}' 格式錯誤，無法解析 JSON。")
    
    print(f"\n總共載入 {len(all_chunks)} 個 chunks。")
    return all_chunks

# --- 3. 主要執行邏輯 ---

def main():
    """主執行函式：載入 Tokenizer，遍歷所有 Chunks 並檢查 Token 數量。"""
    print(f"正在從 Hugging Face Hub 載入 Tokenizer: '{EMBEDDING_MODEL_NAME}'...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_NAME)
        print("Tokenizer 載入成功。\n")
    except Exception as e:
        print(f"錯誤：無法載入 Tokenizer。請檢查模型名稱是否正確或網路連線。 {e}")
        return

    all_chunks = load_chunks_from_directories(CHUNK_DIRECTORIES)
    if not all_chunks:
        print("未找到任何 chunk 檔案，程式結束。")
        return

    print(f"--- 開始檢查 {len(all_chunks)} 個 Chunks (上限為 {TOKEN_LIMIT} Tokens) ---\n")

    exceeding_chunks = []
    
    for i, chunk in enumerate(all_chunks, 1):
        content = chunk.get("content", "")
        if not content:
            continue
            
        token_ids = tokenizer.encode(content, add_special_tokens=False)
        token_count = len(token_ids)

        if token_count > TOKEN_LIMIT:
            chunk_info = {
                "folder": chunk.get("metadata", {}).get("source_folder", "未知資料夾"),
                "source": chunk.get("metadata", {}).get("source_file", "未知來源"),
                "token_count": token_count,
                "content_preview": content[:100].replace('\n', ' ') + "..." 
            }
            exceeding_chunks.append(chunk_info)

        if i % 500 == 0 or i == len(all_chunks):
            print(f"已檢查 {i}/{len(all_chunks)} 個 chunks...")


    # --- 4. 顯示結果 ---
    print("\n--- 檢查完成 ---")
    if not exceeding_chunks:
        print(f"恭喜！所有 {len(all_chunks)} 個 chunks 的 Token 數量都在 {TOKEN_LIMIT} 以內。")
    else:
        # <--- 修改處 1: 按 token 數量從高到低排序 ---
        exceeding_chunks.sort(key=lambda x: x['token_count'], reverse=True)
        
        print(f"警告！找到 {len(exceeding_chunks)} 個 chunks 超過 {TOKEN_LIMIT} Tokens 的上限。")
        
        # <--- 修改處 2: 新增顯示前三名的區塊 ---
        print("\n--- Token 數量前三多的超標 Chunks ---")
        top_3_chunks = exceeding_chunks[:3]
        for idx, info in enumerate(top_3_chunks, 1):
            print(f"第 {idx} 名:")
            print(f"  Token 數量: {info['token_count']} (超過 {info['token_count'] - TOKEN_LIMIT})")
            print(f"  來源: {info['folder']}/{info['source']}")
        print("-" * 50)
        
        print("\n--- 所有超標 Chunks 詳細列表 (從多到少) ---")
        for info in exceeding_chunks:
            print(f"來源資料夾: {info['folder']}")
            print(f"來源檔案: {info['source']}")
            print(f"Token 數量: {info['token_count']} (超過 {info['token_count'] - TOKEN_LIMIT})")
            print(f"內容預覽: {info['content_preview']}")
            print("-" * 50)
            
        print("\n建議：請回到您的資料切分階段，調整 chunk_size 或 chunk_overlap 參數，")
        print("讓每個 chunk 的大小都符合模型限制，然後再重新執行匯入向量資料庫的流程。")


if __name__ == "__main__":
    main()