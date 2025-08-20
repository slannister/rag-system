import os
import re
import json
from typing import List, Dict, Any

def create_document_level_chunk(file_path: str) -> List[Dict[str, Any]]:
    """
    將單一 Markdown 檔案作為一個完整的 Chunk 進行處理，
    並從檔案名稱和內容中提取詳細的元數據。

    Args:
        file_path (str): 要處理的 Markdown 檔案的完整路徑。

    Returns:
        List[Dict[str, Any]]: 一個包含單一 Chunk 字典的列表。
    """
    if not os.path.exists(file_path):
        print(f"錯誤：找不到檔案 '{file_path}'")
        return []

    with open(file_path, "r", encoding="utf-8") as f:
        full_content = f.read()

    # --- 1. 從檔案名稱提取基本元數據 ---
    filename = os.path.basename(file_path)
    filename_no_ext = os.path.splitext(filename)[0]
    
    # 預設值
    doc_id = ""
    doc_title = filename_no_ext

    # 嘗試從 "文件編號_文件標題" 格式解析
    if "_" in filename_no_ext:
        parts = filename_no_ext.split("_", 1)
        if len(parts) == 2:
            doc_id = parts[0]
            doc_title = parts[1]

    # --- 2. 從文件內容中提取元數據 (使用正則表達式) ---
    # 如果找不到，則使用預設值 "" 或 "N/A"
    
    # 提取版本
    version_match = re.search(r"版本\s*:\s*(V[\d\.]+)", full_content)
    version = version_match.group(1) if version_match else "N/A"

    # --- 3. 提取結構性元數據 ---
    parent_sections = []
    sub_sections = []
    
    # --- 4. 組裝成您指定的 Chunk 格式 ---
    # 因為一個檔案只有一個 chunk，所以計數器永遠是 1
    chunk_counter = 1
    chunk_id = f"{doc_id}-{chunk_counter}" if doc_id else f"{filename_no_ext}-{chunk_counter}"

    document_chunk = {
        "content": full_content,
        "metadata": {
            "source_file": filename,
            "document_title": doc_title,
            "document_id": doc_id,
            "version": version,
            "section_title": doc_title,
            "parent_sections": parent_sections,
            "sub_sections": sub_sections,
            "chunk_id": chunk_id
        }
    }

    # 以列表形式回傳，以保持與多 chunk 輸出的格式一致性
    return [document_chunk]

# --- 主執行區塊 ---
if __name__ == "__main__":
    SOURCE_DIRECTORY = "./clean_markdownFile"
    OUTPUT_DIRECTORY = "./chunkFile_DocLevel" # 建議一個新的輸出目錄以避免混淆

    os.makedirs(OUTPUT_DIRECTORY, exist_ok=True)
    
    # 遍歷來源資料夾中的所有 .md 檔案
    for filename in os.listdir(SOURCE_DIRECTORY):
        if filename.endswith(".md"):
            file_path = os.path.join(SOURCE_DIRECTORY, filename)
            
            # 執行 document-level chunking
            chunk_list = create_document_level_chunk(file_path)
            
            if chunk_list:
                # 準備輸出檔名
                output_filename = os.path.splitext(filename)[0] + ".json"
                output_path = os.path.join(OUTPUT_DIRECTORY, output_filename)
                
                # 寫入 JSON 檔案
                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump(chunk_list, f, ensure_ascii=False, indent=2)
                    
                print(f"成功處理檔案 '{filename}' -> 輸出至: {output_path}")
            else:
                print(f"處理檔案 '{filename}' 時發生錯誤或未產生 chunk。")