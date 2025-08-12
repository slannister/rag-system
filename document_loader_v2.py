import os

def create_chunks_from_files(file_paths):
    """
    從指定的檔案路徑列表中讀取檔案內容，並將每個檔案創建為一個獨立的 chunk。

    Args:
        file_paths (list): 包含多個檔案路徑的列表。

    Returns:
        list: 一個包含多個 chunk 的列表。
              每個 chunk 都是一個字典，包含 'source' (來源檔名) 和 'content' (檔案內容)。
    """
    chunks = []
    for file_path in file_paths:
        try:
            # 確保檔案存在
            if not os.path.exists(file_path):
                print(f"警告：找不到檔案 {file_path}，已跳過。")
                continue

            # 使用 utf-8 編碼讀取檔案內容，這是處理中文內容的安全選擇
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()

            # 創建一個 chunk 字典，包含來源和內容
            chunk = {
                'source': os.path.basename(file_path), # 只取檔名作為來源，更簡潔
                'content': content
            }
            chunks.append(chunk)
            # print(f"成功將 '{file_path}' 載入為一個 chunk。")

        except Exception as e:
            print(f"讀取檔案 {file_path} 時發生錯誤: {e}")

    return chunks

def save_chunks_to_files(chunks, output_dir="./chunkFile"):
    """
    將每個 chunk 的內容儲存為獨立的 .txt 檔案，以便檢視。

    Args:
        chunks (list): 包含 chunk 字典的列表。
        output_dir (str): 儲存 .txt 檔案的目錄。
    """
    # 創建輸出目錄，如果它不存在的話
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n正在將 Chunks 內容儲存到 '{output_dir}' 目錄中...")
    
    for i, chunk in enumerate(chunks):
        # 從原始檔名創建新的 .txt 檔名
        source_filename = chunk['source']
        # 移除原始副檔名並加上 .txt
        base_filename = os.path.splitext(source_filename)[0]
        output_filename = f"{base_filename}.txt"
        output_path = os.path.join(output_dir, output_filename)
        
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(f"--- 來源: {source_filename} ---\n\n")
                f.write(chunk['content'])
            print(f"  - 已儲存: {output_filename}")
        except Exception as e:
            print(f"儲存檔案 {output_filename} 時發生錯誤: {e}")

# --- 主程式執行區塊 ---
if __name__ == "__main__":
    files_to_process = [os.path.join("/Users/chiaying/rag-project/clean_markdownFile", md_file)
                         for md_file in os.listdir("/Users/chiaying/rag-project/clean_markdownFile")]
    # 執行 chunk 創建函式
    document_chunks = create_chunks_from_files(files_to_process)

    # 檢查結果
    print(f"\n處理完成！總共創建了 {len(document_chunks)} 個 chunks。")

    save_chunks_to_files(document_chunks)

    # # (可選) 印出第一個 chunk 的部分內容來驗證
    # if document_chunks:
    #     print("\n--- 第一個 Chunk 內容預覽 ---")
    #     print(f"來源 (Source): {document_chunks[0]['source']}")
    #     # 只顯示前 200 個字元作為預覽
    #     print(f"內容 (Content):\n{document_chunks[0]['content'][:]}...")
