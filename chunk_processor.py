import re
import json
import os

def chunk_file_by_main_section(file_path):
    """
    讀取指定的 markdown 檔案，優先分離「制修訂紀錄」，再按主章節進行切分。
    """
    if not os.path.exists(file_path):
        return f"錯誤：找不到檔案 '{file_path}'"

    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    # --- 基本元數據提取 ---
    filename = os.path.basename(file_path)
    filename_no_ext = os.path.splitext(filename)[0]
    doc_id = ""
    doc_title = ""
    if "_" in filename_no_ext:
        parts = filename_no_ext.split("_", 1)
        doc_id = parts[0]
        doc_title = parts[1]
    else:
        doc_title = filename_no_ext
    version_match = re.search(r"版本\s*:\s*(V[\d\.]+)", text)
    version = version_match.group(1) if version_match else "N/A"
    
    chunk_counter = 1
    structured_chunks = []
    remaining_text = text

    # --- 1. 【新增】優先尋找並提取「制修訂紀錄」區塊 ---
    # 這個正則表達式會尋找 "## 制修訂紀錄" 標題，以及從 |---| 分隔線開始到表格結束的完整內容
    revision_pattern = re.compile(r"(^\s*##\s*制修訂紀錄\s*\n+((?:^\|[^\n]*\n)+))", re.MULTILINE)
    revision_match = revision_pattern.search(text)

    if revision_match:
        # 提取找到的完整內容
        revision_content = revision_match.group(1).strip()
        
        # 為其建立一個專屬的 Chunk
        revision_chunk = {
            "content": revision_content,
            "metadata": {
                "source_file": filename,
                "document_title": doc_title,
                "document_id": doc_id,
                "version": version,
                "section_title": "制修訂紀錄",
                "parent_sections": [],
                "sub_sections": [],
                "chunk_id": f"{doc_id}-sec-{chunk_counter}"
            }
        }
        structured_chunks.append(revision_chunk)
        chunk_counter += 1
        # 從原文中移除這部分，避免重複處理
        remaining_text = text.replace(revision_match.group(0), "")

    # --- 2. 對剩餘文本執行原有的主章節切分 ---
    lines = remaining_text.split('\n')
    
    chunks = []
    current_chunk_content = []
    main_section_pattern = re.compile(r'^\d+\s+[^\n]+')

    for line in lines:
        if main_section_pattern.match(line.strip()):
            if current_chunk_content:
                chunk_str = "\n".join(current_chunk_content).strip()
                if chunk_str:
                    chunks.append(chunk_str)
            current_chunk_content = [line]
        else:
            current_chunk_content.append(line)
    
    if current_chunk_content:
        chunk_str = "\n".join(current_chunk_content).strip()
        if chunk_str:
            chunks.append(chunk_str)
        
    for chunk_text in chunks:
        # 忽略可能是文件開頭殘留的元數據空 Chunk
        if not chunk_text.strip() or "文件名稱:" in chunk_text or "版本:" in chunk_text:
            continue
            
        section_title = chunk_text.split('\n')[0].strip()
        sub_sections = re.findall(r'^\d+\.\d+[\.\d]*', chunk_text, re.MULTILINE)
        
        chunk_data = {
            "content": chunk_text,
            "metadata": {
                "source_file": filename,
                "document_title": doc_title,
                "document_id": doc_id,
                "version": version,
                "section_title": section_title,
                "parent_sections": [],
                "sub_sections": sub_sections,
                "chunk_id": f"{doc_id}-sec-{chunk_counter}"
            }
        }
        structured_chunks.append(chunk_data)
        chunk_counter += 1
    return structured_chunks

# --- 主執行區塊 (保持不變) ---
if __name__ == "__main__":
    for target_file in os.listdir("./clean_markdownFile"):
        if target_file == ".DS_Store" or target_file == "KTL-QM-01_管理政策.md":
            continue
        file_name = os.path.splitext(target_file)[0]
        chunk_list = chunk_file_by_main_section(os.path.join("./clean_markdownFile", target_file))
        os.makedirs("./chunkFile_SecLevel", exist_ok=True)
        if isinstance(chunk_list, list):
            output_filename = f"./chunkFile_SecLevel/{file_name}.json"
            
            with open(output_filename, 'w', encoding='utf-8') as f:
                json.dump(chunk_list, f, ensure_ascii=False, indent=2)
                
            print(f"成功將 chunk 檔案輸出至: {output_filename}")
            
        else:
            print(chunk_list)