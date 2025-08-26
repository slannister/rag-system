import re
import json
import os

def chunk_as_whole(category_title_raw, category_content, base_metadata):
    """策略 A: 將整個分類區塊當作單一 Chunk。"""
    full_chunk_content = f"{category_title_raw}\n{category_content}".strip()
    category_title = re.sub(r'^\s*##\s*', '', category_title_raw)
    
    chunk_data = {
        "content": full_chunk_content,
        "metadata": {**base_metadata, 
                     "parent_sections": category_title,
                     "section_title": category_title}
    }
    return [chunk_data]

def chunk_by_main_sections(category_title_raw, category_content, base_metadata):
    """策略 B: 依主章節 (1, 2, 3...) 切分。"""
    chunks = []
    category_title = re.sub(r'^\s*##\s*', '', category_title_raw)
    
    section_splits = re.split(r'(^\d{1,2}\s+.+)', category_content, flags=re.MULTILINE)
    for j in range(1, len(section_splits), 2):
        section_title_raw = section_splits[j].strip()
        section_content = section_splits[j+1]
        full_chunk_content = f"{section_title_raw}\n{section_content}".strip()
        sub_sections = re.findall(r'^\d+\.\d+[\.\d]*', full_chunk_content, re.MULTILINE)
        chunk_data = {
            "content": full_chunk_content,
            "metadata": {**base_metadata, 
                         "parent_sections": category_title, 
                         "section_title": section_title_raw, 
                         "sub_sections": sub_sections}
        }
        chunks.append(chunk_data)
    return chunks

def chunk_by_h_sections(category_title_raw, category_content, base_metadata, level=3):
    """策略 C: 依指定的標題層級 (預設 H3, ###) 切分。"""
    chunks = []
    category_title = re.sub(r'^\s*##\s*', '', category_title_raw)
    full_category_text = f"{category_title_raw}\n{category_content}"
    split_pattern = re.compile(rf'(^\s*#{{{level}}}\s+.+)', flags=re.MULTILINE)
    sub_splits = split_pattern.split(full_category_text)
    
    for k in range(1, len(sub_splits), 2):
        sub_title_raw = sub_splits[k].strip()
        sub_content = sub_splits[k+1] if (k+1) < len(sub_splits) else ""
        sub_title = re.sub(rf'^\s*#{{{level}}}\s*', '', sub_title_raw)
        if category_title in sub_title: continue
        full_chunk_content = f"{sub_title_raw}\n{sub_content}".strip()
        chunk_data = {
            "content": full_chunk_content,
            "metadata": {**base_metadata, 
                         "parent_sections": category_title, 
                         "section_title": sub_title}
        }
        chunks.append(chunk_data)
    return chunks

# --- 主處理器 (已更新為自動判斷邏輯) ---
def process_dynamically(file_path):
    if not os.path.exists(file_path):
        return f"錯誤：找不到檔案 '{file_path}'"

    with open(file_path, "r", encoding="utf-8") as f:
        full_text = f.read()

    # 基本元數據
    filename = os.path.basename(file_path)
    filename_no_ext = os.path.splitext(filename)[0]
    doc_id, doc_title = (filename_no_ext.split("_", 1)) if "_" in filename_no_ext else ("", filename_no_ext)
    version_match = re.search(r"版本\s*:\s*(V[\d\.]+)", full_text)
    version = version_match.group(1) if version_match else "N/A"
    
    base_metadata = {
        "source_file": filename, 
        "document_title": doc_title,
        "document_id": doc_id,
        "version": version,
    }

    category_splits = re.split(r'(^\s*##\s+.+)', full_text, flags=re.MULTILINE)
    all_chunks = []
    chunk_counter = 1

    for i in range(1, len(category_splits), 2):
        category_title_raw = category_splits[i].strip()
        category_content = category_splits[i+1]
        
        # --- 自動策略判斷 ---
        selected_strategy = None
        # 規則 1: 偵測是否有 '1 Xxx', '2 Xxx' 格式的主章節
        if re.search(r'^\d{1,2}\s+.+', category_content.strip(), flags=re.MULTILINE):
            selected_strategy = chunk_by_main_sections
        # 規則 2: 偵測是否有 '### Xxx' 格式的次標題
        elif re.search(r'^\s*###\s+.+', category_content.strip(), flags=re.MULTILINE):
            selected_strategy = chunk_by_h_sections
        # 規則 3: 預設策略
        else:
            selected_strategy = chunk_as_whole
        
        # 執行被選中的策略
        chunks = selected_strategy(category_title_raw, category_content, base_metadata)
        for c in chunks:
            # ensure metadata exists
            if 'metadata' in c:
                c['metadata']['chunk_id'] = f"{base_metadata['document_id']}-sec-{chunk_counter}"
            else:
                c['metadata'] = {**base_metadata, 'chunk_id': f"{base_metadata['document_id']}-{chunk_counter}"}
            all_chunks.append(c)
            chunk_counter += 1
            
    return all_chunks

# --- 主執行區塊 ---
if __name__ == "__main__":
    target_file = "./clean_markdownFile/KTL-QM-01_管理政策.md"
    
    chunk_list = process_dynamically(target_file)
    
    if isinstance(chunk_list, list):
        output_filename = f"./chunkFile_SecLevel/KTL-QM-01_管理政策.json"
        
        with open(output_filename, 'w', encoding='utf-8') as f:
            json.dump(chunk_list, f, ensure_ascii=False, indent=2)
            
        print(f"成功將 chunk 檔案輸出至: {output_filename}")
        
    else:
        print(chunk_list)