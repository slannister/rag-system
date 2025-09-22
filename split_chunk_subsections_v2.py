import json
import copy
import re
import os

def split_large_chunks_flexibly(all_chunks):
    """
    接收一個包含多個 chunk 的列表，自動尋找並分割包含多個主要子章節的大 chunk。

    Args:
        all_chunks (list): 包含多個 chunk 物件的列表。

    Returns:
        list: 處理完畢，已分割好的新的 chunk 列表。
    """
    processed_chunks = []

    for original_chunk in all_chunks:
        metadata = original_chunk.get('metadata', {})
        sub_sections = metadata.get('sub_sections', [])

        # 1. 偵測 "主要子章節" (例如 '1.1', '3.2', 但不是 '1.1.1')
        #    正則表達式 r'^\d+\.\d+$' 用來匹配 "數字.數字" 格式的字串
        major_sub_sections = [s for s in sub_sections if re.match(r'^\d+\.\d+$', s)]

        # 2. 如果主要子章節數量 > 1，則執行分割
        if len(major_sub_sections) > 1:
            print(f"偵測到可分割的 Chunk: {metadata.get('chunk_id')}, 包含 {len(major_sub_sections)} 個主要子章節。")
            
            original_content_lines = original_chunk['content'].split('\n')
            
            # 3. 遍歷每一個主要子章節，為其建立一個新的 chunk
            for i, section_num in enumerate(major_sub_sections):
                
                # --- 尋找並擷取對應的 content ---
                start_line_index = -1
                section_title = ""
                # 找到當前章節標題所在的行
                for line_idx, line in enumerate(original_content_lines):
                    if line.strip().startswith(section_num):
                        start_line_index = line_idx
                        section_title = line.strip()
                        break
                
                if start_line_index == -1:
                    continue # 如果在 content 中找不到對應標題，則跳過

                # 找到下一個主要章節的起始行，作為當前內容的結束邊界
                end_line_index = len(original_content_lines)
                if i + 1 < len(major_sub_sections):
                    next_section_num = major_sub_sections[i+1]
                    for line_idx, line in enumerate(original_content_lines[start_line_index + 1:], start=start_line_index + 1):
                        if line.strip().startswith(next_section_num):
                            end_line_index = line_idx
                            break
                
                # 組合新的 content
                def format_parent_sections(value):
                    if isinstance(value, list):
                        return ", ".join(map(str, value))
                    return str(value) if value else ""
                
                parent_sections_str = format_parent_sections(metadata.get('parent_sections'))
                new_content_header = parent_sections_str + " " + \
                                     metadata.get("section_title", "") + "\n"

                new_content = '\n'.join(original_content_lines[start_line_index:end_line_index]).strip()
                
                # --- 篩選對應的 sub_sections ---
                new_sub_sections = [s for s in sub_sections if s.startswith(section_num)]
                
                # --- 建立並更新 metadata ---
                new_chunk = {
                    'content': new_content_header + new_content,
                    'metadata': copy.deepcopy(metadata)
                }
                
                new_chunk['metadata'].update({
                    'parent_sections': metadata.get('section_title'), # 父章節是原始的標題
                    'section_title': section_title,                   # 新標題是子章節的標題
                    'sub_sections': new_sub_sections,
                    'chunk_id': f"{metadata.get('chunk_id')}-{section_num}" # 產生新的唯一 ID
                })
                
                processed_chunks.append(new_chunk)
        else:
            # 如果不需要分割，直接將原始 chunk 加入結果列表
            processed_chunks.append(original_chunk)
            
    return processed_chunks

# --- 主程式執行部分 ---

for sec_f in os.listdir("./chunkFile_SecLevel"):
    if not sec_f.endswith(".json"):
        continue

    # 1. 定義 JSON 檔案的路徑
    input_filename = os.path.join("./chunkFile_SecLevel", sec_f)
    KTL_QM_data = [] # 先建立一個空列表

    # 2. 開啟並讀取 JSON 檔案的內容
    with open(input_filename, 'r', encoding='utf-8') as f:
        # 使用 json.load() 將檔案內容解析成 Python 的列表
        KTL_QM_data = json.load(f)

    # 3. 只有在成功讀取資料後才執行後續處理
    if KTL_QM_data:
        # 執行彈性分割函數
        final_result = split_large_chunks_flexibly(KTL_QM_data)

        # 定義要儲存的檔案名稱
        output_filename = os.path.join("./chunkFile_SecLevel_split_v2", sec_f)

        # 將結果寫入檔案
        with open(output_filename, 'w', encoding='utf-8') as f:
            json.dump(final_result, f, indent=2, ensure_ascii=False)

        # 顯示成功訊息
        print(f"處理完成！結果已成功儲存到檔案：{output_filename}")