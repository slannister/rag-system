import json
import copy
import re
import os

def split_chunks_by_subsection(input_filepath: str, output_filepath: str):
    """
    讀取 JSON chunk 檔案，並根據 metadata 中格式為 'X.Y' 的 'sub_sections' 欄位進行切分。
    """
    try:
        with open(input_filepath, 'r', encoding='utf-8') as f:
            original_chunks = json.load(f)
    except FileNotFoundError:
        print(f"錯誤：找不到輸入檔案 '{input_filepath}'")
        return
    except json.JSONDecodeError:
        print(f"錯誤：檔案 '{input_filepath}' 的 JSON 格式不正確。")
        return

    new_chunks = []
    total_split_count = 0

    for chunk in original_chunks:
        metadata = chunk.get('metadata', {})
        sub_sections = metadata.get('sub_sections')

        if sub_sections and isinstance(sub_sections, list) and len(sub_sections) > 0:
            content = chunk.get('content', '')
            
            # <--- 主要修改處：只篩選出格式為 '數字.數字' 的第一層子章節 ---
            primary_sub_sections = [s for s in sub_sections if re.fullmatch(r'\d+\.\d+', s)]
            
            # 如果篩選後沒有任何可供切分的第一層子章節，則保留原 chunk
            if not primary_sub_sections:
                new_chunks.append(chunk)
                continue

            # 使用篩選後的第一層子章節來建立切分模式
            split_pattern = '|'.join([re.escape(s) for s in primary_sub_sections])
            matches = list(re.finditer(f'({split_pattern})(?=\s)', content))
            
            if not matches:
                new_chunks.append(chunk)
                continue

            # 處理第一個子章節之前的主要內容
            first_match_start = matches[0].start()
            if first_match_start > 0:
                header_content = content[:first_match_start].strip()
                if header_content:
                    header_chunk = copy.deepcopy(chunk)
                    header_chunk['content'] = header_content
                    if 'sub_sections' in header_chunk['metadata']:
                         del header_chunk['metadata']['sub_sections']
                    new_chunks.append(header_chunk)

            # 遍歷篩選後的第一層子章節來切分
            for i, match in enumerate(matches):
                start_index = match.start()
                
                if i + 1 < len(matches):
                    end_index = matches[i+1].start()
                else:
                    end_index = len(content)
                
                sub_content = content[start_index:end_index].strip()
                sub_section_title = match.group(1)

                new_meta = copy.deepcopy(metadata)
                
                # 更新 metadata
                if 'parent_sections' not in new_meta:
                    new_meta['parent_sections'] = []
                if new_meta.get('section_title') and new_meta['section_title'] not in new_meta['parent_sections']:
                    if isinstance(new_meta['parent_sections'], str):
                        new_meta['parent_sections'] = [new_meta['parent_sections']]
                    new_meta['parent_sections'].append(new_meta.get('section_title'))

                new_meta['section_title'] = sub_section_title
                # 刪除 sub_sections，因為這是切分後的最小單位
                if 'sub_sections' in new_meta:
                    del new_meta['sub_sections']
                
                original_chunk_id = metadata.get('chunk_id', 'unknown-chunk')
                new_meta['chunk_id'] = f"{original_chunk_id}-sub-{sub_section_title.replace('.', '-')}"

                new_chunk = {
                    'content': sub_content,
                    'metadata': new_meta
                }
                new_chunks.append(new_chunk)
            
            total_split_count += 1

        else:
            new_chunks.append(chunk)

    # 將結果寫入新的 JSON 檔案
    with open(output_filepath, 'w', encoding='utf-8') as f:
        json.dump(new_chunks, f, ensure_ascii=False, indent=2)

    print(f"處理完成！")
    print(f"總共有 {len(original_chunks)} 個原始 chunks。")
    print(f"對其中 {total_split_count} 個 chunks 進行了切分。")
    print(f"產生的新 chunks 總數為 {len(new_chunks)}。")
    print(f"結果已儲存至 '{output_filepath}'。")


if __name__ == '__main__':
    for file in os.listdir("/Users/chiaying/rag-project/chunkFile_SecLevel"):
        INPUT_FILE = os.path.join('/Users/chiaying/rag-project/chunkFile_SecLevel/', file)
        OUTPUT_FILE = os.path.join('/Users/chiaying/rag-project/chunkFile_SecLevel_split/', file)
        split_chunks_by_subsection(INPUT_FILE, OUTPUT_FILE)