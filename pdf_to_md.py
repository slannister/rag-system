import re
import os

from docling.document_converter import DocumentConverter

# --- 跨行合併數字與點所需的正規表達式 ---
NUM_LINE = re.compile(r"^\s*\d+\s*$")
DOT_LINE = re.compile(r"^\s*\.\s*$")
BLANK_LINE = re.compile(r"^\s*$")

CJK = r"\u4e00-\u9fff"
CUSTOM_PUNC = r"，。！？；：.,:、()（）[]「 」\\/"
_WORD_FRAGMENT_RUN = re.compile(r"\b[A-Za-z]+(?:\s+[A-Za-z]+)+\b")

def merge_number_dot_stacks_strict(text: str, min_numbers: int = 2) -> str:
    """
    專門處理跨行的數字與點序列，例如：
        4
        [可選的空行]
        .
        [可選的空行]
        8
    將其合併為 "4.8"。此函式會處理整個文本。
    """
    lines = text.splitlines()
    out = []
    i, n = 0, len(lines)

    while i < n:
        j = i
        nums = []

        # 尋找模式的開頭：一個數字行
        if NUM_LINE.match(lines[j]):
            nums.append(lines[j].strip())
            j += 1

            # 只要模式持續，就一直往下找
            while j < n:
                # 跳過中間的空行
                temp_j = j
                while temp_j < n and BLANK_LINE.match(lines[temp_j]):
                    temp_j += 1
                
                # 尋找「點」行
                if temp_j < n and DOT_LINE.match(lines[temp_j]):
                    temp_j += 1
                    # 跳過「點」之後的空行
                    while temp_j < n and BLANK_LINE.match(lines[temp_j]):
                        temp_j += 1
                    
                    # 尋找下一個數字行
                    if temp_j < n and NUM_LINE.match(lines[temp_j]):
                        nums.append(lines[temp_j].strip())
                        j = temp_j + 1
                        continue # 成功找到一組，繼續尋找下一組
                
                # 如果找不到 "點 -> 數字" 的模式，就中斷
                break

        # 如果找到的數字序列足夠長，就合併它們
        if len(nums) >= min_numbers:
            out.append(".".join(nums))
            i = j
        # 否則，保留原始行
        else:
            out.append(lines[i])
            i += 1

    return "\n".join(out)

def _merge_word_fragments(s: str) -> str:
    """
    將被空格拆散的英文單字碎片合併。
    例如： "pr eca u ti on" -> "precaution"
    """
    def _join(m: re.Match) -> str:
        return m.group(0).replace(" ", "")
        
    return _WORD_FRAGMENT_RUN.sub(_join, s)


def clean_docling_markdown(md_text: str) -> str:
    """
    採用兩階段清理：
    1.  第一階段：逐行處理行內的排版問題。
    2.  第二階段：處理跨行的格式問題（如數字與點的合併）。
    """
    # --- 全局預處理 ---
    text = (
        md_text
        .replace("\u00A0", " ")
        .replace("\u2002", " ")
        .replace("\u2003", " ")
        .replace("\u3000", " ")
    )

    lines = text.splitlines()
    out = []
    in_code = False

    # --- 第一階段：逐行清理 (處理行內問題) ---
    for raw in lines:
        line = raw

        if re.match(r"^\s*(```|~~~)", line):
            in_code = not in_code
            out.append(line.rstrip())
            continue

        if in_code:
            out.append(line.rstrip())
            continue

        line = line.replace("<!-- image -->", "")
        
        leading_ws = re.match(r"^\s*", line).group(0)
        body = line[len(leading_ws):]

        is_table_row = ("|" in body) or bool(re.match(r"^\s*[:\-\|]+\s*$", body or ""))
        if not is_table_row:
            body = _merge_word_fragments(body)
            body = re.sub(r"([A-Za-z0-9])\s{2,}([A-Za-z0-9])", r"\1 \2", body)
            # 括號內外多餘空格（含全形）
            body = re.sub(r"\(\s+", "(", body)
            body = re.sub(r"\s+\)", ")", body)
            body = re.sub(r"（\s+", "（", body)
            body = re.sub(r"\s+）", "）", body)
            body = re.sub(r"\[\s+", "[", body)
            body = re.sub(r"\s+\]", "]", body)
            # 將列表標記 (1) 置換為 (l)
            body = re.sub(r'\(1\)', '(l)', body)
            body = re.sub(r'\(0\)', '(o)', body)
            # 數字.數字.數字 之間空格 → 1.2.1
            body = re.sub(r"(?<=\d)\s*\.\s*(?=\d)", ".", body)
            # 中英文標點前的空格去掉
            body = re.sub(r"\s+([,.;:!?])", r"\1", body)
            body = re.sub(r"\s+([，。！？；：、])", r"\1", body)
            # 中文-中文 之間空白移除
            body = re.sub(fr"(?<=[{CJK}])\s+(?=[{CJK}])", "", body)
            # 中文-標點 / 標點-中文 之間空白移除
            body = re.sub(fr"(?<=[{CJK}])\s+(?=[{CUSTOM_PUNC}])", "", body)
            body = re.sub(fr"(?<=[{CUSTOM_PUNC}])\s+(?=[{CJK}])", "", body)
            # 英文/數字 與 指定標點 的空白也順便清
            body = re.sub(fr"(?<=[A-Za-z0-9])\s+(?=[{CUSTOM_PUNC}])", "", body)
            body = re.sub(fr"(?<=[{CUSTOM_PUNC}])\s+(?=[A-Za-z0-9])", "", body)

        body = body.rstrip()
        out.append(leading_ws + body)

    # --- 第二階段：整體處理 (處理跨行問題) ---
    interim_text = "\n".join(out)
    final_text = merge_number_dot_stacks_strict(interim_text)

    return final_text

if __name__ == "__main__":
    for pdfFile in os.listdir("/Users/chiaying/rag-project/pdfFile"):    
        input_file_path = f"/Users/chiaying/rag-project/pdfFile/{pdfFile}"
        base_name = os.path.splitext(os.path.basename(input_file_path))[0]
        output_file_path = os.path.join("/Users/chiaying/rag-project/markdownFile", f"{base_name}.md")

        converter = DocumentConverter()
        result = converter.convert(input_file_path)
        md_text = result.document.export_to_markdown()
        md_text_clean = clean_docling_markdown(md_text)

        print(f"正在將結果寫入檔案：{output_file_path}")
        with open(output_file_path, 'w', encoding='utf-8') as f:
            f.write(md_text_clean)
        
        print("處理完成！")