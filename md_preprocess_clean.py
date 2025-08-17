import re
import os

def clean_text(text, filename):
    # --- 原有的清理規則 ---
    # 移除「管理手冊」「內部使用」「編號 KTL-QM-01」等
    text = re.sub(rf'^\s*(管理手冊|內部使用|編號\s*KTL-QM-\d+|{filename}|## {filename}|## 高田科技有限公司)\s*$', 
                  '', text, flags=re.MULTILINE)
    # 移除「頁次第X頁-共Y頁」
    text = re.sub(r'頁次第\d+頁-共\d+頁', '', text)
    # 移除「目錄」章節（標題到下一個 # 或 EOF）
    text = re.sub(r'(?ms)^\s*#{1,3}\s*目錄\s*$(?:\n.*?)(?=^\s*#|\Z)', '', text)
    # 移除包含「目錄」的 Markdown 表格
    text = re.sub(r'(?ms)^\s*\|[^\n]*目錄[^\n]*\|\s*\n(?:^\|[^\n]*\n)+', '', text)
    text = re.sub(r'(?ms)^\s*\|\s*1\s*\|\s*目的\.+[^\n]*\n(?:^\|[^\n]*\n)+', '', text)
    
    # 移除 Word 貼上的格式設定文字
    text = re.sub(r'^\s*已設定格式:.*台灣\)\s*$', '', text, flags=re.MULTILINE)
    # 移除文件開頭的簽核流程文字
    text = re.sub(r'^\s*核准\s*\n\s*審查\s*\n\s*擬案\s*$', '', text, flags=re.MULTILINE)

    # --- 新增的逐行清理規則 ---
    processed_lines = []
    # 定義要檢查的標點符號集合
    punctuation = "。，；：？！（）「」『』.,;:?!()[]{}\'\""

    for line in text.split('\n'):
        stripped_line = line.strip()
        
        # 條件1: 開頭是 "##" 且後面帶有數字
        # 使用正規表示式 r'^\s*##\s*\d' 來判斷
        condition1 = stripped_line.startswith('##') and re.search(r'^\s*##\s*\d', stripped_line)
        
        # 條件2: 開頭是 "##" 且同一行內含有任何指定的標點符號
        condition2 = stripped_line.startswith('##') and any(p in stripped_line for p in punctuation)
        
        # 條件3: 開頭是 "-" 且後面跟著數字
        condition3 = stripped_line.startswith('-') and re.search(r'^\s*-\s*\d', stripped_line)
        
        if condition1 or condition2:
            # 如果符合任一條件，就取代行首的 "##" 及後面的空白
            # 使用 re.sub 只取代第一個出現的 '## '
            processed_lines.append(re.sub(r'^##\s*', '', line, count=1))
        elif condition3:
            # 如果符合條件3，就取代行首的 "-" 及後面的空白
            processed_lines.append(re.sub(r'^-\s*', '', line, count=1))
        else:
            # 如果不符合，保持原樣
            processed_lines.append(line)
        
    # 將處理完的行重新組合成單一字串
    text = '\n'.join(processed_lines)

    # --- 原有的清理規則 ---
    # 合併多餘空行
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


# 主執行迴圈 (與您提供的腳本相同)
# 確保目標資料夾存在
if not os.path.exists("./clean_markdownFile"):
    os.makedirs("./clean_markdownFile")

# 假設您的 markdown 檔案都放在一個名為 markdownFile 的資料夾中
if os.path.exists("./markdownFile"):
    for file in os.listdir("./markdownFile"):
        if file.endswith(".md"):
            input_file_path = os.path.join("./markdownFile", file)
            filename_no_ext = os.path.splitext(file)[0]
            # 假設檔名格式為 "ID_標題.md"
            if "_" in filename_no_ext:
                replace_filename = filename_no_ext.split("_")[1]
            else:
                replace_filename = filename_no_ext

            with open(input_file_path, "r", encoding="utf-8") as f:
                raw = f.read()

            cleaned = clean_text(raw, replace_filename)

            output_file_path = os.path.join("./clean_markdownFile", file)
            with open(output_file_path, "w", encoding="utf-8") as f:
                f.write(cleaned)
            print(f"已清理檔案：{file} -> {output_file_path}")
else:
    print("錯誤：找不到 './markdownFile' 資料夾。請將您的 .md 檔案放入該資料夾中。")