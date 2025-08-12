import re
import os

def clean_text(text, filename):
    # 移除「管理手冊」「內部使用」「編號 KTL-QM-01」等
    text = re.sub(rf'^\s*(管理手冊|內部使用|編號\s*KTL-QM-\d+|{filename}|## {filename})\s*$', '', text, flags=re.MULTILINE)
    # 移除「頁次第X頁-共Y頁」
    text = re.sub(r'頁次第\d+頁-共\d+頁', '', text)
    # 移除「目錄」章節（標題到下一個 # 或 EOF）
    text = re.sub(r'(?ms)^\s*#{1,3}\s*目錄\s*$(?:\n.*?)(?=^\s*#|\Z)', '', text)
    # 移除包含「目錄」的 Markdown 表格
    text = re.sub(r'(?ms)^\s*\|[^\n]*目錄[^\n]*\|\s*\n(?:^\|[^\n]*\n)+', '', text)
    # 合併多餘空行
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

for file in os.listdir("./markdownFile"):
    if file != ".DS_Store":
        input_file_path = f"./markdownFile/{file}"
        filename = file.replace(".md", "").strip()
        replace_filename = filename.split("_")[1]
        with open(input_file_path, "r", encoding="utf-8") as f:
            raw = f.read()

        cleaned = clean_text(raw, replace_filename)

        with open(f"./clean_markdownFile/{filename}.md", "w", encoding="utf-8") as f:
            f.write(cleaned)
