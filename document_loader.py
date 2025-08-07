import os
import re
from langchain.schema import Document
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import MarkdownHeaderTextSplitter

def parse_clause_tree(lines):
    """解析條號巢狀結構，回傳每條的完整路徑(包含自己)與條號。"""
    stack = []
    results = []
    clause_regex = re.compile(r'^(\s*)(\d+(?:\.\d+)*\.)\s+(.*)')
    for line in lines:
        m = clause_regex.match(line)
        if m:
            indent = len(m.group(1).replace('\t', '    ')) // 4  # 4個空白為1層
            clause_id = m.group(2).strip('.')
            clause_title = m.group(3).strip()
            # 調整 stack 到對應層
            stack = stack[:indent]
            stack.append((clause_id, clause_title))
            # 輸出目前這條完整路徑
            path = list(stack)
            results.append((tuple(path), line.strip(), clause_id))
        else:
            # 附加在上一條
            if results:
                results[-1] = (results[-1][0], results[-1][1] + "\n" + line.strip(), results[-1][2])
            else:
                # 沒有條號的前置段落，視為根節點
                results.append((tuple([]), line.strip(), None))
    return results

def load_and_split_documents_markdown_indent(file_path: str) -> list[Document]:
    # print(f"🔍 載入檔案: {file_path}")
    loader = TextLoader(file_path, encoding="utf-8")
    raw_docs = loader.load()
    if not raw_docs:
        print("⚠️ 無法載入文件。")
        return []

    md_text = raw_docs[0].page_content
    source = os.path.basename(file_path)

    headers_to_split_on = [("#", "Header 1")]
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
    section_docs = splitter.split_text(md_text)

    all_docs = []
    chunk_index = 0

    for section in section_docs:
        md_header = section.metadata.get("Header 1", "標準條文")
        lines = section.page_content.splitlines()
        clause_tuples = parse_clause_tree(lines)
        for path_tuple, chunk, clause_id in clause_tuples:
            # 組合 section_path
            section_path = md_header
            if path_tuple:
                for cid, title in path_tuple:
                    section_path += f" > {cid}. {title}"
            doc = Document(
                page_content=chunk,
                metadata={
                    "chunk_index": chunk_index,
                    "clause_id": clause_id or "N/A",
                    "section_path": section_path,
                    "source": source,
                    "preview": chunk[:80].replace("\n", " ").strip()
                }
            )
            all_docs.append(doc)
            chunk_index += 1

    save_path = f"./chunkFile/{source.replace('.md', '_final_chunks.txt')}"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        for doc in all_docs:
            f.write(f"--- Chunk {doc.metadata['chunk_index']} ---\n")
            f.write(f"Section Path: {doc.metadata['section_path']}\n")
            f.write(f"Clause ID: {doc.metadata['clause_id']}\n")
            f.write(f"Preview: {doc.metadata['preview']}\n")
            f.write(f"{doc.page_content}\n\n")
    # print(f"✅ 已輸出至：{save_path}")
    return all_docs

if __name__ == "__main__":
    file_path = "./markdownFile/KTL-QM-01_管理政策.md"
    docs = load_and_split_documents_markdown_indent(file_path)
    for doc in docs[:8]:
        print("\n🔹 預覽段落:")
        print(doc.page_content)
        print("🔸 Metadata:", doc.metadata)
