import subprocess
import os

def convert_docx_to_md(docx_path, md_path):
    """
    將 Word (.docx) 檔案轉換為 Markdown (.md) 檔案。

    此函數利用 Pandoc 這個強大的文件轉換工具。
    請確保您的系統上已安裝 Pandoc。

    Args:
        docx_path (str): 輸入的 Word 檔案路徑。
        md_path (str): 輸出的 Markdown 檔案路徑。
    """
    # 檢查輸入檔案是否存在
    if not os.path.exists(docx_path):
        print(f"錯誤：找不到檔案 '{docx_path}'。")
        return

    # 檢查 Pandoc 是否已安裝
    try:
        # 嘗試執行 pandoc --version 來檢查是否可用
        subprocess.run(["pandoc", "--version"], capture_output=True, check=True)
    except FileNotFoundError:
        print("錯誤：Pandoc 未安裝或不在系統路徑中。")
        print("請先前往 https://pandoc.org/installing.html 下載並安裝 Pandoc。")
        return
    except subprocess.CalledProcessError as e:
        print(f"執行 Pandoc 時發生錯誤：{e}")
        print(f"Pandoc 錯誤訊息：{e.stderr.decode('utf-8')}")
        return

    # 構建 Pandoc 轉換命令
    # -s: 產生獨立文件 (standalone)
    # -t markdown: 指定輸出格式為 markdown
    # -o <output>: 指定輸出檔案路徑
    command = ["pandoc", "-s", docx_path, "-t", "markdown", "-o", md_path]

    try:
        print(f"正在將 '{docx_path}' 轉換為 '{md_path}'...")
        # 執行命令
        result = subprocess.run(command, capture_output=True, check=True, text=True, encoding='utf-8')
        print("轉換成功！")
        
        # 顯示 Pandoc 的標準輸出和錯誤，通常用於顯示警告或額外資訊
        if result.stdout:
            print("\nPandoc 標準輸出：")
            print(result.stdout)
        if result.stderr:
            print("\nPandoc 標準錯誤 (可能有警告)：")
            print(result.stderr)
            
    except subprocess.CalledProcessError as e:
        print(f"轉換過程中發生錯誤：{e}")
        print(f"錯誤訊息：{e.stderr}")
    except Exception as e:
        print(f"發生未知錯誤：{e}")

if __name__ == "__main__":
    # 設定您的 Word 檔案路徑和輸出的 Markdown 檔案路徑
    # 請將 'your_document.docx' 替換為您實際的檔案名稱
    for folder in os.listdir("/Users/chiaying/rag-project/品質文件/"):
        if folder != ".DS_Store":
            for file in os.listdir(os.path.join("/Users/chiaying/rag-project/品質文件/", folder)):
                if file.endswith('.docx'):
                    input_docx_file = os.path.join("/Users/chiaying/rag-project/品質文件/", folder, file)
                    output_md_file = f"/Users/chiaying/rag-project/markdownFile/{file.replace(".docx", "")}.md"

                    convert_docx_to_md(input_docx_file, output_md_file)
