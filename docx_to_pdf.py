import os
from docx2pdf import convert

def convert_docx_to_pdf(docx_path: str):
    """
    將指定的 .docx 檔案轉換為 .pdf 檔案，並儲存在相同目錄下。

    Args:
        docx_path (str): 輸入的 .docx 檔案完整路徑。
    """
    # 檢查檔案是否存在且副檔名是否正確
    if not os.path.exists(docx_path):
        print(f"[錯誤] 檔案不存在：{docx_path}")
        return
        
    if not docx_path.lower().endswith('.docx'):
        print(f"[錯誤] 輸入的檔案不是 .docx 格式：{docx_path}")
        return

    # 產生輸出的 PDF 檔案路徑
    pdf_path = os.path.join("./pdfFile", f"{os.path.basename(docx_path).replace(".docx", ".pdf")}")

    print(f"正在將 '{os.path.basename(docx_path)}' 轉換為 PDF...")

    try:
        # 執行轉換
        convert(docx_path, pdf_path)
        print(f"[成功] 檔案已成功轉換並儲存至：")
        print(pdf_path)
    except Exception as e:
        # 處理轉換過程中可能發生的錯誤
        print(f"\n[轉換失敗] 處理檔案時發生錯誤：{e}")

# ===== 主要執行區塊 =====
if __name__ == "__main__":
    for folder in os.listdir("./品質文件"):
        if folder == "二階文件":
            for file in os.listdir(os.path.join("./品質文件", folder)):
                if file.endswith('.docx'):
                    input_file_path = os.path.join("./品質文件", folder, file)

                    convert_docx_to_pdf(input_file_path)
