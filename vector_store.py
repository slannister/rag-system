import os
from langchain_community.embeddings.huggingface import HuggingFaceEmbeddings
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import Chroma
import torch

def get_embeddings(model_name: str = "shibing624/text2vec-base-chinese"):
    """
    獲取 HuggingFace 嵌入模型。

    Args:
        model_name (str): HuggingFace 模型的名稱，預設為 shibing624/text2vec-base-chinese。
                         您只需修改此參數，即可切換到其他中文嵌入模型。

    Returns:
        HuggingFaceEmbeddings: 嵌入模型實例。
    """
    # HuggingFaceEmbeddings 會在第一次運行時自動下載模型。
    print(f"正在載入或下載嵌入模型：{model_name}...")
    try:
        if model_name == "BAAI/bge-large-zh-v1.5":
            embeddings = HuggingFaceBgeEmbeddings(model_name=model_name,
                                            encode_kwargs={"normalize_embeddings": True},
                                            query_instruction="為這個句子生成表示以用於檢索：")
        else:
            # embeddings = HuggingFaceEmbeddings(
            #                                 model_name = model_name,
            #                                 model_kwargs = {"torch_dtype": torch.float16}
            #                             )
            embeddings = HuggingFaceEmbeddings(
                                            model_name="Qwen/Qwen3-Embedding-0.6B",
                                            # 外層的 model_kwargs 會傳給 SentenceTransformer(...)
                                            model_kwargs={
                                                "model_kwargs": {"torch_dtype": torch.float16}
                                            },
                                            encode_kwargs={"normalize_embeddings": True}
                                        )

        print("嵌入模型載入成功。")
        return embeddings, model_name
    except Exception as e:
        print(f"載入 HuggingFace 模型時發生錯誤：{e}")
        return None

def load_or_create_vector_store(
    docs_split,
    embeddings,
    model_name: str,
    persist_dir_base: str = "./chroma_store"
):
    """
    載入現有的向量資料庫，如果不存在則創建一個新的。

    Args:
        docs_split (list): 切分後的文件區塊列表。
        embeddings (HuggingFaceEmbeddings): 嵌入模型實例。
        persist_dir (str): 向量資料庫的儲存路徑。

    Returns:
        Chroma: 向量資料庫實例。
        看一下retriver 的相關設定有什麼，相似度怎麼抓
    """
    # 檢查儲存目錄是否已存在，這是最安全的判斷方式。
    persist_dir = f"{persist_dir_base}_{model_name.replace('/', '_')}"

    if os.path.exists(persist_dir) and os.listdir(persist_dir):
        print(f"偵測到現有的向量資料庫，正在從 '{persist_dir}' 載入...")
        try:
            # 嘗試從目錄載入，這會檢查目錄的有效性
            vector_store = Chroma(
                persist_directory=persist_dir,
                embedding_function=embeddings
            )
            print("向量資料庫載入成功。")
            return vector_store
        except Exception as e:
            # 如果目錄存在但載入失敗（例如文件損壞），則重新創建
            print(f"從 '{persist_dir}' 載入失敗，正在重新創建。錯誤訊息：{e}")
            vector_store = Chroma.from_documents(
                docs_split,
                embedding=embeddings,
                persist_directory=persist_dir
            )
            # 記得 persist() 是非同步操作，在某些環境下可能需要手動調用
            # `from_documents` 內部通常會自動 persist
            vector_store.persist()
            print("向量資料庫創建成功。")
            return vector_store
    else:
        print(f"找不到現有的向量資料庫，正在創建一個新的並儲存到 '{persist_dir}'...")
        # 如果目錄不存在或為空，直接創建
        vector_store = Chroma.from_documents(
            docs_split,
            embedding=embeddings,
            persist_directory=persist_dir
        )
        vector_store.persist()
        print("向量資料庫創建成功。")
        return vector_store
