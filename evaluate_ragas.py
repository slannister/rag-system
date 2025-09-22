import opencc
import os
import json
import pandas as pd
from datasets import Dataset
from tqdm import tqdm
from dotenv import load_dotenv
load_dotenv()

from openai import OpenAI
from langchain_openai import ChatOpenAI

from ragas import evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    context_precision,
    context_recall,
    faithfulness,
    answer_relevancy,
)

import chunks_to_vs
from qa_chat import (
    CustomRerankRetriever,
    build_chain,
    build_llm, 
)

from sentence_transformers import CrossEncoder

# 建立 xAI 客戶端
client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL"), api_key=os.getenv("OPENAI_API_KEY"))

# 選用你的 Grok 模型，請務必確定有效（用 GET /v1/models 列出）
model_name = os.getenv("RAGAS_LLM_MODEL")

# 用 LangChain 的 OpenAI wrapper 包裝，讓 Ragas 能接受
grokl = ChatOpenAI(model=model_name, temperature=0, client=client)
judge_llm = LangchainLLMWrapper(grokl)

def load_golden_dataset(filepath):
    """從 CSV 或 JSONL 載入 question/ground_truth 的黃金資料集。"""
    if not os.path.exists(filepath):
        print(f"錯誤：找不到評估資料集 -> {filepath}")
        print("請先建立包含 'question' 與 'ground_truth' 欄位的 CSV 或 JSONL 檔。")
        return None

    data = []
    try:
        if filepath.endswith(".csv"):
            import csv as _csv
            with open(filepath, "r", newline="", encoding="utf-8") as f:
                reader = _csv.DictReader(f)
                for row in reader:
                    data.append(row)
        elif filepath.endswith(".jsonl"):
            with open(filepath, "r", encoding="utf-8") as f:
                for line in f:
                    data.append(json.loads(line.strip()))
        else:
            print("目前支援 .csv 或 .jsonl")
            return None

        # 簡單欄位檢查
        missing = [i for i, r in enumerate(data) if "question" not in r or "ground_truth" not in r]
        if missing:
            print(f"有 {len(missing)} 筆缺少 question/ground_truth（例：索引 {missing[:5]}）")

        print(f"成功載入 {len(data)} 筆評估資料：{filepath}")
        return data
    except Exception as e:
        print(f"讀取 {filepath} 時發生錯誤: {e}")
        return None


def main():
    print("--- RAG 評估：xAI Grok 作評審，Embeddings 沿用你的 EMBEDDING_MODEL ---")
    cc_s2tw = opencc.OpenCC("s2twp")

    # 2) 載入黃金題集
    golden_dataset_raw = load_golden_dataset("./golden_dataset/golden_dataset.jsonl")
    if not golden_dataset_raw:
        return

    # 3) 初始化你的 RAG（生成答案仍用你原先的模型）
    print("\n--- 初始化 RAG 系統 ---")
    CHUNK_DIRECTORIES = ["./chunkFile_SecLevel_split"]  # 如果需要可用於重建向量庫
    EMBEDDING_MODEL = "intfloat/multilingual-e5-large-instruct"
    PERSIST_DIRECTORY = f"./chroma_store_{EMBEDDING_MODEL.split('/')[1]}"
    GENERATOR_LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
    RERANKER_MODEL = "BAAI/bge-reranker-base"
    BASE_RETRIEVAL_K = 200
    FINAL_TOP_N = 5

    chunks = chunks_to_vs.load_chunks_from_directories(CHUNK_DIRECTORIES)

    # 與檢索一致的 embedding（也會提供給 Ragas 用）
    embedding_model = chunks_to_vs.initialize_embedding_model(EMBEDDING_MODEL, 512)

    vectorstore = chunks_to_vs.create_or_load_chroma_vectorstore(
        persist_directory=PERSIST_DIRECTORY,
        chunks=chunks,
        embedding_model=embedding_model,
    )

    reranker_model = CrossEncoder(RERANKER_MODEL, max_length=512)

    custom_retriever = CustomRerankRetriever(
        vectorstore=vectorstore,
        reranker=reranker_model,
        base_retrieval_k=BASE_RETRIEVAL_K,
        final_top_n=FINAL_TOP_N,
    )

    generator_llm = build_llm(GENERATOR_LLM_MODEL)
    chain = build_chain(custom_retriever, generator_llm)
    print("RAG 初始化完成。")

    # 4) 逐題生成 answer 與 contexts
    print("\n--- 生成待評估資料（answer + contexts）---")
    records = []
    for item in tqdm(golden_dataset_raw, desc="生成答案與上下文"):
        q = item["question"]

        docs = custom_retriever.get_relevant_documents(q)
        contexts = [d.page_content for d in docs]

        response = chain.invoke({"question": q, "chat_history": ""})
        answer = cc_s2tw.convert(str(response).strip())

        records.append({
            "question": q,
            "answer": answer,
            "contexts": contexts,
            "ground_truth": item["ground_truth"],
        })

    eval_dataset = Dataset.from_list(records)
    print(f"\n已生成 {len(eval_dataset)} 筆待評估資料。")

    # 5) Ragas 評估（judge = Grok；embeddings = 你的一致模型）
    print(f"\n--- 啟動 Ragas 評估（judge = xAI Grok；embeddings = {EMBEDDING_MODEL}）---")
    metrics = [context_precision, context_recall, faithfulness, answer_relevancy]

    result = evaluate(
        dataset=eval_dataset,
        metrics=metrics,
        llm=judge_llm,
        embeddings=embedding_model  # 若你有指定 embedding
    )

    print("評估完成！")

    # 6) 輸出
    print("\n--- 整體平均分數（Overall）---")
    avg_scores = {
        metric: sum(d.get(metric, 0) for d in result.scores) / len(result.scores)
        for metric in result.scores[0].keys()
    }
    for metric, avg in avg_scores.items():
        print(f"{metric:20s}: {avg:.4f}")
        
    item_df = result.to_pandas()
    print("\n--- 部分逐題結果（前 5 筆）---")
    with pd.option_context("display.max_colwidth", 80, "display.width", 160):
        print(item_df.head(5))

    out_dir = "./qa_logs"
    os.makedirs(out_dir, exist_ok=True)
    overall_path = os.path.join(out_dir, "ragas_overall_scores.json")
    output = {
        "all_runs": result.scores,
        "average_scores": avg_scores
    }

    with open(overall_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    item_csv = os.path.join(out_dir, "ragas_item_scores.csv")
    item_df.to_csv(item_csv, index=False)

    print(f"\n已輸出：\n- Overall: {overall_path}\n- Items CSV: {item_csv}\n")


if __name__ == "__main__":
    main()
