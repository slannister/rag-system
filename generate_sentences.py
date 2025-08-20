import torch
from langchain_huggingface.llms import HuggingFacePipeline
from langchain.schema import StrOutputParser
from langchain.prompts import ChatPromptTemplate
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import re
# 這是您提供的模型初始化函式，我們將它放在這裡
def initialize_llm_model(model_name: str) -> HuggingFacePipeline:
    """
    從 Hugging Face Hub 載入指定的生成式 LLM 並封裝為 LangChain 物件。
    """
    print(f"正在從 Hugging Face Hub 載入生成式 LLM: '{model_name}'...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, 
                                                 torch_dtype="auto",
                                                 device_map="auto")
    
    # 建立 transformers pipeline
    pipe = pipeline("text-generation", 
                    model=model, 
                    tokenizer=tokenizer, 
                    max_new_tokens=256, 
                    do_sample=False,
                    repetition_penalty=1.1,
                    trust_remote_code=True,
                    return_full_text=False)
    
    hf_llm = HuggingFacePipeline(pipeline=pipe)
    print(f"生成式 LLM '{model_name}' 載入成功。\n")
    # print(f"device set at {model.device}")

    return hf_llm

# --- 主程式執行區塊 ---
if __name__ == "__main__":
    # 1. --- 參數設定 ---
    # 您可以在這裡更換想測試的模型
    MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct" 
    # MODEL_NAME = "janhq/Jan-v1-4B"

    # 您可以在這裡更換想測試的原始查詢
    user_query = "能力試驗頻率是多久"

    # 2. --- 初始化 LLM ---
    # 呼叫上面的函式來載入模型
    llm = initialize_llm_model(MODEL_NAME)

    # 3. --- 定義 Prompt 和 Chain ---
    template = """
    你是一位「換句話說的高手」，擅長將原始查詢用不同角度與語意改寫成多個查詢，提升檢索多樣性與召回效果。

    ***請遵守以下規則：***
    - 請生成 5 條不同表述的查詢（每條聚焦澄清語意或切入角度不同）
    - 請以「純查詢文字」形式輸出每一條，之間僅用換行分隔，開頭不要有數字編號、標點、引號或其他多餘說明

    原始查詢：{query}

    輸出查詢：
    """
    prompt = ChatPromptTemplate.from_template(template)
    
    # 建立 LangChain 處理流程
    generate_queries_chain = prompt | llm | StrOutputParser() | (lambda x: [line.strip() for line in x.split('\n') if line.strip()])
    
    # 4. --- 執行 Chain 並傳入變數 ---
    print(f"正在為查詢 '{user_query}' 生成衍生查詢...")
    sub_queries = generate_queries_chain.invoke({"query": user_query})

    # 5. --- 印出結果 ---
    print("\n" + "="*50)
    print(f"原始查詢: {user_query}\n")
    print("生成的衍生查詢:")
    for _, sq in enumerate(sub_queries, 1):
        print(f"{sq}")
        print(f"{re.sub(r"^\d+\. ", "", sq)}")

    print("="*50 + "\n")