import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain_community.llms import HuggingFacePipeline
from langchain.chains import RetrievalQA, LLMChain
from langchain_core.prompts import PromptTemplate
from langchain.retrievers import RePhraseQueryRetriever

def get_llm(model_name="Qwen/Qwen2.5-0.5B-Instruct"):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto", torch_dtype="auto",
        trust_remote_code=True, low_cpu_mem_usage=True,
    )
    pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=512)
    return HuggingFacePipeline(pipeline=pipe)

def build_qa_chain(vector_store):
    llm = get_llm()
    
    # ✅ Step 1: 建立問題重寫 Retriever
    rephrase_retriever = RePhraseQueryRetriever.from_llm(
        retriever=vector_store.as_retriever(search_kwargs={"k": 5}),
        llm=llm,
        prompt=PromptTemplate(
            input_variables=["question"],
            template=(
                "請將使用者的問題重寫為一個更清晰、完整、可用於向量檢索的查詢：\n"
                "User: {question}\n"
                "Rewritten Query:"
            )
        )
    )

    # ✅ Step 2: 建立回答用 RetrievalQA 鏈
    prompt_template = """
    請嚴格根據以下文件內容回答問題，不要引入其他訊息，也不可顯示 prompt 本身。

    文件內容：
    {context}

    使用者問題：
    {question}

    請直接提供答案：
    """
    PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=rephrase_retriever,
        chain_type_kwargs={"prompt": PROMPT},
        return_source_documents=True
    )
    
    return qa_chain
