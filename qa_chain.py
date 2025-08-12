import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain_community.llms import HuggingFacePipeline
from langchain.chains import RetrievalQA, LLMChain
from langchain_core.prompts import PromptTemplate
from langchain.retrievers import RePhraseQueryRetriever
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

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
    
    # 建立問題重寫 Retriever
    rephrase_retriever = RePhraseQueryRetriever.from_llm(
        retriever=vector_store.as_retriever(search_kwargs={"k": 200}),
        llm=llm,
        prompt=PromptTemplate(
            input_variables=["question"],
            template=(
                "請將使用者的問題在不更改原本的意思下，重寫為一個更清晰且完整的句子，"
                "可用於文件上的向量檢索的查詢，不需要再加上其他多餘的例子或建議文字：\n"
                "User: {question}\n"
                "Rewritten Query:"
            )
        )
    )
    # 包装成 re-ranked retriever
    rerank_model = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-base")
    compressor = CrossEncoderReranker(model=rerank_model, top_n=5)

    reranked_retriever = ContextualCompressionRetriever(
        base_retriever=rephrase_retriever,
        base_compressor=compressor
    )

    # 建立回答用 RetrievalQA 鏈
    prompt_template = prompt_template = """
        指令：你是一個高精度的文件提取與問答助理。你的唯一任務是嚴格遵循下方的處理步驟，從「來源文件」中提取資訊來回答
        「使用者問題」。

        處理步驟：
        1.  **分析與定位**：仔細閱讀「使用者問題」，然後在「來源文件」中定位所有與問題直接相關的句子或段落。

        2.  **判斷與回答**：
            * **如果**找到能直接回答問題的資訊：
                a. **組織答案**：將找到的資訊整合成一個清晰、直接的答案。如果答案包含多個獨立的要點或步驟，請務必使用點列式 (bullet points) 格式呈現。
                b. **引用來源**：在答案的結尾，另起一行並以「來源：」開頭，然後完整引用文件中最能支持你答案的一句原文。
            * **如果**文件內容不足以回答問題，或問題與文件無關：
                你**必須**直接回答：「根據提供的文件，無法回答此問題。」

        禁止在最終答案中加入任何額外的解釋、推測或提及此提示語本身。
        ---

        [來源文件]
        {context}

        ---

        [使用者問題]
        {question}

        ---

        [助理回答]
    """
    PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=reranked_retriever,
        chain_type_kwargs={"prompt": PROMPT},
        return_source_documents=True
    )
    
    return qa_chain
