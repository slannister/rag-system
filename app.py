import streamlit as st
import warnings
import opencc
import time

# --- 匯入您既有的模組 ---
import chunks_to_vs
import qa_chat  # 匯入 qa_chat.py 的功能

# --- 匯入第三方套件 ---
from sentence_transformers import CrossEncoder
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain_community.llms.huggingface_pipeline import HuggingFacePipeline
from langchain_core.messages import HumanMessage, AIMessage

# 忽略特定警告
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)


# --- Streamlit 特有的修改與快取 ---

@st.cache_resource
def load_retriever():
    """載入並快取 Retriever"""
    CHUNK_DIRECTORIES = ["./chunkFile_SecLevel_split"]
    EMBEDDING_MODEL = "intfloat/multilingual-e5-large-instruct"
    EMBEDDING_MAX_LENGTH = 512
    PERSIST_DIRECTORY = f"./chroma_store_{EMBEDDING_MODEL.split('/')[1]}"
    RERANKER_MODEL = "BAAI/bge-reranker-base"
    BASE_RETRIEVAL_K = 200
    FINAL_TOP_N = 5

    chunks = chunks_to_vs.load_chunks_from_directories(CHUNK_DIRECTORIES)
    embedding_model = chunks_to_vs.initialize_embedding_model(EMBEDDING_MODEL, EMBEDDING_MAX_LENGTH)
    vectorstore = chunks_to_vs.create_or_load_chroma_vectorstore(
        persist_directory=PERSIST_DIRECTORY, chunks=chunks, embedding_model=embedding_model
    )
    reranker_model = CrossEncoder(RERANKER_MODEL, max_length=EMBEDDING_MAX_LENGTH)
    
    retriever = qa_chat.CustomRerankRetriever(
        vectorstore=vectorstore,
        reranker=reranker_model,
        base_retrieval_k=BASE_RETRIEVAL_K,
        final_top_n=FINAL_TOP_N
    )
    return retriever

@st.cache_resource
def load_llm_and_chain(_retriever):
    """載入並快取 LLM 和整個問答鏈"""
    LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
    
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True,
    )
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=1024,
        temperature=0.1,
        top_p=0.95,
        repetition_penalty=1.15,
        return_full_text=False
    )
    llm = HuggingFacePipeline(pipeline=pipe)
    
    chain = qa_chat.build_chain(_retriever, llm)
        
    return chain

# --- Streamlit App 主體 ---

def main():
    st.set_page_config(page_title="高田資安實驗室文件問答系統", page_icon="💬", layout="wide")

    # --- 初始化 session state ---
    if "chats" not in st.session_state:
        st.session_state.chats = {}
    
    if "active_chat_id" not in st.session_state or st.session_state.active_chat_id not in st.session_state.chats:
        # 首次執行時，建立一個預設的對話
        first_chat_id = f"chat_{time.time()}"
        st.session_state.chats[first_chat_id] = {"title": "新的對話", "messages": []}
        st.session_state.active_chat_id = first_chat_id
    
    # --- 側邊欄 UI ---
    with st.sidebar:
        st.title("對話紀錄")
        
        if st.button("➕ 新的對話", use_container_width=True):
            new_chat_id = f"chat_{time.time()}"
            st.session_state.chats[new_chat_id] = {"title": "新的對話", "messages": []}
            st.session_state.active_chat_id = new_chat_id
            st.rerun()

        st.divider()

        # 反向顯示對話按鈕，讓最新的在最上面
        for chat_id in reversed(list(st.session_state.chats.keys())):
            chat_data = st.session_state.chats[chat_id]
            # 截斷過長的標題
            button_label = chat_data["title"][:30] + "..." if len(chat_data["title"]) > 30 else chat_data["title"]
            
            # 標示當前選擇的對話
            button_type = "primary" if chat_id == st.session_state.active_chat_id else "secondary"
            if st.button(button_label, key=f"switch_{chat_id}", use_container_width=True, type=button_type):
                st.session_state.active_chat_id = chat_id
                st.rerun()

    # --- 主聊天介面 ---
    st.title("高田資安實驗室文件問答系統")
    st.caption("本系統使用 RAG 技術，結合本地文件庫提供精確問答。")
    run_chat_interface()

def run_chat_interface():
    # 初始化繁簡轉換器
    cc_t2s = opencc.OpenCC("tw2s")
    cc_s2tw = opencc.OpenCC("s2twp")

    # 載入核心元件
    try:
        retriever = load_retriever()
        chain = load_llm_and_chain(retriever)
    except Exception as e:
        st.error(f"初始化模型時發生錯誤：{e}")
        st.exception(e)
        st.stop()

    # 取得當前活躍的對話
    active_chat_id = st.session_state.active_chat_id
    active_chat = st.session_state.chats[active_chat_id]

    # 顯示當前對話的訊息
    for message in active_chat["messages"]:
        with st.chat_message(message.type):
            st.markdown(message.content)

    # 使用者輸入
    if user_input := st.chat_input("請在這裡輸入您的問題..."):
        # 將使用者訊息加入當前對話
        user_message = HumanMessage(content=user_input)
        active_chat["messages"].append(user_message)
        
        # 如果是新對話的第一則訊息，用它來當作標題
        if active_chat["title"] == "新的對話":
            active_chat["title"] = user_input
            # 我們在這裡不使用 st.rerun()，標題會在下次互動時自然更新
        
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            message_placeholder.markdown("思考中...")
            
            try:
                user_s = cc_t2s.convert(user_input)
                # 從當前對話中建立歷史紀錄
                chat_history_for_prompt = qa_chat.format_chat_history_for_prompt(active_chat["messages"][:-1])

                response_s = chain.invoke({
                    "question": user_s,
                    "chat_history": chat_history_for_prompt
                })
                
                response_tw = cc_s2tw.convert(response_s)

                full_response = ""
                for chunk in response_tw:
                    full_response += chunk
                    time.sleep(0.01)
                    message_placeholder.markdown(full_response + "▌")
                message_placeholder.markdown(full_response)

            except Exception as e:
                full_response = f"處理您的請求時發生錯誤：{e}"
                st.error(full_response)
                st.exception(e)
            
        ai_message = AIMessage(content=full_response)
        active_chat["messages"].append(ai_message)

        qa_chat.append_jsonl(qa_chat.CHAT_LOG_PATH, {
            "timestamp": qa_chat._ts(),
            "chat_id": active_chat_id,
            "user_input_tw": user_input,
            "answer_tw": full_response
        })
        
        # 重新整理介面以顯示新訊息和更新的側邊欄標題
        st.rerun()

if __name__ == "__main__":
    main()

