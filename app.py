import time

import opencc
import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage

import qa_chat


@st.cache_resource
def load_chain():
    return qa_chat.build_chain(qa_chat.build_retriever(), qa_chat.build_llm(), with_sources=True)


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
        chain = load_chain()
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
            sources = message.additional_kwargs.get("sources", [])
            if sources:
                with st.expander(f"檢視檢索段落（{len(sources)}）"):
                    for rank, doc in enumerate(sources, 1):
                        label = doc.metadata.get("chunk_id") or doc.metadata.get("source") or "文件"
                        st.text(f"{rank}. {label}")
                        st.text(doc.page_content)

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

        sources = []
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            message_placeholder.markdown("思考中...")
            
            try:
                user_s = cc_t2s.convert(user_input)
                # 從當前對話中建立歷史紀錄
                chat_history_for_prompt = qa_chat.format_chat_history_for_prompt(active_chat["messages"][:-1])

                result = chain.invoke({
                    "question": user_s,
                    "chat_history": chat_history_for_prompt
                })
                
                sources = result["documents"]
                full_response = cc_s2tw.convert(result["answer"])
                message_placeholder.markdown(full_response)
            except Exception as e:
                full_response = f"處理您的請求時發生錯誤：{e}"
                st.error(full_response)
                st.exception(e)
            
        ai_message = AIMessage(content=full_response, additional_kwargs={"sources": sources})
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

