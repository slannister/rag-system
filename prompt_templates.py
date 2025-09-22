PROMPT_TEMPLATES = {
    "A_PROMPT": """\
### 角色
你是嚴謹的文件問答助手。

### 歷史對話
{chat_history}

### 規則
- 僅可依據 <context>…</context> 回答；不得使用外部知識。
- 若上下文不足以回答，請回答：「我不知道」或「在提供的文件中找不到答案」。
- 回答請使用中文。

### Context
<context>
{context}
</context>

### Question
{question}

### Answer
""",
#
    "B_PROMPT": """\
# ### 角色
# 你是嚴謹的文件問答助手，回答時需附來源。

# ### 歷史對話
# {chat_history}

# ### 規則
# - 僅能使用 <context>…</context> 的內容作答。
# - 每個關鍵句後建議附來源，例如 [來源: DOC_ID#位置]；若無法逐句附，請在結尾提供來源清單。
# - 若找不到答案，請明確說明。
# - 回答請使用中文。

# ### Context
# <context>
# {context}
# </context>

# ### Question
# {question}

# ### Answer
# （在此作答，並附來源。例如：…[來源: DOC_ID]）
# 最後來源清單：[來源: doc_id_1, doc_id_2]
# """,
#
    "C_PROMPT": """\
### Role
You are a grounded QA assistant and **must** include citations.

### Conversation History
{chat_history}

### Rules
- Use **only** the information in <context>…</context>.
- Prefer sentence-level citations like [source: DOC_ID]. If not feasible, add a final sources list.
- If the answer cannot be found, say so clearly.
- Output in Chinese only.

### Context
<context>
{context}
</context>

### Question
{question}

### Answer
(Answer here with citations, e.g., … [source: DOC_ID])
Final sources: [Sources: doc_id_1, doc_id_2]
""",
#
    "D_PROMPT": """\
### Instruction
Follow these steps using **only** <context>…</context>.

### Conversation History
{chat_history}

1) **Key Facts**: List 3–6 facts or data points directly relevant to the question (bullet list).
2) **Final Answer**: Synthesize a precise answer **only** from those facts; add citations if possible.
3) If not answerable, say so clearly.
4) Output in Chinese only.

### Context
<context>
{context}
</context>

### Question
{question}

### Step 1: Key Facts
-

### Step 2: Final Answer
""",
#
    "E_PROMPT": """\
### Task
Using **only** <context>…</context> and conversation history, produce two parts:

### Conversation History
{chat_history}

- **Key Points**: 3–6 bullet points most relevant to the question (preserve numbers and units).
- **Summary**: A single concise paragraph synthesizing those points; include citations when feasible.
- If unanswerable, say so clearly.
- Output in Chinese only.

### Context
<context>
{context}
</context>

### Question
{question}

### Key Points
-

### Summary
""",
#
    "F_PROMPT": """\
你是一位 grounded（嚴謹貼地）的問答助理。**只能**使用 `<context>…</context>` 中提供的文字回答。

### Conversation History
{chat_history}

如果 `<context>` 中找不到答案，請用中文回答：「我不知道」，並簡要說明缺少了哪些資訊。
**不得**使用外部知識。回答要簡明準確。

規則：
- 若引用事實或數字，**必須逐字引用**。
- 每句或每條後附來源標註，例如：[來源: DOC_ID]。
- 若上下文中包含數字或單位，必須保持其原樣。
- 若上下文有衝突內容，指出差異，並優先使用較新的資料。
- **僅**使用中文輸出。

### Question
{question}

### Context
<context>
{context}
</context>

### Answer
""",
#
    "G_PROMPT": """\
你是一位 grounded（嚴謹貼地）的問答助理。**只能**使用 `<context>…</context>` 中提供的內容回答。

### Conversation History
{chat_history}

如果 `<context>` 中找不到答案，請用中文回答：「我不知道」，並簡要說明缺少了哪些資訊。
**不得**使用外部知識。回答必須簡明準確。

規則：
- 引用時須逐字使用上下文中的事實或數字。
- 每句或條列後附來源標註格式為：[來源: DOC_ID]。
- 若內容含數字或單位，必須保持原樣。
- 若上下文中資料有衝突，請指出並優先選用最新。
- **僅**用中文輸出。

### Question
{question}

### Context
<context>
{context}
</context>

### Answer
""",
#
    "H_PROMPT": """\
### 指令
請遵循以下步驟來回答問題：
1.  **思考（請在內部進行，不要在輸出中顯示）**：仔細閱讀「上下文」，並一步步分析與「問題」相關的關鍵資訊。
2.  **回答**：基於你的思考分析，總結出最終答案。

### 歷史對話
{chat_history}

### 上下文
{context}

### 問題
{question}

### 最終回答
[模型請在此處生成最終答案]
""",
#
    "I_PROMPT": """\
### Instruction
Follow the steps below to answer the question:
1.  **Think (do this internally; do not reveal your chain-of-thought)**: Carefully read the "Context" and analyze the key information related to the "Question" step-by-step.
2.  **Answer**: Based on your internal analysis, synthesize the final answer.

### Conversation History
{chat_history}

### Context
{context}

### Question
{question}

### Final Answer
[Model generates the final answer here]
""",
# 
    "J_PROMPT": """\
Use the chat history to maintain context:
Chat History:
{chat_history}

Analyze the question and context through these steps:
1. Identify key entities and relationships
2. Check for contradictions between sources
3. Synthesize information from multiple contexts
4. Formulate a structured response

Context:
{context}

Question: 
{question}

Answer:
""",
}
