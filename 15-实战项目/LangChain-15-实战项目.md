---
noteId: "15-projects"
tags: []
---

# LangChain 实战项目

> 基于 LangChain 1.x+ / Python 3.14。使用 DeepSeek 作为模型提供商，`uv` 作为包管理器。本章串联前 14 章所有知识，完成三个难度递进的完整 LLM 项目。**每个项目都可在本地跑通**，代码骨架覆盖核心流程，细节交由你动手完善。

---

## 项目路线图

```
项目1: 智能文档问答   →  项目2: 个人AI助手    →  项目3: 全栈知识库
RAG 基础               Agent + Tools           LangGraph + FastAPI
难度⭐⭐               难度⭐⭐⭐              难度⭐⭐⭐⭐
第5、6、8章            第9、10、12章            第6、8、9、10、12、14章
```

---

## 项目1：智能文档问答机器人 (PDF QA Bot)

### 需求描述

用户可以上传一个 PDF 文件（或阅读一个本地 PDF），然后通过自然语言提问获取基于文档内容的回答，回答中包含引用来源。

**核心用户故事**：
1. 用户指定 PDF 文件路径
2. 系统加载 PDF、切片、向量化、存入向量数据库
3. 用户提问"这份文档主要讲了什么？"
4. 系统检索相关片段，结合 LLM 生成回答，附带来源引用

### 技术栈

| 组件 | 技术选型 | 对应章节 |
|------|---------|---------|
| 模型 | `init_chat_model("deepseek-chat")` | 第1-2章 |
| 文档加载 | `PyPDFLoader` | 第6章 |
| 文本分割 | `RecursiveCharacterTextSplitter` | 第6章 |
| Embedding | `OpenAIEmbeddings` 或 `FakeEmbeddings` | 第6章 |
| 向量数据库 | `Chroma` 或 `InMemoryVectorStore` | 第8章 |
| RAG Chain | LCEL (`retriever | prompt | model`) | 第8章 |

### 架构图

```
+-----------+     +------------------+     +-------------+
| PDF 文件   | --> | PyPDFLoader      | --> | Document    |
| (input.pdf)|     | 加载为 Document   |     | 对象列表    |
+-----------+     +------------------+     +------+------+
                                                  |
                                          +-------v--------+
                                          | TextSplitter    |
                                          | chunk_size=1000 |
                                          | overlap=200     |
                                          +-------v--------+
                                                  |
                                          +-------v--------+
                                          | Embeddings      |
                                          | 文本 → 向量     |
                                          +-------v--------+
                                                  |
                                          +-------v--------+
                                          | VectorStore     |
                                          | Chroma / InMem  |
                                          +-------+--------+
                                                  |
            +-------------------------------------+
            |
+-----------v-----------+     +------------------+
| 用户提问              | --> | Retriever        |
| "主要讲了什么？"       |     | 相似度搜索 top-k  |
+-----------------------+     +--------+---------+
                                       |
                               +-------v--------+
                               | Prompt Template |
                               | 上下文 + 问题    |
                               +-------v--------+
                                       |
                               +-------v--------+
                               | LLM (DeepSeek) |
                               | 生成带引用回答   |
                               +----------------+
```

### 关键代码骨架

```python
# ============================================================
# 项目1：PDF 文档问答机器人
# ============================================================
from langchain.chat_models import init_chat_model
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.embeddings import FakeEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

# ============================================================
# 步骤1：加载 PDF
# ============================================================
# loader = PyPDFLoader("your_document.pdf")
# documents = loader.load()
# 如果没有 PDF 文件，用模拟文档演示
from langchain_core.documents import Document

documents = [
    Document(page_content="LangChain 是一个用于构建 LLM 应用的编排框架。它提供了 Chain、Agent、Retriever 等核心抽象，帮助开发者快速构建复杂的 LLM 应用。", metadata={"source": "langchain_intro.pdf", "page": 1}),
    Document(page_content="LangServe 可以将 LangChain chain 一键部署为 REST API，自动生成 Swagger 文档和交互式 playground。", metadata={"source": "langchain_intro.pdf", "page": 2}),
    Document(page_content="LangGraph 是 LangChain 生态中的有状态工作流引擎，适合构建多步骤、有分支和循环的复杂 Agent。", metadata={"source": "langchain_intro.pdf", "page": 3}),
    Document(page_content="使用向量数据库（如 Chroma、FAISS）可以实现语义搜索和 RAG（检索增强生成）。RAG 将检索到的文档片段作为 LLM 的上下文。", metadata={"source": "langchain_intro.pdf", "page": 4}),
    Document(page_content="DeepSeek 模型支持 function calling、流式输出和 JSON mode，与 LangChain 的 with_structured_output() 良好兼容。", metadata={"source": "langchain_intro.pdf", "page": 5}),
]

# ============================================================
# 步骤2：文本分割 + 向量化
# ============================================================
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
)
chunks = text_splitter.split_documents(documents)

# 使用 FakeEmbeddings 演示（生产环境换成 OpenAIEmbeddings 等）
vectorstore = InMemoryVectorStore(embedding=FakeEmbeddings(size=128))
vectorstore.add_documents(chunks)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# ============================================================
# 步骤3：定义 RAG Chain
# ============================================================
prompt = ChatPromptTemplate.from_messages([
    ("system", """基于以下上下文回答问题。如果上下文中没有相关信息，请如实说不知道。

上下文：
{context}

回答要求：简洁、准确，并注明信息来源。"""),
    ("human", "{question}"),
])

def format_docs(docs):
    """将检索到的文档格式化为上下文字符串。"""
    formatted = []
    for i, doc in enumerate(docs):
        source = doc.metadata.get("source", "未知")
        page = doc.metadata.get("page", "?")
        formatted.append(f"[来源{i+1}: {source} 第{page}页]\n{doc.page_content}")
    return "\n\n".join(formatted)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | model
    | StrOutputParser()
)

# ============================================================
# 步骤4：交互式问答
# ============================================================
print("=" * 50)
print("PDF 文档问答机器人")
print("=" * 50)
print("可用文档片段数:", len(chunks))
print("输入 Q 退出")
print("=" * 50)

while True:
    question = input("\n你的问题：")
    if question.upper() == "Q":
        print("再见！")
        break

    print("\n正在检索相关文档...")
    answer = rag_chain.invoke(question)
    print(f"\n回答：\n{answer}")
```

### 验收标准

- [ ] PDF 加载成功，文档被正确切片
- [ ] 提问"LangChain 是什么"能返回基于文档的回答
- [ ] 回答中包含来源引用
- [ ] 提问"今天天气怎么样"时回答"不知道"（文档中无此信息）
- [ ] 至少传入 5 个文档片段

---

## 项目2：个人 AI 助手 Agent (Personal AI Assistant)

### 需求描述

构建一个带有多工具的个人 AI 助手，支持天气查询、网页搜索（模拟）、数学计算、文件笔记管理。

**核心用户故事**：
1. 用户说"查一下杭州天气"
2. Agent 自动调用 `get_weather` 工具获取天气数据
3. 用户说"帮我计算 1024 * 768"
4. Agent 自动调用 `calculator` 工具
5. 用户说"搜索 LangGraph 的最新信息"
6. Agent 调用 `web_search` 工具（模拟）
7. 多轮对话中 Agent 记住之前的上下文
8. 所有操作有 Token 消耗统计

### 技术栈

| 组件 | 技术选型 | 对应章节 |
|------|---------|---------|
| 模型 | `init_chat_model("deepseek-chat")` | 第2章 |
| Agent | `create_react_agent` (LangGraph) | 第10章 |
| 工具 | `@tool` 自定义工具 | 第9章 |
| 记忆 | `MemorySaver` (LangGraph) | 第5、10章 |
| 回调 | `BaseCallbackHandler` (Token 监控) | 第12章 |
| 流式 | `agent.stream()` | 第12章 |

### 架构图

```
                  +-----------------------------+
                  |       用户输入              |
                  | "查杭州天气，算1024*768"     |
                  +-------------+---------------+
                                |
                  +-------------v---------------+
                  |     React Agent             |
                  |  (create_react_agent)        |
                  |                             |
                  |  思考 → 决策 → 执行 → 观察   |
                  +--+--------+--------+-------+
                     |        |        |
            +--------v-+ +---v----+ +-v-------+
            | Weather  | | Calc   | | Search  |
            | Tool     | | Tool   | | Tool    |
            +----------+ +--------+ +---------+
                     |        |        |
                  +--v--------v--------v--+
                  | MemorySaver            |
                  | (对话历史/状态持久化)    |
                  +-----------v-----------+
                              |
                  +-----------v-----------+
                  | TokenMonitor           |
                  | (BaseCallbackHandler)  |
                  +-----------v-----------+
                              |
                  +-----------v-----------+
                  | 最终回复 + 统计信息      |
                  +-----------------------+
```

### 关键代码骨架

```python
# ============================================================
# 项目2：个人 AI 助手 Agent
# ============================================================
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_core.callbacks import BaseCallbackHandler
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from dotenv import load_dotenv
import datetime

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

# ============================================================
# 工具1：天气查询
# ============================================================
@tool
def get_weather(city: str) -> str:
    """查询指定城市的实时天气信息。

    Args:
        city: 城市名称，如"北京"、"上海"、"杭州"
    """
    weather_db = {
        "北京": "晴，18°C ~ 28°C，北风3级，湿度40%",
        "上海": "多云转阴，22°C ~ 30°C，东南风2级，湿度65%",
        "杭州": "小雨，20°C ~ 25°C，东北风3级，湿度80%",
        "深圳": "晴，25°C ~ 32°C，西南风2级，湿度55%",
        "成都": "阴，18°C ~ 24°C，无持续风向，湿度70%",
    }
    return weather_db.get(city, f"抱歉，暂不支持查询 {city} 的天气。支持的城市：{list(weather_db.keys())}")

# ============================================================
# 工具2：计算器
# ============================================================
@tool
def calculator(expression: str) -> str:
    """计算数学表达式。支持加减乘除、幂运算和括号。

    Args:
        expression: 数学表达式字符串，如 "256 * 128 + 100"
    """
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return f"{expression} = {result}"
    except Exception as e:
        return f"计算错误: {e}。请检查表达式格式。"

# ============================================================
# 工具3：网页搜索（模拟）
# ============================================================
@tool
def web_search(query: str) -> str:
    """在网络上搜索信息（模拟实现）。

    Args:
        query: 搜索关键词
    """
    search_db = {
        "langgraph": "LangGraph 是 LangChain 推出的有状态工作流引擎，于2024年发布。它支持定义多步骤、带条件分支和循环的 Agent 流程。与 LangChain 的 Chain 相比，LangGraph 提供了更灵活的图结构编排能力。",
        "deepseek": "DeepSeek 是深度求索公司开发的大语言模型系列。最新版本 DeepSeek-V3 在代码生成、数学推理和多语言任务上表现出色。API 价格极具竞争力：输入 ¥1/百万token，输出 ¥2/百万token。",
        "langchain": "LangChain 是目前最流行的 LLM 应用开发框架，生态包括 LangChain（编排）、LangSmith（监控）、LangServe（部署）、LangGraph（工作流）四大组件。",
        "python": "Python 3.14 是最新版本，带来了更好的错误提示和性能优化。Python 在 AI/ML 领域是最主流语言。",
    }
    for key, value in search_db.items():
        if key in query.lower():
            return value
    return f'关于"{query}"的搜索结果：该话题信息暂未收录，建议查阅官方文档获取最新信息。'

# ============================================================
# 工具4：笔记管理
# ============================================================
notes_store = {}

@tool
def save_note(title: str, content: str) -> str:
    """保存一条笔记。

    Args:
        title: 笔记标题
        content: 笔记内容
    """
    notes_store[title] = {
        "content": content,
        "time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    return f'笔记"{title}"已保存。'

@tool
def list_notes() -> str:
    """列出所有已保存的笔记标题。"""
    if not notes_store:
        return "暂无笔记。"
    return "已保存的笔记：\n" + "\n".join(f"  - {title}" for title in notes_store.keys())

# ============================================================
# Token 监控回调
# ============================================================
class TokenMonitor(BaseCallbackHandler):
    def __init__(self):
        self.llm_calls = 0
        self.tool_calls = 0
        self.total_prompt = 0
        self.total_completion = 0

    def on_llm_start(self, serialized, prompts, **kwargs):
        self.llm_calls += 1

    def on_llm_end(self, response, **kwargs):
        if hasattr(response, "llm_output") and response.llm_output:
            usage = response.llm_output.get("token_usage", {})
            self.total_prompt += usage.get("prompt_tokens", 0)
            self.total_completion += usage.get("completion_tokens", 0)

    def on_tool_start(self, serialized, input_str, **kwargs):
        self.tool_calls += 1

    def print_stats(self):
        cost = (self.total_prompt * 0.14 + self.total_completion * 0.28) / 1_000_000
        print(f"\n===== 会话统计 =====")
        print(f"LLM 调用: {self.llm_calls} 次")
        print(f"工具调用: {self.tool_calls} 次")
        print(f"总 tokens: {self.total_prompt + self.total_completion}")
        print(f"估算成本: ${cost:.6f}")

# ============================================================
# 创建 Agent
# ============================================================
tools = [get_weather, calculator, web_search, save_note, list_notes]
memory = MemorySaver()

agent = create_react_agent(
    model=model,
    tools=tools,
    checkpointer=memory,
)

# ============================================================
# 交互式对话
# ============================================================
monitor = TokenMonitor()
config = {"configurable": {"thread_id": "user-session-1"}, "callbacks": [monitor]}

print("=" * 50)
print("个人 AI 助手")
print("=" * 50)
print("可用功能：天气查询 | 计算器 | 网页搜索 | 笔记管理")
print("输入 Q 退出，/stats 查看统计")
print("=" * 50)

while True:
    user_input = input("\n你：")
    if user_input.upper() == "Q":
        break
    if user_input == "/stats":
        monitor.print_stats()
        continue

    print("\nAI 思考中...")
    response = agent.invoke(
        {"messages": [HumanMessage(user_input)]},
        config=config,
    )
    final_msg = response["messages"][-1]
    print(f"\nAI：{final_msg.content}")

monitor.print_stats()
print("\n再见！")
```

### 验收标准

- [ ] Agent 能自动选择合适的工具（天气、计算器、搜索）
- [ ] 多轮对话中 Agent 记住之前的上下文
- [ ] `/stats` 命令显示 token 消耗统计
- [ ] 连续 3 轮对话不丢失记忆
- [ ] 工具调用输出记录在 TokenMonitor 中

---

## 项目3：全栈知识库应用 (Full-Stack Knowledge Base)

### 需求描述

构建一个完整的企业知识库问答系统，支持多文档管理、追问与澄清、流式输出和 Web 前端。

**核心用户故事**：
1. 管理员上传多份文档（PDF、TXT、Markdown）
2. 用户在 Web 页面提问
3. 系统支持追问："能详细展开第二点吗？"
4. 系统支持澄清："你说的 LangChain 是指框架还是区块链？"
5. 回答以流式方式逐字显示
6. 每次问答显示引用来源

### 技术栈

| 组件 | 技术选型 | 对应章节 |
|------|---------|---------|
| 模型 | `init_chat_model("deepseek-chat")` | 第2章 |
| 文档管理 | PyPDFLoader + TextLoader + DirectoryLoader | 第6章 |
| 向量库 | Chroma (持久化) | 第8章 |
| Agent 流程 | LangGraph 自定义 StateGraph | 第10章 |
| 部署 | FastAPI + LangServe + SSE | 第14章 |
| 前端 | 纯 HTML/JS (fetch + EventSource) | 第14章 |
| 缓存 | InMemoryCache | 第14章 |

### 架构图

```
┌─────────────────────────────────────────────────────────────────┐
│                         前端 (HTML/JS)                          │
│  ┌──────────┐  ┌──────────────┐  ┌────────────────────────────┐ │
│  │ 文档上传  │  │  问答输入框   │  │  流式回答 + 来源展示       │ │
│  └─────┬────┘  └──────┬───────┘  └────────────┬───────────────┘ │
└────────┼──────────────┼───────────────────────┼─────────────────┘
         │              │                       │
         │  POST /upload│  POST /ask            │  SSE /ask/stream
         │              │                       │
┌────────v──────────────v───────────────────────v─────────────────┐
│                     FastAPI + LangServe                         │
│  ┌──────────┐  ┌──────────────┐  ┌────────────────────────────┐ │
│  │ Upload   │  │ /ask/invoke  │  │ /ask/stream (SSE)          │ │
│  │ Handler  │  │ (同步)       │  │ (流式)                     │ │
│  └────┬─────┘  └──────┬───────┘  └────────────┬───────────────┘ │
└───────┼───────────────┼───────────────────────┼─────────────────┘
        │               │                       │
        v               v                       v
┌─────────────────────────────────────────────────────────────────┐
│                  LangGraph 自定义工作流                          │
│                                                                 │
│  load_docs → split → embed → store                              │
│                                                                 │
│  user_question → retrieve → check_clarity                       │
│                      │                                          │
│               ┌──────v──────┐                                    │
│               │ 需要澄清？   │                                    │
│               └──┬──────┬───┘                                    │
│            YES   │      │  NO                                   │
│         生成澄清  │      │  生成回答                             │
│         问题      │      │  (带引用)                             │
└──────────────────┴──────┴──────────────────────────────────────┘
                               │
                    ┌──────────v──────────┐
                    │   Chroma 向量数据库  │
                    │   (持久化存储)       │
                    └─────────────────────┘
```

### 关键代码骨架

#### 后端 (server.py)

```python
# ============================================================
# 项目3：全栈知识库后端
# ============================================================
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from langserve import add_routes
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.embeddings import FakeEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
import os

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

# ============================================================
# 全局状态（生产环境应使用数据库）
# ============================================================
documents_store = []
vectorstore = InMemoryVectorStore(embedding=FakeEmbeddings(size=128))
text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=200)

# ============================================================
# 构建 RAG Chain
# ============================================================
def build_rag_chain():
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    prompt = ChatPromptTemplate.from_messages([
        ("system", """你是知识库问答助手。基于以下上下文回答问题。

上下文：
{context}

要求：
1. 如果上下文不足以回答问题，请如实说明
2. 引用来源时使用 [来源N] 格式
3. 回答简洁准确，不超过300字"""),
        ("human", "{question}"),
    ])

    def format_docs(docs):
        parts = []
        for i, doc in enumerate(docs):
            parts.append(f"[来源{i+1}] {doc.page_content}")
        return "\n\n".join(parts)

    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | model
        | StrOutputParser()
    )

rag_chain = build_rag_chain()

# ============================================================
# FastAPI App
# ============================================================
app = FastAPI(title="知识库问答系统")

# LangServe 自动路由
add_routes(app, rag_chain, path="/ask")

# 上传文档端点
@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """上传文本文件到知识库。"""
    content = await file.read()
    text = content.decode("utf-8", errors="ignore")

    doc = Document(page_content=text, metadata={"source": file.filename})
    documents_store.append(doc)

    chunks = text_splitter.split_documents([doc])
    vectorstore.add_documents(chunks)

    return {
        "status": "ok",
        "filename": file.filename,
        "chunks": len(chunks),
        "total_docs": len(documents_store),
    }

# 流式问答端点
@app.get("/ask/stream")
async def stream_ask(question: str = ""):
    """SSE 流式返回问答结果。"""
    async def generate():
        async for chunk in model.astream(
            [HumanMessage(question)]
        ):
            if chunk.content:
                yield f"data: {chunk.content}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")

# 文档列表
@app.get("/docs")
async def list_documents():
    return {
        "documents": [
            {"name": d.metadata.get("source", "unknown"), "length": len(d.page_content)}
            for d in documents_store
        ]
    }

# ============================================================
# 启动
# ============================================================
print("=" * 50)
print("知识库问答系统")
print("启动: uv run uvicorn server:app --reload")
print("API文档: http://localhost:8000/docs")
print("问答页面: http://localhost:8000/ask/playground/")
print("流式API: GET /ask/stream?question=...")
print("上传API: POST /upload")
print("=" * 50)
```

#### 前端 (static/index.html)

```html
<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>知识库问答</title>
<style>
  body { font-family: -apple-system, sans-serif; max-width: 800px; margin: 40px auto; padding: 0 20px; }
  #chat-box { border: 1px solid #ddd; border-radius: 8px; height: 400px; overflow-y: auto; padding: 16px; margin-bottom: 16px; }
  .msg { margin: 8px 0; padding: 8px 12px; border-radius: 8px; max-width: 80%; }
  .user-msg { background: #e3f2fd; margin-left: auto; }
  .ai-msg { background: #f5f5f5; }
  .source { font-size: 12px; color: #888; margin-top: 4px; }
  #input-area { display: flex; gap: 8px; }
  #input-area input { flex: 1; padding: 10px; border: 1px solid #ddd; border-radius: 6px; }
  #input-area button { padding: 10px 20px; background: #0969da; color: white; border: none; border-radius: 6px; cursor: pointer; }
  #upload-area { margin-bottom: 16px; }
</style>
</head>
<body>

<h1>知识库问答系统</h1>

<div id="upload-area">
  <input type="file" id="file-input" accept=".txt,.md,.pdf">
  <button onclick="uploadFile()">上传到知识库</button>
  <span id="upload-status"></span>
</div>

<div id="chat-box"></div>

<div id="input-area">
  <input id="question-input" placeholder="输入你的问题..." onkeydown="if(event.key==='Enter')ask()">
  <button onclick="ask()">发送</button>
</div>

<script>
const chatBox = document.getElementById('chat-box');

function appendMessage(role, text) {
  const div = document.createElement('div');
  div.className = `msg ${role}-msg`;
  div.textContent = text;
  chatBox.appendChild(div);
  chatBox.scrollTop = chatBox.scrollHeight;
}

async function ask() {
  const input = document.getElementById('question-input');
  const question = input.value.trim();
  if (!question) return;

  appendMessage('user', question);
  input.value = '';

  // 流式读取
  const aiDiv = document.createElement('div');
  aiDiv.className = 'msg ai-msg';
  aiDiv.textContent = '';
  chatBox.appendChild(aiDiv);

  try {
    const response = await fetch(`/ask/stream?question=${encodeURIComponent(question)}`);
    const reader = response.body.getReader();
    const decoder = new TextDecoder();

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      const text = decoder.decode(value, { stream: true });
      const lines = text.split('\n');
      for (const line of lines) {
        if (line.startsWith('data: ')) {
          const data = line.slice(6);
          if (data === '[DONE]') break;
          aiDiv.textContent += data;
          chatBox.scrollTop = chatBox.scrollHeight;
        }
      }
    }
  } catch (e) {
    aiDiv.textContent = '请求失败: ' + e.message;
  }
}

async function uploadFile() {
  const fileInput = document.getElementById('file-input');
  const status = document.getElementById('upload-status');
  if (!fileInput.files.length) return;

  const formData = new FormData();
  formData.append('file', fileInput.files[0]);

  status.textContent = '上传中...';
  const resp = await fetch('/upload', { method: 'POST', body: formData });
  const result = await resp.json();
  status.textContent = `已上传: ${result.filename} (${result.chunks} 片段)`;
}
</script>

</body>
</html>
```

### 验收标准

- [ ] 上传 TXT/MD 文件后能在文档列表中看到
- [ ] 提问"上传的文档主要讲了什么"能返回基于文档的回答
- [ ] 流式 API 逐字输出内容（SSE）
- [ ] 支持追问和上下文记忆
- [ ] `/ask/playground/` 可交互式调试
- [ ] 前端页面可正常问答

---

## 项目扩展方向

完成三个项目后，可以考虑以下进阶方向：

| 方向 | 描述 | 涉及技术 |
|------|------|---------|
| 多模态 | 支持图片、音频输入 | GPT-4V、Whisper |
| 用户认证 | 登录、权限控制 | JWT、OAuth2 |
| 多租户 | 每个用户独立知识库 | 数据库隔离 |
| 评估体系 | 自动评估回答质量 | LangSmith 评估、RAGAS |
| 监控告警 | 异常检测、成本预警 | Prometheus + Grafana |

---

## 总结

```
┌──────────────────────────────────────────────────────────────┐
│                        实战项目全景                           │
├────────────┬────────────────────┬────────────────────────────┤
│ 项目1      │ PDF QA Bot         │ RAG 基础：加载→切片→检索→回答│
│ 难度⭐⭐    │                    │ 涉及：第5、6、8章           │
├────────────┼────────────────────┼────────────────────────────┤
│ 项目2      │ 个人AI助手         │ Agent + Tools + Memory       │
│ 难度⭐⭐⭐  │                    │ 涉及：第9、10、12章          │
├────────────┼────────────────────┼────────────────────────────┤
│ 项目3      │ 全栈知识库         │ LangGraph + FastAPI + 前端   │
│ 难度⭐⭐⭐⭐ │                    │ 涉及：第6、8、9、10、12、14章 │
└────────────┴────────────────────┴────────────────────────────┘
```

**学习建议**：先跑通项目1建立信心，再用项目2理解 Agent 的工作方式，最后用项目3完成一个可展示的完整应用。每个项目都可以独立运行，互不依赖。

---

## 文件索引

| 文件 | 内容 |
|------|------|
| `LangChain-15-实战项目.md` | 本教程（含三个完整项目） |
| `LangChain-15-实战项目.html` | 飞书可复制版本 |

---

> **恭喜完成全部 15 章教程！** 从第一个 `model.invoke("你好")` 到全栈知识库应用，你已经掌握了 LangChain 的核心能力。接下来，去构建你自己的 LLM 应用吧。
