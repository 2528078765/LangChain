---
noteId: "14-deployment-best-practices"
tags: []
---

# LangChain 部署与最佳实践

> 基于 LangChain 1.x+ / Python 3.14。使用 DeepSeek 作为模型提供商，`uv` 作为包管理器。本章聚焦**把 LLM 应用从笔记本搬到生产环境**：LangServe 部署、成本控制、缓存、错误处理、LangSmith 追踪、安全实践。

---

## 一、为什么需要工程化

### 1.1 从 Demo 到 Production 的差距

| 维度 | Demo（笔记本） | Production |
|------|--------------|------------|
| 调用方式 | `python script.py` | REST API / gRPC |
| 错误处理 | 看报错，手动重试 | 自动重试、回退、告警 |
| 成本 | 不关心 | 每次调用都有成本，需要缓存 |
| 可观测性 | `print()` | 日志、Trace、Metrics |
| 安全 | 无 | API Key 管理、输入过滤、权限控制 |
| 扩展性 | 单用户 | 并发请求、速率限制 |

### 1.2 本章路线

```
LangServe 部署 → FastAPI 流式 SSE → 缓存降成本 → 错误处理 → LangSmith 追踪 → 安全检查
```

---

## 二、LangServe：一键部署 Chain 为 REST API

### 2.1 原理

`langserve.add_routes(app, chain)` 自动做三件事：
1. 生成 REST API 端点（`POST /invoke`、`POST /stream` 等）
2. 生成 Swagger 文档
3. 提供 `/playground` 交互式调试页面

### 2.2 最小可运行服务

```python
# server.py
from fastapi import FastAPI
from langserve import add_routes
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

# 定义一个简单的翻译 chain
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是翻译助手，将用户输入翻译为英文。"),
    ("human", "{input}"),
])
chain = prompt | model

app = FastAPI(title="翻译服务")
add_routes(app, chain, path="/translate")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

启动后访问：
- `http://localhost:8000/docs` -- Swagger API 文档
- `http://localhost:8000/translate/playground/` -- 交互式调试页
- `curl -X POST http://localhost:8000/translate/invoke -d '{"input":"你好"}'`

---

## 三、动手实验 1：LangServe 部署 RAG Chain

**目标**：把一个 RAG 问答 chain 部署为 API，在 playground 中调试。

```python
# rag_server.py
from fastapi import FastAPI
from langserve import add_routes
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

# ============================================================
# 模拟知识库（内存向量数据库）
# ============================================================
documents = [
    "LangChain 是一个 LLM 编排框架，支持 Chain、Agent、Retriever。",
    "LangServe 用于将 LangChain chain 部署为 REST API。",
    "LangGraph 用于构建有状态的多步骤 Agent 工作流。",
    "LangSmith 用于调试、追踪和评估 LLM 应用。",
]

from langchain_community.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings

# 如果没有 openai key，可以用简单的 fake embeddings
from langchain_core.embeddings import FakeEmbeddings

vectorstore = InMemoryVectorStore(embedding=FakeEmbeddings(size=128))
from langchain_core.documents import Document
vectorstore.add_documents([Document(page_content=d) for d in documents])
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# ============================================================
# RAG Prompt
# ============================================================
prompt = ChatPromptTemplate.from_messages([
    ("system", """基于以下上下文回答问题。如果上下文中没有相关信息，请如实说不知道。

上下文：
{context}

请用中文简洁回答。"""),
    ("human", "{question}"),
])

# ============================================================
# RAG Chain
# ============================================================
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | model
    | StrOutputParser()
)

# ============================================================
# FastAPI + LangServe
# ============================================================
app = FastAPI(title="LangChain 知识库问答")
add_routes(app, rag_chain, path="/qa")

print("=" * 50)
print("RAG Chain 已部署")
print("启动方式: uv run python rag_server.py")
print("然后访问: http://localhost:8000/qa/playground/")
print("=" * 50)
```

**运行后观察**：
1. 访问 `/qa/playground/` 可以直接在浏览器测试问答
2. Swagger 文档自动生成了 `/qa/invoke`、`/qa/stream`、`/qa/batch` 等多个端点
3. LangServe 自动处理了请求序列化和响应格式化

---

## 四、动手实验 2：FastAPI SSE 流式 API

**目标**：用 FastAPI 的 `StreamingResponse` + LangChain 的 `.astream()` 实现 SSE 流式端点。

```python
# stream_server.py
import asyncio
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

app = FastAPI(title="流式对话服务")

@app.get("/chat/stream")
async def chat_stream(query: str = "你好"):
    """SSE 流式返回模型回复。"""

    async def event_generator():
        """异步生成器，逐 token 产出 SSE 事件。"""
        async for chunk in model.astream([HumanMessage(query)]):
            if chunk.content:
                # SSE 格式：data: <内容>\n\n
                yield f"data: {chunk.content}\n\n"
                await asyncio.sleep(0)  # 让出控制权，避免阻塞
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # 禁用 nginx 缓冲
        },
    )

print("=" * 50)
print("流式服务已部署")
print("测试: curl -N 'http://localhost:8000/chat/stream?query=用50字介绍AI'")
print("=" * 50)
```

---

## 五、动手实验 3：缓存策略 -- 降本增效

**目标**：对比有缓存和无缓存的耗时和成本差异。

```python
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langchain_core.caches import InMemoryCache
from langchain_core.globals import set_llm_cache
from dotenv import load_dotenv
import time

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

print("=" * 50)
print("实验 3：缓存对比")
print("=" * 50)

question = "请用 50 个字介绍人工智能。"

# ============================================================
# 无缓存 — 第一次
# ============================================================
print("\n--- 无缓存 ---")
start = time.time()
resp1 = model.invoke([HumanMessage(question)])
elapsed1 = time.time() - start
print(f"第1次调用: {elapsed1:.2f}s")
print(f"回复: {resp1.content[:60]}...")

# ============================================================
# 启用缓存
# ============================================================
set_llm_cache(InMemoryCache())
print("\n--- 启用 InMemoryCache ---")

# 第2次调用 — 缓存未命中，正常调用
start = time.time()
resp2 = model.invoke([HumanMessage(question)])
elapsed2 = time.time() - start
print(f"第2次调用(首次，缓存未命中): {elapsed2:.2f}s — 正常 API 调用")

# 第3次调用 — 缓存命中，几乎瞬间返回
start = time.time()
resp3 = model.invoke([HumanMessage(question)])
elapsed3 = time.time() - start
print(f"第3次调用(缓存命中): {elapsed3:.4f}s — 几乎瞬间")

# 第4次调用 — 再次缓存命中
start = time.time()
resp4 = model.invoke([HumanMessage(question)])
elapsed4 = time.time() - start
print(f"第4次调用(缓存命中): {elapsed4:.4f}s — 几乎瞬间")

# ============================================================
# 换一个问题 — 缓存未命中
# ============================================================
different_question = "请用 50 个字介绍机器学习。"
start = time.time()
resp5 = model.invoke([HumanMessage(different_question)])
elapsed5 = time.time() - start
print(f"\n不同问题(缓存未命中): {elapsed5:.2f}s — 正常 API 调用")

print(f"\n结论：相同问题缓存命中后速度提升 100-1000 倍，且无 API 费用。")
```

**运行后观察**：
1. 无缓存时每次调用耗时 2-3 秒
2. 缓存命中后耗时 < 0.01 秒（可能 < 0.001 秒）
3. 缓存 key 由 prompt 内容决定 -- 不同问题不会命中缓存
4. `InMemoryCache` 适合开发环境；生产环境用 `RedisCache`（`langchain_community.caches.RedisCache`）

---

## 六、动手实验 4：错误处理 -- 重试与回退

**目标**：使用 `.with_retry()` 和 `.with_fallbacks()` 处理 API 故障。

```python
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
import time

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

# ============================================================
# 1. with_retry — 失败后自动重试
# ============================================================
from langchain_core.runnables import RunnableLambda

# 模拟一个偶尔失败的函数
call_count = {"count": 0}

def sometimes_fail(msg):
    call_count["count"] += 1
    if call_count["count"] <= 2:
        raise RuntimeError(f"模拟故障 (第{call_count['count']}次)")
    return f"成功！第{call_count['count']}次调用"

unreliable_chain = RunnableLambda(sometimes_fail)

# 添加重试：最多重试 3 次，间隔 1 秒
reliable_chain = unreliable_chain.with_retry(
    stop_after_attempt=3,  # 最多尝试 3 次
    wait_exponential_multiplier=1,  # 等待时间指数增长
)

print("=" * 50)
print("实验 4a：with_retry — 自动重试")
print("=" * 50)

try:
    result = reliable_chain.invoke("test")
    print(f"结果: {result}")
except Exception as e:
    print(f"最终失败: {e}")

# ============================================================
# 2. with_fallbacks — 主模型失败后切备用模型
# ============================================================
print("\n" + "=" * 50)
print("实验 4b：with_fallbacks — 模型回退")
print("=" * 50)

# 模拟一个"慢"模型和一个"快"模型
def slow_model(msg):
    time.sleep(2)
    return "slow model: " + str(msg)

def fast_model(msg):
    return "fast model: " + str(msg)

primary = RunnableLambda(slow_model)
fallback = RunnableLambda(fast_model)

chain_with_fallback = primary.with_fallbacks([fallback])

start = time.time()
# 注意：fallback 在当前版本的行为是主失败后才启用
# 对于超时场景，需要结合 timeout 参数
result = chain_with_fallback.invoke("test")
elapsed = time.time() - start
print(f"耗时: {elapsed:.2f}s")
print(f"结果: {result}")

print(f"\n总结：with_retry 处理临时故障，with_fallbacks 处理模型不可用。")
```

---

## 七、LangSmith 追踪与安全实践

### 7.1 LangSmith 配置

```bash
# .env 添加以下内容
LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
LANGCHAIN_API_KEY=lsv2_pt_xxxxxxxxxxxxxxxx
LANGCHAIN_PROJECT=my-project
```

配置后，每次 `model.invoke()` 或 `chain.invoke()` 会自动上报 Trace 到 LangSmith。

**LangSmith 能做什么**：
- **Trace 追踪**：查看每次 LLM 调用的 prompt、response、token 用量、耗时
- **数据集管理**：创建测试数据集，批量评估模型表现
- **A/B 实验**：对比不同 prompt 或模型的输出质量

### 7.2 安全检查清单

| 检查项 | 实现方式 |
|--------|---------|
| API Key 安全 | `.env` 文件 + `.gitignore`，前端不暴露 |
| 输入过滤 | 对用户输入做敏感词过滤和长度限制 |
| 输出审查 | AI 回复做内容安全检测（敏感话题、PII 泄露） |
| Tool 权限 | Tool 描述限制可操作范围，不暴露数据库写权限 |
| 速率限制 | FastAPI middleware + `slowapi` 做 IP 级别限流 |
| 日志脱敏 | 日志中过滤 API Key、用户手机号等敏感信息 |

### 7.3 速率限制示例

```python
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

@app.get("/chat/limited")
@limiter.limit("5/minute")  # 每分钟最多 5 次
async def chat_limited(query: str = "你好"):
    ...
```

---

## 动手练习

**练习 1**：把第 13 章的"情感分析"结构化输出 chain 用 LangServe 部署为 API，通过 `/playground` 测试。

**练习 2**：给流式 SSE 端点添加简单的速率限制（5 次/分钟），用两个终端同时测试限流效果。

**练习 3**：设计一个 `CostTracker` 回调，记录每天的 LLM API 调用次数和总费用，超过预算（如 $5/天）时打印告警。

---

## 总结

```
┌──────────────────────────────────────────────────────────────┐
│                    部署与最佳实践全景图                       │
├───────────────┬──────────────────────────────────────────────┤
│ LangServe     │ 一键部署 Chain 为 REST API + playground       │
│ FastAPI SSE   │ StreamingResponse + .astream() = 流式 API     │
│ 缓存          │ InMemoryCache(开发) / RedisCache(生产)        │
│ 错误处理      │ .with_retry() + .with_fallbacks() + try/except│
│ LangSmith     │ Trace 追踪 + 数据集管理 + A/B 实验            │
│ 安全          │ Key 管理 + 输入过滤 + 速率限制 + 日志脱敏     │
│ Docker        │ 多阶段构建 + 健康检查 + 环境变量注入          │
└───────────────┴──────────────────────────────────────────────┘
```

**核心口诀**：
- 部署用 LangServe -- `add_routes(app, chain)` 一行搞定
- 流式用 SSE -- `.astream()` + `StreamingResponse`
- 省成本用缓存 -- 相同输入不重复调 API
- 稳服务用重试 -- `.with_retry()` + `.with_fallbacks()`
- 看问题用 Trace -- LangSmith 追踪每次调用

---

## 文件索引

| 文件 | 内容 |
|------|------|
| `LangChain-14-部署与最佳实践.md` | 本教程 |
| `LangChain-14-部署与最佳实践.html` | 飞书可复制版本 |
| `练习题.ipynb` | 本章练习题（Jupyter Notebook） |
| `练习题.html` | 练习题飞书可复制版本 |

---

> **下一步**：第15章《实战项目》将串联前 14 章的所有知识，完成三个完整的 LLM 项目 -- 文档问答机器人、个人 AI 助手、全栈知识库应用。
