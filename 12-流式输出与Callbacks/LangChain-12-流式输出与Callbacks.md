---
noteId: "12-streaming-callbacks"
tags: []
---

# LangChain 流式输出与 Callbacks

> 基于 LangChain 1.x+ / Python 3.14。使用 DeepSeek 作为模型提供商，`uv` 作为包管理器。本章聚焦两个关联主题：**流式输出**（让用户体验"打字机"效果）和 **Callbacks**（在 LLM 调用的关键节点插入自定义逻辑）。

---

## 一、为什么需要流式输出

### 1.1 同步调用 vs 流式调用

先看两种调用方式的区别：

| 维度 | `model.invoke()` | `model.stream()` |
|------|-----------------|------------------|
| 返回时机 | 等模型生成完**全部 token** | 每生成一个 token 就 yield |
| 用户感知 | 长时间空白，然后一次性出现 | "打字机"效果，逐字展示 |
| 内存开销 | 需要缓存完整回复 | 逐 chunk 处理，内存友好 |
| 适用场景 | 批量处理、离线分析 | 聊天 UI、实时交互 |

**一句话**：`invoke()` 等结果，`stream()` 追过程。

### 1.2 流式输出的本质

```
model.stream("你好") 
  → yield chunk1: AIMessageChunk(content="你")
  → yield chunk2: AIMessageChunk(content="好")
  → yield chunk3: AIMessageChunk(content="，")
  → yield chunk4: AIMessageChunk(content="有")
  ... (每个 chunk 携带增量 token)
  → yield chunkN: AIMessageChunk(content="")  # 空内容表示结束
```

每个 chunk 是 `AIMessageChunk` 对象，通过 `.content` 拿到当前这个 token。

---

## 二、核心 API

### 2.1 `.stream()` -- 同步流式

```python
# 返回一个迭代器，每次 yield 一个 AIMessageChunk
for chunk in model.stream(messages):
    print(chunk.content, end="", flush=True)
```

### 2.2 `.astream()` -- 异步流式

```python
# 返回一个异步迭代器，适合 FastAPI SSE 场景
async for chunk in model.astream(messages):
    yield chunk.content
```

### 2.3 `stream_mode` -- 控制粒度

用于 Agent/Chain 的流式，决定每次 yield 什么级别的数据：

| stream_mode | 每次 yield 的内容 | 典型用途 |
|-------------|------------------|---------|
| `"values"` | 当前完整状态（所有消息） | 获取最新的完整消息列表 |
| `"messages"` | 新产生的消息（含 tool_calls） | 流式渲染 Agent 的思考和输出 |
| `"updates"` | 本次更新的数据（仅增量） | 最小粒度，只看变化 |
| `"events"` | 事件对象（最细粒度） | 调试和监控 |
| `"custom"` | 用户自定义 yield | 灵活的数据出口 |

### 2.4 `.astream_events()` -- 最细粒度

不限于模型输出，而是捕获整个链的**所有内部事件**（LLM 调用开始/结束、工具执行开始/结束等）。

---

## 三、动手实验 1：Token 级流式 -- 打字机效果

**目标**：体验 `.stream()` 逐 token 输出的效果，理解 chunk 结构。

```python
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv
import time

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

print("=" * 50)
print("实验 1：流式输出 — 打字机效果")
print("=" * 50)

messages = [
    SystemMessage("你是一个有文采的助手。"),
    HumanMessage("请用三句话介绍杭州西湖。"),
]

# 同步非流式（invoke）对照
print("\n【invoke 方式 — 等全部生成完才输出】")
start = time.time()
response = model.invoke(messages)
elapsed = time.time() - start
print(response.content)
print(f"  （耗时 {elapsed:.2f}s，一次性返回）\n")

# 输入回车后开始流式演示
input("按 Enter 开始流式输出...")

# 流式调用
print("\n【stream 方式 — 逐 token 输出】")
print("-" * 40)
start = time.time()
first_token_time = None
token_count = 0

for chunk in model.stream(messages):
    if chunk.content:  # 有些 chunk 可能 content 为空
        if first_token_time is None:
            first_token_time = time.time() - start
            print(f"\n[首token延迟: {first_token_time:.3f}s]")
        print(chunk.content, end="", flush=True)
        token_count += 1

total_time = time.time() - start
print(f"\n  （总耗时 {total_time:.2f}s，首token延迟 {first_token_time:.3f}s，共 {token_count} 个chunk）")
```

**运行后观察**：
1. `invoke()` 等待约 2-3 秒后一次性输出全部内容
2. `stream()` 几乎立即输出第一个 token（首 token 延迟 < 1s），然后逐字打印
3. 每个 chunk 的 `.content` 通常是一个 token（可能是一个字、一个词或标点）
4. 用户感知差异巨大 -- 流式比非流式"快"得多（尽管总耗时类似）

---

## 四、动手实验 2：stream_mode 对比

**目标**：用同一个 Agent chain，对比 `"values"` / `"updates"` / `"messages"` 三种 stream_mode 的输出差异。

```python
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.tools import tool
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

# 定义一个简单工具
@tool
def get_weather(city: str) -> str:
    """查询指定城市的天气。"""
    weather_data = {
        "北京": "晴，25°C，微风",
        "上海": "多云，28°C，东南风3级",
        "杭州": "阵雨，22°C，东北风2级",
    }
    return weather_data.get(city, f"未找到 {city} 的天气信息")

# 创建 Agent
from langgraph.prebuilt import create_react_agent
agent = create_react_agent(model, [get_weather])

print("=" * 50)
print("实验 2：stream_mode 对比")
print("=" * 50)

def demo_stream_mode(mode_name, stream_mode):
    """演示一种 stream_mode 的输出"""
    print(f"\n{'=' * 40}")
    print(f"  stream_mode = '{mode_name}'")
    print("=" * 40)

    events = []
    for event in agent.stream(
        {"messages": [HumanMessage("杭州和北京今天天气如何？")]},
        stream_mode=stream_mode,
    ):
        events.append(event)
        # 只打印事件类型，避免输出太长
        if isinstance(event, dict):
            keys = list(event.keys())
            print(f"  event keys: {keys}")
        elif hasattr(event, "__class__"):
            print(f"  event type: {event.__class__.__name__}")

    print(f"\n  共 {len(events)} 个事件")

# 运行三种模式对比
demo_stream_mode("values", "values")
demo_stream_mode("updates", "updates")
demo_stream_mode("messages", "messages")
```

**运行后观察**：
1. `"values"` 模式 -- 每个事件携带**当前完整对话状态**，key 为 `"messages"`，包含所有消息
2. `"updates"` 模式 -- 每个事件仅包含**本次新增**的数据，粒度更细
3. `"messages"` 模式 -- LLM 吐 token 时逐消息推送，适合做打字机 UI

---

## 五、动手实验 3：BaseCallbackHandler -- 自定义回调

**目标**：继承 `BaseCallbackHandler`，实现一个 `TokenCounter` 回调来统计 token 消耗。

```python
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.tools import tool
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

# ============================================================
# 自定义回调处理器：Token 计数器 + 耗时统计
# ============================================================
class MonitorCallback(BaseCallbackHandler):
    """监控每次 LLM 调用的 token 消耗和耗时。"""

    def __init__(self):
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_tokens = 0
        self.llm_call_count = 0
        self.tool_call_count = 0
        self.chain_call_count = 0

    def on_llm_start(self, serialized, prompts, **kwargs):
        self.llm_call_count += 1
        print(f"\n  [LLM Start] 第 {self.llm_call_count} 次 LLM 调用")
        # prompts 是本次发往 LLM 的消息列表
        if prompts:
            first_msg = str(prompts[0])[:80]
            print(f"    首条消息预览: {first_msg}...")

    def on_llm_end(self, response, **kwargs):
        if hasattr(response, "llm_output") and response.llm_output:
            usage = response.llm_output.get("token_usage", {})
            prompt_tokens = usage.get("prompt_tokens", 0)
            completion_tokens = usage.get("completion_tokens", 0)
            total = usage.get("total_tokens", 0)

            self.total_prompt_tokens += prompt_tokens
            self.total_completion_tokens += completion_tokens
            self.total_tokens += total

            print(f"  [LLM End]   Prompt: {prompt_tokens} | Completion: {completion_tokens} | Total: {total}")

    def on_llm_error(self, error, **kwargs):
        print(f"  [LLM Error] {error}")

    def on_tool_start(self, serialized, input_str, **kwargs):
        self.tool_call_count += 1
        tool_name = serialized.get("name", "unknown")
        print(f"  [Tool Start] 工具 '{tool_name}' 被调用，输入: {input_str}")

    def on_tool_end(self, output, **kwargs):
        print(f"  [Tool End]   返回: {str(output)[:80]}")

    def on_chain_start(self, serialized, inputs, **kwargs):
        self.chain_call_count += 1
        chain_name = serialized.get("name", "unknown") if serialized else "unknown"
        print(f"  [Chain Start] '{chain_name}'")

    def print_summary(self):
        print("\n" + "=" * 50)
        print("监控总结")
        print("=" * 50)
        print(f"  LLM 调用次数:   {self.llm_call_count}")
        print(f"  工具调用次数:   {self.tool_call_count}")
        print(f"  Chain 调用次数: {self.chain_call_count}")
        print(f"  Prompt tokens:  {self.total_prompt_tokens}")
        print(f"  Completion:     {self.total_completion_tokens}")
        print(f"  总 tokens:      {self.total_tokens}")
        # 粗略成本估算（DeepSeek 价格参考）
        cost = (self.total_prompt_tokens * 0.14 + self.total_completion_tokens * 0.28) / 1_000_000
        print(f"  估算成本:       ${cost:.6f}")

# ============================================================
# 定义工具
# ============================================================
@tool
def search_knowledge(query: str) -> str:
    """搜索知识库获取信息。"""
    db = {
        "LangChain": "LangChain 是一个用于构建 LLM 应用的编排框架，支持 chain、agent、retriever 等核心抽象。",
        "DeepSeek": "DeepSeek 是深度求索公司开发的大语言模型，具有优秀的代码能力和多语言支持。",
        "Python": "Python 是一种高级编程语言，以其简洁语法和丰富的生态著称。",
    }
    return db.get(query, f"未找到关于 '{query}' 的信息")

@tool
def calculator(expression: str) -> str:
    """计算数学表达式，支持加减乘除和括号。"""
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return f"计算结果: {expression} = {result}"
    except Exception as e:
        return f"计算错误: {e}"

# ============================================================
# 使用回调运行 Agent
# ============================================================
from langgraph.prebuilt import create_react_agent

print("=" * 50)
print("实验 3：自定义 Callback — 监控 Agent 全过程")
print("=" * 50)

monitor = MonitorCallback()
agent = create_react_agent(model, [search_knowledge, calculator])

# 传递 config 启用回调
response = agent.invoke(
    {"messages": [HumanMessage("请用 search_knowledge 工具查一下 LangChain 是什么，然后用 calculator 计算 256 * 128")]},
    config={"callbacks": [monitor]},
)

# 打印最终回复
final_msg = response["messages"][-1]
print(f"\n{'=' * 50}")
print(f"最终回复: {final_msg.content[:150]}...")

# 打印监控总结
monitor.print_summary()
```

**运行后观察**：
1. 每个关键事件都有日志输出 -- `on_llm_start` / `on_llm_end` / `on_tool_start` / `on_tool_end`
2. LLM 被多次调用（至少一次纯回复 + 中间决策用）
3. 工具调用前后有明确标记
4. 监控总结能看到精确的 token 消耗和估算成本

---

## 六、动手实验 4：astream_events() -- 全事件流监控

**目标**：使用 `.astream_events()` 捕获 Agent 的**所有内部事件**，用于调试面板或实时日志。

```python
import asyncio
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

@tool
def get_time(location: str) -> str:
    """获取指定地点的当前时间（模拟）。"""
    return f"{location} 当前时间: 2025-01-15 14:30:00"

from langgraph.prebuilt import create_react_agent
agent = create_react_agent(model, [get_time])

# ============================================================
# 异步函数：监听所有事件
# ============================================================
async def monitor_agent():
    print("=" * 50)
    print("实验 4：astream_events() — 全事件流监控")
    print("=" * 50)

    # 事件类型统计
    event_types = {}

    async for event in agent.astream_events(
        {"messages": [HumanMessage("请查一下北京现在几点了")]},
        version="v2",
    ):
        event_name = event.get("event", event.get("name", "unknown"))
        event_types[event_name] = event_types.get(event_name, 0) + 1

        # 只打印关键事件
        if event_name in ("on_chat_model_start", "on_chat_model_stream", "on_chat_model_end",
                          "on_tool_start", "on_tool_end"):
            print(f"  [{event_name}]")
            # 流式事件打印 token
            if event_name == "on_chat_model_stream":
                chunk = event.get("data", {}).get("chunk", None)
                if chunk and chunk.content:
                    print(f"    chunk: {chunk.content}")

    print("\n" + "=" * 50)
    print("事件统计")
    print("=" * 50)
    for evt, count in sorted(event_types.items()):
        print(f"  {evt}: {count} 次")

asyncio.run(monitor_agent())
```

**运行后观察**：
1. `astream_events()` 可以捕获 chain_start、chain_end、llm_start、llm_stream、llm_end、tool_start、tool_end 等十几种事件
2. `on_chat_model_stream` 事件逐个携带 token -- 这是流式 UI 的最佳数据源
3. 可以看到 Agent 内部"思考→调工具→再思考→回复"的完整链条

---

## 七、get_openai_callback() -- Token 监控上下文管理器

对于不需要自定义精确回调、只想快速获取 token 消耗的场景，LangChain 提供了更简洁的方式：

```python
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langchain_community.callbacks import get_openai_callback
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

print("=" * 50)
print("get_openai_callback() — 简易 Token 监控")
print("=" * 50)

# 不需要回调也能统计 token
with get_openai_callback() as cb:
    response = model.invoke([HumanMessage("请用 100 字介绍人工智能的发展历史。")])
    print(f"回复: {response.content[:80]}...")
    print(f"\ntoken 统计:")
    print(f"  总 tokens: {cb.total_tokens}")
    print(f"  总花费: ${cb.total_cost:.6f}")
    print(f"  成功请求: {cb.successful_requests}")

# 注意：get_openai_callback 对 DeepSeek 兼容性有限，
# 建议在生产环境使用自定义 BaseCallbackHandler
```

---

## 动手练习

**练习 1**：修改实验 1 的流式代码，在打字机输出的同时，显示一个实时计数器 `[已输出 X 个 chunk]`，在每打印完 10 个 chunk 时把计数器更新到行首。

**练习 2**：给 `MonitorCallback` 添加一个新方法 `on_tool_error()`，当工具执行出错时打印红色警告（使用 ANSI 转义码 `\033[91m...\033[0m`）。

**练习 3**：结合 `.stream()` 和 `StreamingResponse`，写一个最简单的 FastAPI 端点 `/chat`，用 SSE 流式返回模型回复（需要安装 `fastapi` 和 `uvicorn`）。

---

## 总结

```
┌─────────────────────────────────────────────────────────────┐
│                      流式输出 vs 回调                        │
├──────────────────────┬──────────────────────────────────────┤
│ .stream()            │ 逐 token 输出，打字机效果              │
│ .astream()           │ 异步流式，适合 FastAPI SSE             │
│ stream_mode          │ 控制粒度: values/updates/messages      │
│ .astream_events()   │ 最细粒度，捕获所有内部事件             │
│ BaseCallbackHandler  │ 自定义回调基类，hook 关键节点          │
│ get_openai_callback()│ 快速 token 统计（开发调试用）          │
└──────────────────────┴──────────────────────────────────────┘
```

**核心口诀**：
- 用户要打字机 → `.stream()` / `.astream()`
- 调试要监控 → `.stream(stream_mode="events")` / `.astream_events()`
- 统计要回调 → `BaseCallbackHandler`
- 部署要 SSE → `.astream()` + `StreamingResponse`

---

## 文件索引

| 文件 | 内容 |
|------|------|
| `LangChain-12-流式输出与Callbacks.md` | 本教程 |
| `LangChain-12-流式输出与Callbacks.html` | 飞书可复制版本 |
| `练习题.ipynb` | 本章练习题（Jupyter Notebook） |
| `练习题.html` | 练习题飞书可复制版本 |

---

> **下一步**：第13章《结构化输出》将深入 `with_structured_output()`、`PydanticOutputParser` 等技术，让模型返回**可编程处理的 JSON 对象**，而非自由文本。
