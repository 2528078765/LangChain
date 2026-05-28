---
noteId: "10-agent"
tags: []
---

# LangChain 第10章：Agent 智能体

> 基于 LangChain 1.x+ / Python 3.14。使用 DeepSeek 作为模型提供商。Agent 是 LLM 应用的终极形态——模型不再被动回答，而是主动思考、选工具、执行、反思，循环直至完成任务。

---

## 一、为什么需要 Agent

### 1.1 从工具到 Agent 的飞跃

第9章我们学会了定义工具和 `bind_tools()`。但每次使用工具都是一次性操作——模型返回 `tool_calls`，你手动执行，然后手动把结果塞回去。这就像你给模型一个计算器，但每次都要你按等号。

**Agent 把这个循环自动化了**：

```
┌──────────────────────────────────────────────────────┐
│                   Agent 循环 (ReAct)                  │
│                                                      │
│  [用户提问] → [模型思考] → [决定调工具A] → [执行]    │
│       ↑                                      ↓       │
│       └──── [模型反思] ← [收到结果] ←────────┘       │
│                     ↓                                │
│               [直接回答用户]                          │
└──────────────────────────────────────────────────────┘
```

Agent 本质上是一个 **while 循环**：模型不断决定"下一步做什么"——是再调一个工具，还是直接回答——直到输出最终答案。

### 1.2 Agent 的核心能力

| 能力 | 说明 |
|------|------|
| 自主决策 | 模型自己判断需要什么信息、调什么工具 |
| 多步推理 | 一个任务可能拆成多步：查天气 → 计算温差 → 给建议 |
| 错误恢复 | 工具调用失败后自动重试或换方案 |
| 上下文管理 | 所有中间步骤（思考、工具调用、返回）都在对话历史中 |

**一句话**：Tools 是 Agent 的手，Agent 是操控手的"大脑"。

---

## 二、核心抽象

### 2.1 `create_agent()` -- 现代标准创建方式

LangChain 1.x 统一了 Agent 的创建方式。`create_agent(model, tools, ...)` 是所有 Agent 的标准入口。

**位置**：`langchain.agents`

```python
from langchain.agents import create_agent

agent = create_agent(
    model=model,
    tools=[get_weather, calculate],
    system_prompt="你是一个有用的助手，善于使用工具。",
)
```

这是一个**预配置的 LangGraph 图**——内部封装了 agent_node + tool_node + 条件边。第11章我们会拆开它。

### 2.2 Agent 消息流：AIMessage(tool_calls) + ToolMessage 对

调用 `agent.invoke()` 后，返回的消息列表中包含完整的推理链：

```
HumanMessage("北京和上海哪个热？")
  → AIMessage(tool_calls=[{name: "get_weather", args: {city: "北京"}}])
    → ToolMessage(content="北京：晴 25°C", tool_call_id="...")
  → AIMessage(tool_calls=[{name: "get_weather", args: {city: "上海"}}])
    → ToolMessage(content="上海：多云 28°C", tool_call_id="...")
  → AIMessage(content="上海更热，28°C vs 北京25°C")
```

**关键**：`AIMessage` + `ToolMessage` 是成对出现的——一次思考 → 一次工具执行 → 一次结果返回。

### 2.3 `checkpointer` -- 给 Agent 加记忆

Agent 默认无状态。传入 `checkpointer=MemorySaver()` 后，每次调用的消息历史会自动累积。

### 2.4 `agent.stream()` -- 流式观察 Agent 过程

用 `stream_mode` 控制输出粒度：
- `"values"`：每步输出完整状态（消息列表）
- `"messages"`：逐个消息输出
- `"updates"`：只输出每次状态变化的增量

### 2.5 废弃警告

以下旧 API 已统一为 `create_agent`：
- `AgentExecutor`（旧式 Agent 运行器）
- `create_openai_tools_agent`（OpenAI 专用）
- `create_react_agent`（ReAct 模式专用）
- 旧的 `AgentType` 枚举

---

## 三、动手实验 1：第一个 Agent

**目标**：用 `create_agent` 创建最简单的 Agent，让它自动完成"查天气"任务。

```python
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

print("=" * 50)
print("实验 1：第一个 Agent")
print("=" * 50)

# Step 1：定义工具
@tool
def get_weather(city: str) -> str:
    """查询指定城市的实时天气信息。当用户询问天气、温度时调用此工具。"""
    weather_data = {
        "北京": "晴，25°C，微风",
        "上海": "多云，28°C，东南风3级",
        "深圳": "雷阵雨，30°C，西南风2级",
        "成都": "阴，22°C，无持续风向",
    }
    return weather_data.get(city, f"未找到{city}的天气数据")

# Step 2：创建 Agent
agent = create_agent(
    model=model,
    tools=[get_weather],
    system_prompt="你是一个天气助手。当用户询问天气时，使用 get_weather 工具获取数据。"
)

# Step 3：调用 Agent
print("\n【测试】查询深圳天气")
result = agent.invoke({"messages": [HumanMessage("深圳今天天气怎么样？")]})

# Step 4：观察返回的消息列表
print(f"\n返回了 {len(result['messages'])} 条消息：")
for i, msg in enumerate(result['messages']):
    msg_type = msg.__class__.__name__
    content_preview = ""
    if hasattr(msg, 'content') and msg.content:
        content_preview = str(msg.content)[:60]
    elif hasattr(msg, 'tool_calls') and msg.tool_calls:
        content_preview = f"tool_calls: {[(tc['name'], tc['args']) for tc in msg.tool_calls]}"
    print(f"  [{i}] {msg_type}: {content_preview}")
```

**运行后观察**：
1. `agent.invoke()` 返回的是 `{"messages": [...]}`，包含了完整过程
2. 消息列表中能找到 `AIMessage(tool_calls=...)` 和 `ToolMessage(...)` 对
3. 最后一条消息是 `AIMessage(content=...)`——模型的最终回复
4. Agent 自动完成了"决定调工具 → 执行 → 拿到结果 → 回复"的完整循环
5. 与第9章手动执行工具相比，Agent 不再需要你手动调 `tool.invoke()` 和拼接 `ToolMessage`

---

### 动手练习 1

**任务**：给上面的 Agent 新增一个 `get_time(city: str) -> str` 工具，然后测试"北京现在几点了？"。观察 Agent 是否自动选择了正确的工具。

---

## 四、动手实验 2：多步推理

**目标**：让 Agent 完成一个需要多次工具调用的复杂问题。

```python
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

print("=" * 50)
print("实验 2：多步推理")
print("=" * 50)

# 两个工具
@tool
def get_weather(city: str) -> str:
    """查询指定城市的实时天气。返回温度和天气状况。"""
    data = {"北京": "晴，25°C", "上海": "多云，28°C", "深圳": "雷阵雨，30°C"}
    return data.get(city, f"{city}：暂无数据")

@tool
def calculate(expression: str) -> str:
    """执行数学计算。参数为数学表达式如 '2+3*4'。"""
    try:
        return f"{expression} = {eval(expression)}"
    except:
        return f"无法计算：{expression}"

# 创建 Agent
agent = create_agent(
    model=model,
    tools=[get_weather, calculate],
    system_prompt="你是一个分析助手。先查数据，再计算，最后给出结论。"
)

# 需要多步推理的问题
print("\n【测试】北京和上海哪个更热？温差多少？")
result = agent.invoke({
    "messages": [HumanMessage("北京和上海哪个更热？温差多少度？")]
})

# 打印完整推理链
print(f"\n推理链（共 {len(result['messages'])} 条消息）：")
for i, msg in enumerate(result['messages']):
    msg_type = msg.__class__.__name__
    if hasattr(msg, 'tool_calls') and msg.tool_calls:
        print(f"  [{i}] {msg_type} -> 调用工具: {[(tc['name'], tc['args']) for tc in msg.tool_calls]}")
    elif hasattr(msg, 'content') and msg.content:
        print(f"  [{i}] {msg_type} -> {str(msg.content)[:80]}...")
```

**运行后观察**：
1. Agent 会自动拆解"查两个城市的天气 + 计算温差"
2. 推理链中可能出现两次 `AIMessage(tool_calls=...)` + 两次 `ToolMessage` 对
3. 模型可能先查北京，再查上海；也可能并行查（取决于模型决策）
4. 拿到两个数据后，模型会决定"还需要计算温差"，然后调 `calculate`
5. 最终输出综合结论——这就是多步推理

---

### 动手练习 2

**任务**：新增一个 `get_exchange_rate(from_currency: str, to_currency: str) -> str` 工具（返回模拟汇率）。测试"100美元等于多少人民币？这些人民币能买多少斤苹果（5元/斤）？"——这需要两个工具组合：汇率查询 + 计算器。

---

## 五、动手实验 3：中间步骤可视化

**目标**：遍历 Agent 返回的消息列表，用人类可读的方式展示 Agent 的思考过程。

```python
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

print("=" * 50)
print("实验 3：Agent 思考过程可视化")
print("=" * 50)

@tool
def get_weather(city: str) -> str:
    """查询指定城市的实时天气信息。"""
    data = {"北京": "晴，25°C", "上海": "多云，28°C", "深圳": "雷阵雨，30°C"}
    return data.get(city, f"{city}：暂无数据")

@tool
def calculate(expression: str) -> str:
    """执行数学计算。"""
    try:
        return f"{expression} = {eval(expression)}"
    except:
        return f"无法计算：{expression}"

agent = create_agent(
    model=model,
    tools=[get_weather, calculate],
    system_prompt="你是一个分析助手。"
)

question = "北京和深圳哪个更热？温差多少？"
print(f"\n用户问题：{question}\n")

result = agent.invoke({"messages": [HumanMessage(question)]})

step = 0
for msg in result['messages']:
    if isinstance(msg, HumanMessage):
        continue  # 跳过用户输入

    if hasattr(msg, 'tool_calls') and msg.tool_calls:
        step += 1
        print(f"┌─ 第{step}步：模型思考")
        for tc in msg.tool_calls:
            print(f"│  决定调用：{tc['name']}({tc['args']})")
        print(f"└─ 正在执行工具...")

    elif msg.__class__.__name__ == 'ToolMessage':
        print(f"   >>> 工具返回：{str(msg.content)[:60]}")

    elif hasattr(msg, 'content') and msg.content:
        if step > 0:
            print(f"\n★ 最终回复：{msg.content}")
```

**运行后观察**：
1. Agent 的思考过程清晰可见：思考 → 调工具 → 拿到结果 → 思考 → 调工具 → ...
2. `AIMessage` 可能有两种形态：带 `tool_calls`（决定调工具）和只有 `content`（决定回答）
3. 模型的"思考"就是它决定接下来做什么——这个决策质量决定了 Agent 的能力上限

---

### 动手练习 3

**任务**：改进上面的可视化代码，加入执行计时（记录每步的耗时）和调用计数（每个工具被调了几次）。参考：用 `time.time()` 在工具调用的前后打时间戳。

---

## 六、动手实验 4：带记忆的 Agent

**目标**：使用 `MemorySaver` checkpointer 让 Agent 记住之前的对话。

```python
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from dotenv import load_dotenv
import uuid

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

print("=" * 50)
print("实验 4：带记忆的 Agent")
print("=" * 50)

@tool
def get_weather(city: str) -> str:
    """查询指定城市的实时天气。"""
    data = {"北京": "晴，25°C", "上海": "多云，28°C", "深圳": "雷阵雨，30°C"}
    return data.get(city, f"{city}：暂无数据")

# 创建带记忆的 Agent
checkpointer = MemorySaver()
agent = create_agent(
    model=model,
    tools=[get_weather],
    checkpointer=checkpointer,
    system_prompt="你是一个天气助手，记住用户之前问过的城市。"
)

# 使用固定的 thread_id 来保持会话上下文
thread_id = str(uuid.uuid4())
config = {"configurable": {"thread_id": thread_id}}

print(f"会话 ID: {thread_id[:8]}...\n")

# 第1轮对话
print("【第1轮】用户：北京天气怎么样？")
result = agent.invoke(
    {"messages": [HumanMessage("北京天气怎么样？")]},
    config=config
)
print(f"  AI：{result['messages'][-1].content}")

# 第2轮对话 —— 测试记忆
print("\n【第2轮】用户：我刚才问的是哪个城市？")
result = agent.invoke(
    {"messages": [HumanMessage("我刚才问的是哪个城市？")]},
    config=config
)
print(f"  AI：{result['messages'][-1].content}")

# 第3轮对话 —— 继续利用上下文
print("\n【第3轮】用户：那上海呢？")
result = agent.invoke(
    {"messages": [HumanMessage("那上海呢？")]},
    config=config
)
print(f"  AI：{result['messages'][-1].content}")
```

**运行后观察**：
1. 第2轮 Agent 能记住"北京"——因为 `MemorySaver` 保存了之前的消息历史
2. 第3轮 Agent 理解"那上海呢？"指的是天气——上下文让模型自动补全意图
3. `thread_id` 是会话标识——不同 `thread_id` 的会话互不干扰（就像不同的聊天窗口）
4. 不传 `config` 参数时，每次调用都是独立的新会话（无记忆）

---

### 动手练习 4

**任务**：创建两个独立的会话（不同 `thread_id`），分别在两个会话中问不同的城市。验证两个会话之间不会互相干扰。然后打印每个会话的消息数量。

---

## 七、本章核心概念回顾

```
┌─────────────────────────────────────────────────────────┐
│               create_agent 的内部结构（拆开看）           │
│                                                         │
│   agent_node: 调用 LLM，决定下一步（调工具 or 回答）      │
│        ↓ (如果 AIMessage 有 tool_calls)                  │
│   tool_node: 执行工具，返回 ToolMessage                  │
│        ↓                                                │
│        └→ 回到 agent_node（循环）                        │
│        ↓ (如果 AIMessage 只有 content)                   │
│   END: 输出最终回复                                      │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│                 消息流：Agent 的核心数据结构              │
│                                                         │
│  HumanMessage → AIMessage(tool_calls) → ToolMessage     │
│       ↑                          ↓                      │
│       └────── AIMessage(content) ←┘（循环直到回答）      │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│                  关键概念对照                            │
│  Tools 章节 (Ch9)         Agent 章节 (Ch10)             │
│  手动 bind_tools          create_agent 自动管理          │
│  手动 invoke 工具          Agent 自动执行                │
│  手动拼接 ToolMessage     Agent 自动拼接                 │
│  一次性使用               循环推理直到结束                │
└─────────────────────────────────────────────────────────┘
```

**三个核心洞察**：
1. **Agent 就是自动化的工具循环**——你不再手动做"调工具 → 塞结果"的重复劳动
2. **所有中间步骤都在消息列表中**——这个列表是可追溯、可审计、可调试的
3. **`create_agent` 是预配置的 LangGraph**——第11章我们将拆开它，理解底层机制

---

## 文件索引

| 文件 | 内容 |
|------|------|
| `LangChain-10-Agent智能体.md` | 本教程 |
| `LangChain-10-Agent智能体.html` | 飞书可复制版本 |
| `练习题.ipynb` | 本章练习题（Jupyter Notebook） |
| `练习题.html` | 练习题飞书可复制版本 |

---

> **下一步**：第11章《Agent 高级与 LangGraph 入门》将深入 Agent 内部——拆解 `create_agent` 的底层实现，学会用 StateGraph 手工实现 Agent 循环，理解条件路由、多 Agent 协作和自定义工作流。
