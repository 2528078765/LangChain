---
noteId: "11-langgraph"
tags: []
---

# LangChain 第11章：Agent 高级与 LangGraph 入门

> 基于 LangChain 1.x+ / Python 3.14。使用 DeepSeek 作为模型提供商。本章拆解 `create_agent` 的底层——LangGraph 的 StateGraph，让你从"会用 Agent"升级到"能自定义 Agent 流程"。掌握后可以构建任意复杂的多步骤 LLM 工作流。

---

## 一、为什么需要 LangGraph

### 1.1 `create_agent` 的局限

第10章的 `create_agent` 很好用，但它的流程是固定的：观察 -> 思考 -> 行动 -> 观察 -> ... -> 回答。如果你想：

| 需求 | create_agent 能做到吗？ |
|------|------------------------|
| 调工具前先做摘要（节省 token） | 不行 |
| 工具返回后插入人工审核节点 | 不行 |
| 根据用户意图路由到不同处理链 | 不行 |
| 多个 Agent 之间互相委托任务 | 不行 |
| 循环次数限制、超时控制 | 不行 |

**LangGraph 就是解决这些问题的工作流引擎**。它是 LangChain 生态中专门处理"有状态、多步骤、条件分支"场景的组件。

### 1.2 LangGraph 的核心思想：图（Graph）

LangGraph 把 Agent 建模为一个**有向图**：

```
      [Start]
         |
      [Agent Node]  ← 调用 LLM，决定下一步
       /       \
 tool_calls?   no tool_calls?
     /             \
[Tool Node]    [END] → 输出最终回复
     \             
      └→ 回到 [Agent Node]
```

图的本质是三个元素：**State（状态）、Node（节点）、Edge（边）**。

---

## 二、核心抽象：StateGraph

### 2.1 State -- 图的状态

State 是图中所有节点共享的数据结构。用 `TypedDict` 或 Pydantic `BaseModel` 定义。图中的节点读取 State，返回部分 State 更新。

```python
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]  # add_messages 是 reducer
```

**`add_messages`** 是一个特殊的 reducer——当节点返回新消息时，它自动**追加**而非覆盖。这就是为什么消息历史会持续增长。

### 2.2 Node -- 图的节点

节点是一个普通的 Python 函数，接收 State，返回部分 State 更新：

```python
def my_node(state: AgentState) -> dict:
    # 读取 state，做计算
    return {"messages": [AIMessage("节点执行完毕")]}
```

### 2.3 Edge -- 图的边

- **普通边**：A -> B，无条件跳转。`graph.add_edge("node_a", "node_b")`
- **条件边**：A -> B 或 A -> C，根据 State 决定。`graph.add_conditional_edges("node_a", router_func, {...})`

### 2.4 compile() -- 编译图

```python
graph = builder.compile(checkpointer=MemorySaver())
```

编译后才可以用 `graph.invoke()`、`graph.stream()` 运行。

### 2.5 关键洞察

**`create_agent` 就是一个预配置的 LangGraph 图，包含 agent_node + tool_node + 条件边**。拆开它就是：

```
agent_node: 调 LLM (model 绑定了 tools)
  -> 条件边：如果 AIMessage 有 tool_calls → tool_node
  -> 条件边：如果 AIMessage 没有 tool_calls → END
tool_node: 执行工具，返回 ToolMessage
  -> 普通边 → agent_node (循环)
```

---

## 三、动手实验 1：第一个 StateGraph -- A -> B -> END

**目标**：创建最简单的两个节点的图，理解 StateGraph 的构建步骤。

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

print("=" * 50)
print("实验 1：第一个 StateGraph -- A->B->END")
print("=" * 50)

# Step 1：定义 State
class MyState(TypedDict):
    counter: int
    log: list

# Step 2：定义节点函数
def node_a(state: MyState) -> dict:
    """节点 A：计数器 +1，记录日志"""
    new_counter = state.get("counter", 0) + 1
    print(f"  [节点A] counter: {state.get('counter', 0)} -> {new_counter}")
    return {
        "counter": new_counter,
        "log": state.get("log", []) + ["A 执行了"]
    }

def node_b(state: MyState) -> dict:
    """节点 B：计数器 x2，记录日志"""
    new_counter = state["counter"] * 2
    print(f"  [节点B] counter: {state['counter']} -> {new_counter}")
    return {
        "counter": new_counter,
        "log": state["log"] + ["B 执行了"]
    }

# Step 3：构建图
builder = StateGraph(MyState)

builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)

builder.add_edge(START, "node_a")     # START -> A
builder.add_edge("node_a", "node_b")  # A -> B
builder.add_edge("node_b", END)       # B -> END

graph = builder.compile()

# Step 4：运行图
print("\n运行图...")
result = graph.invoke({"counter": 0, "log": []})

print(f"\n最终状态:")
print(f"  counter: {result['counter']}")
print(f"  log: {result['log']}")
```

**运行后观察**：
1. 构建步骤：定 State -> 写节点函数 -> add_node -> add_edge -> compile -> invoke
2. 节点函数接收 State，返回 dict（部分更新），LangGraph 自动合并
3. 执行顺序严格按照边定义的顺序：START -> A -> B -> END
4. `result` 是累积后的完整 State

---

### 动手练习 1

**任务**：创建 3 个节点的图：`multiply_by_3` -> `add_10` -> `subtract_5`。初始 counter=4，观察每一步的计算结果。

---

## 四、动手实验 2：条件边 -- 按意图路由

**目标**：实现一个"意图路由器"——如果用户想查知识库就路由到 RAG 节点，如果是闲聊就路由到直接回复节点。

```python
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

print("=" * 50)
print("实验 2：条件边 -- 按意图路由")
print("=" * 50)

# Step 1：定义 State（使用 add_messages reducer）
class RouterState(TypedDict):
    messages: Annotated[list, add_messages]

# Step 2：定义节点
def classifier_node(state: RouterState) -> dict:
    """分类器节点：分析用户意图，返回分类结果"""
    last_msg = state["messages"][-1]
    prompt = f"""分析以下用户消息的意图，只回答一个词：
- 如果用户询问技术问题、知识、文档、教程 -> 回答 "knowledge"
- 如果用户闲聊、打招呼、问你是谁 -> 回答 "chat"

用户消息：{last_msg.content}

意图（knowledge 或 chat）："""

    response = model.invoke([HumanMessage(prompt)])
    intent = response.content.strip().lower()
    print(f"  [分类器] 意图: {intent}")
    return {"messages": [AIMessage(f"[意图分类: {intent}]")]}

def knowledge_node(state: RouterState) -> dict:
    """知识库节点：模拟搜索知识库"""
    user_msg = state["messages"][0].content
    # 模拟知识库检索
    kb = {
        "python": "Python 3.14 于 2025 年发布，引入了模式匹配增强。",
        "langchain": "LangChain 1.x 使用 create_agent 创建 Agent。",
        "langgraph": "LangGraph 是 LangChain 的工作流引擎，基于 StateGraph。",
    }
    for key, val in kb.items():
        if key in user_msg.lower():
            return {"messages": [AIMessage(f"[知识库] {val}")]}
    return {"messages": [AIMessage("[知识库] 未找到相关信息。")]}

def chat_node(state: RouterState) -> dict:
    """闲聊节点：直接调用 LLM 回复"""
    response = model.invoke(state["messages"])
    return {"messages": [response]}

# Step 3：条件路由函数
def route_by_intent(state: RouterState) -> str:
    """根据分类结果决定路由"""
    last_ai = state["messages"][-1]
    if "knowledge" in last_ai.content.lower():
        print("  [路由] -> 知识库")
        return "knowledge"
    else:
        print("  [路由] -> 闲聊")
        return "chat"

# Step 4：构建图
builder = StateGraph(RouterState)

builder.add_node("classifier", classifier_node)
builder.add_node("knowledge", knowledge_node)
builder.add_node("chat", chat_node)

builder.add_edge(START, "classifier")

# 条件边：classifier -> knowledge 或 chat
builder.add_conditional_edges(
    "classifier",
    route_by_intent,
    {"knowledge": "knowledge", "chat": "chat"}
)

builder.add_edge("knowledge", END)
builder.add_edge("chat", END)

graph = builder.compile()

# Step 5：测试
print("\n【测试 1】知识查询")
result = graph.invoke({"messages": [HumanMessage("Python 有什么新特性？")]})
print(f"  最终回复: {result['messages'][-1].content[:80]}")

print("\n【测试 2】闲聊")
result = graph.invoke({"messages": [HumanMessage("你好，你是谁？")]})
print(f"  最终回复: {result['messages'][-1].content[:80]}")
```

**运行后观察**：
1. `add_conditional_edges` 的第三个参数是一个字典，将路由函数的返回值映射到目标节点
2. 路由函数 `route_by_intent` 接收 State，返回字符串 key
3. 两次测试走了不同的路径——证明条件路由生效
4. 这是 RAG、多 Agent、人工审批的基础模式

---

### 动手练习 2

**任务**：增加一个"计算"路由——如果用户想算数（含数字和运算符），路由到 `calculator_node`。修改 `classifier_node` 的 prompt 和 `route_by_intent` 的映射。

---

## 五、动手实验 3：手工实现 Agent 循环（核心实验）

**目标**：不用 `create_agent`，用 StateGraph 手工实现完整的 Agent 循环。这是理解 Agent 底层原理的关键实验。

```python
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

print("=" * 50)
print("实验 3：手工实现 Agent 循环")
print("=" * 50)

# Step 1：定义工具
@tool
def get_weather(city: str) -> str:
    """查询指定城市的实时天气信息。当用户询问天气、温度时调用。"""
    data = {"北京": "晴，25°C", "上海": "多云，28°C", "深圳": "雷阵雨，30°C"}
    return data.get(city, f"{city}：暂无数据")

@tool(handle_tool_error=True)
def calculate(expression: str) -> str:
    """执行数学计算。传入数学表达式如 '2+3*4'。"""
    return f"{expression} = {eval(expression)}"

all_tools = [get_weather, calculate]
tool_map = {t.name: t for t in all_tools}

# Step 2：定义 State
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

# Step 3：定义 agent_node -- 调用 LLM（绑定了工具）
def agent_node(state: AgentState) -> dict:
    """调用 LLM，返回 AIMessage（可能含 tool_calls）"""
    model_with_tools = model.bind_tools(all_tools)
    response = model_with_tools.invoke(state["messages"])
    return {"messages": [response]}

# Step 4：定义 tool_node -- 执行工具
def tool_node(state: AgentState) -> dict:
    """执行所有待处理的工具调用"""
    last_message = state["messages"][-1]
    results = []
    for tc in last_message.tool_calls:
        tool_name = tc["name"]
        tool_args = tc["args"]
        print(f"  [工具执行] {tool_name}({tool_args})")
        if tool_name in tool_map:
            result = tool_map[tool_name].invoke(tool_args)
            results.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))
        else:
            results.append(ToolMessage(content=f"未知工具: {tool_name}", tool_call_id=tc["id"]))
    return {"messages": results}

# Step 5：定义路由函数 -- 判断是否还有工具调用
def should_continue(state: AgentState) -> str:
    """如果最后一条 AIMessage 有 tool_calls，就继续执行工具"""
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        print("  [路由] -> 执行工具（继续循环）")
        return "tools"
    print("  [路由] -> 结束")
    return END

# Step 6：构建图
builder = StateGraph(AgentState)

builder.add_node("agent", agent_node)
builder.add_node("tools", tool_node)

builder.add_edge(START, "agent")

# agent -> tools 或 agent -> END
builder.add_conditional_edges(
    "agent",
    should_continue,
    {"tools": "tools", END: END}
)

# tools -> agent（循环回来）
builder.add_edge("tools", "agent")

# 编译（加 checkpoint 实现记忆）
graph = builder.compile(checkpointer=MemorySaver())

# Step 7：测试
print("\n【测试】简单查询")
result = graph.invoke(
    {"messages": [SystemMessage("你是一个助手，使用工具回答问题。"), HumanMessage("北京天气怎么样？")]},
    config={"configurable": {"thread_id": "test-1"}}
)
print(f"  最终回复: {result['messages'][-1].content}")

print("\n【测试】多步推理")
result = graph.invoke(
    {"messages": [SystemMessage("你是一个助手。"), HumanMessage("北京25度，深圳30度，温差多少？")]},
    config={"configurable": {"thread_id": "test-2"}}
)

# 打印完整推理链
print("  推理链：")
for msg in result["messages"]:
    if isinstance(msg, HumanMessage):
        print(f"    [用户] {msg.content}")
    elif isinstance(msg, AIMessage):
        if msg.tool_calls:
            for tc in msg.tool_calls:
                print(f"    [AI决策] 调用 {tc['name']}({tc['args']})")
        else:
            print(f"    [AI回复] {msg.content[:80]}")
    elif isinstance(msg, ToolMessage):
        print(f"    [工具] {msg.content[:60]}")
```

**运行后观察**：
1. 总共只有 2 个节点：`agent`（调 LLM）和 `tools`（执行工具）
2. 条件边 `should_continue` 是循环控制的核心：有 tool_calls 就去 tools，没有就结束
3. `tools -> agent` 的普通边让循环成形
4. 整个图就是：START -> agent -> (tools -> agent)* -> END
5. **这就是 `create_agent` 的底层实现**——一个预配置的 LangGraph 图

---

### 动手练习 3

**任务**：基于上面的手工 Agent，增加一个 `summary_node`（摘要节点）。规则：当消息超过 8 条时，先做摘要压缩再继续。提示：在 `agent` 节点之前用条件边判断消息数，超过阈值路由到 `summary_node`。

---

## 六、动手实验 4：插入自定义节点 -- 人工确认

**目标**：在工具执行前后插入"日志节点"或"人工确认节点"，展示 LangGraph 的可定制性。

```python
# 接上面代码，新增两个自定义节点

def before_tool_logger(state: AgentState) -> dict:
    """工具执行前的日志节点"""
    last_msg = state["messages"][-1]
    tools_called = [tc["name"] for tc in last_msg.tool_calls]
    print(f"  [日志] 即将执行工具: {tools_called}")
    print(f"  [日志] 当前消息数: {len(state['messages'])}")
    return {}  # 不修改 State，只做副作用

def after_tool_logger(state: AgentState) -> dict:
    """工具执行后的日志节点"""
    last_msg = state["messages"][-1]
    print(f"  [日志] 工具返回: {str(last_msg.content)[:60]}")
    return {}

# 重新构建图（插入日志节点）
builder2 = StateGraph(AgentState)

builder2.add_node("agent", agent_node)
builder2.add_node("pre_log", before_tool_logger)   # 新增
builder2.add_node("tools", tool_node)
builder2.add_node("post_log", after_tool_logger)   # 新增

builder2.add_edge(START, "agent")

builder2.add_conditional_edges(
    "agent",
    should_continue,
    {"tools": "pre_log", END: END}  # 不再直接去 tools，先去 pre_log
)
builder2.add_edge("pre_log", "tools")
builder2.add_edge("tools", "post_log")
builder2.add_edge("post_log", "agent")  # 回到 agent

graph2 = builder2.compile()

print("=" * 50)
print("实验 4：自定义节点 -- 日志 + 审计")
print("=" * 50)

result = graph2.invoke(
    {"messages": [SystemMessage("你是一个助手。"), HumanMessage("北京天气怎么样？")]},
    config={"configurable": {"thread_id": "exp4"}}
)
print(f"\n  最终: {result['messages'][-1].content}")
```

**运行后观察**：
1. 自定义节点不修改 State（返回 `{}`），只做日志/审计等副作用
2. 可以在任两个节点之间插入自定义节点——灵活性极高
3. 实际场景中，`before_tool_logger` 可以替换为：人工审批、成本控制、风控检查
4. 这就是 LangGraph 相比 `create_agent` 的核心优势

---

### 动手练习 4

**任务**：实现一个 `human_approval_node`——在工具执行前，打印工具名称和参数，用 `input()` 等待用户输入 "y" 才继续，输入 "n" 则跳过工具执行直接返回"操作被用户取消"。

---

## 七、多 Agent 模式概览

### 7.1 Supervisor Agent（监督者模式）

```
        [Supervisor Agent]
         /      |      \
   [Agent A] [Agent B] [Agent C]
   (搜索)    (分析)    (写报告)
```

Supervisor 负责决策"下一步派哪个 Agent"，子 Agent 各有所长。

### 7.2 Swarm（群模式）

```
  [Agent A] ←→ [Agent B] ←→ [Agent C]
```

Agent 之间可以互相"handoff"（移交）任务。LangGraph 的 `Command(goto=...)` 实现。

### 7.3 实现关键：Command + goto

LangGraph 提供了 `Command` 对象，可以在节点中动态跳转：

```python
from langgraph.types import Command

def router_node(state):
    if need_search(state):
        return Command(goto="search_agent")
    else:
        return Command(goto="reply_agent")
```

这是多 Agent 协作的基础——一个 Agent 可以把任务"移交"给另一个 Agent。

---

## 八、本章核心概念回顾

```
┌─────────────────────────────────────────────────────────┐
│                StateGraph 构建公式                       │
│                                                         │
│   1. State = TypedDict / BaseModel                      │
│   2. Node = Python 函数(state -> dict)                  │
│   3. add_node(name, func)                               │
│   4. add_edge(from, to)                                 │
│   5. add_conditional_edges(from, router, {k: target})   │
│   6. compile() → graph                                  │
│   7. graph.invoke(state) → result                       │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│             create_agent 拆解 = 一个 LangGraph 图         │
│                                                         │
│   START -> agent_node (LLM + tools)                     │
│              ├─ 有 tool_calls -> tool_node -> agent     │
│              └─ 无 tool_calls -> END                    │
│                                                         │
│   可定制：                                              │
│   - 插入自定义节点（日志、审批、摘要）                   │
│   - 修改路由逻辑（并行、重试、超时）                     │
│   - 实现多 Agent（Command + goto）                      │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│                 LangGraph 核心 API                       │
│  add_messages     reducer，追加消息而非覆盖              │
│  START / END      特殊节点，标记起点和终点               │
│  Command(goto=)   动态跳转，多 Agent 基础                │
│  checkpointer     状态持久化                             │
│  stream()         流式执行观察                           │
└─────────────────────────────────────────────────────────┘
```

---

## 文件索引

| 文件 | 内容 |
|------|------|
| `LangChain-11-Agent高级与LangGraph.md` | 本教程 |
| `LangChain-11-Agent高级与LangGraph.html` | 飞书可复制版本 |
| `练习题.ipynb` | 本章练习题（Jupyter Notebook） |
| `练习题.html` | 练习题飞书可复制版本 |

---

> **下一步**：第12章《流式输出与 Callbacks》将学习如何实时展示 LLM 的输出（打字机效果）、监控每一步的 token 消耗和耗时，以及自定义 Callback 实现审计日志。
