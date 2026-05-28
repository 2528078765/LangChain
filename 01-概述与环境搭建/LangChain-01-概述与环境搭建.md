---
noteId: "1cb7e750590c11f1acb249c0d84e7c98"
tags: []

---

# LangChain 概述与环境搭建

> 基于 LangChain 1.x+ / Python 3.14。使用 DeepSeek 作为模型提供商，`uv` 作为包管理器。本章是所有后续章节的基础——跑通第一个调用，理解消息类型，搭建交互式对话终端。

---

## 一、为什么需要 LangChain

### 1.1 直接调用 API 的痛点

先看一个"不用 LangChain"的例子——直接调用 OpenAI SDK：

```python
from openai import OpenAI
client = OpenAI()
response = client.chat.completions.create(
    model="gpt-4",
    messages=[
        {"role": "system", "content": "你是一个翻译助手"},
        {"role": "user", "content": "把'Hello'翻译成中文"},
    ],
)
print(response.choices[0].message.content)
```

这段代码能跑，但随着需求增长，问题会逐个浮现：

| 痛点 | 说明 |
|------|------|
| 供应商锁定 | 切模型（GPT → Claude → DeepSeek）要改大量代码 |
| 无状态管理 | 多轮对话需要自己维护消息列表、裁剪、摘要 |
| 无流式基础设施 | 流式输出、重试、回退要自己写 |
| 无工具调用 | 想让模型调用搜索/计算器/API 需要手动处理 function calling |
| 无检索集成 | 想做"基于文档的问答"需要自己拼接向量数据库 |

**LangChain 解决的就是这些"LLM 调用之外"的事**——它不训练模型，不做推理，它是**编排框架**。

### 1.2 LangChain 的定位

```
你的代码 → LangChain（组装 prompt + 调模型 + 解析输出）→ DeepSeek API
                ↑
        帮你管理：消息历史、工具调用、文档检索、流式输出、重试回退
```

一句话：**LangChain = 调用前组装 + 调用后解析 + 调用间状态管理**。

### 1.3 生态全家桶

| 组件 | 一句话 | 什么时候用 |
|------|--------|------------|
| **LangChain** | 核心编排框架（prompt、chain、agent、retriever） | 所有 LLM 应用 |
| **LangSmith** | 调试、追踪、评估平台（有 Web 面板） | 开发阶段调试、线上监控 |
| **LangServe** | 把 LangChain chain 一键部署成 REST API | 部署上线 |
| **LangGraph** | 有状态、多步骤的工作流引擎 | 复杂 Agent、需要条件分支/循环的场景 |

**学习目标**：理解模型调用不是"一个请求一个回复"那么简单——构建 LLM 应用的关键在于**管理上下文和管理流程**。LangChain 帮你做这两件事。

---

## 二、核心抽象：消息类型

### 2.1 四种消息角色

在 LangChain 中，所有对话都用 `BaseMessage` 的子类表示。这是整个框架最基础的概念——**所有后续章节的代码都在和这四种消息打交道**。

**位置**：`langchain_core.messages`

```python
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
```

| 类 | `type` | 谁发出的 | 用途 | 示例 |
|----|--------|---------|------|------|
| `SystemMessage` | `"system"` | 开发者 | 设定 AI 的行为、角色、规则 | "你是一个翻译助手，只翻译不闲聊" |
| `HumanMessage` | `"human"` | 用户 | 用户的输入 | "今天天气怎么样？" |
| `AIMessage` | `"ai"` | 模型 | 模型的回复（可能包含 tool_calls） | "今天晴，25°C" |
| `ToolMessage` | `"tool"` | 工具函数 | 工具执行后的返回结果 | "北京：晴，25°C，微风" |

**关键区别**：
- `SystemMessage` 是**唯一能可靠约束模型行为的机制**——不要用 `HumanMessage` 偷偷塞指令，模型会混淆
- `AIMessage` 可能 `content` 为空但 `tool_calls` 非空——这是模型决定调用工具时的状态（第9-10章会深入）
- `ToolMessage` 必须关联一个 `tool_call_id`——它是对某个工具调用的回答

### 2.2 动手实验 1：消息角色实验

**目标**：亲手创建四种消息，传给模型，观察不同 system prompt 对回复的约束效果。

```python
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

print("=" * 50)
print("实验 1：消息角色对比")
print("=" * 50)

# 测试 1：不带 SystemMessage
print("\n【测试 1】不带 SystemMessage")
response = model.invoke([HumanMessage("用一句话介绍北京")])
print(f"回复：{response.content[:80]}...")

# 测试 2：带 SystemMessage，约束"用鲁迅的风格"
print("\n【测试 2】SystemMessage：用鲁迅的风格回答")
response = model.invoke([
    SystemMessage("请用鲁迅的文学风格回答所有问题，语气中带点讽刺和深沉。"),
    HumanMessage("用一句话介绍北京的天气"),
])
print(f"回复：{response.content[:100]}...")

# 测试 3：错误的做法——把指令塞进 HumanMessage
print("\n【测试 3】错误示范：指令塞在 HumanMessage 里")
response = model.invoke([
    HumanMessage("请用鲁迅的文学风格，用一句话介绍北京的天气。注意：语气中带点讽刺和深沉。"),
])
print(f"回复：{response.content[:100]}...")

# 打印消息对象本身，理解结构
print("\n【附加】消息对象的内部结构：")
msg = AIMessage("你好，我是AI助手")
print(f"  type: {msg.type}")
print(f"  content: {msg.content}")
print(f"  完整对象: {msg}")
```

**运行后观察**：
1. 测试 1 — 模型用正常风格回答，没有约束
2. 测试 2 — 模型被 SystemMessage 约束，回复带有鲁迅风格
3. 测试 3 — 指令混在 HumanMessage 中效果不稳定，模型可能只关注"介绍北京"忽略风格要求
4. 消息对象有 `.type` 属性和 `.content` 属性，这是后续所有代码的基础

---

### 动手练习 1

**任务**：写三个不同的 `SystemMessage`，分别让模型扮演：
1. 一个只会说法语的法语老师（任何问题都用法语回复）
2. 一个 5 岁小孩（用词简单，充满好奇心）
3. 一个 Linux 终端（所有回复都伪装成 terminal 输出）

对每个角色问同样的问题："你好，你是谁？"，对比回复。

**提示**：参考实验 1 的测试 2，只需替换 `SystemMessage` 的内容。不需要完整的交互式循环，直接 `invoke` 三次即可。

---

## 三、第一个 LangChain 程序

### 3.1 环境准备

```bash
# 安装依赖（如果还没安装）
uv add langchain langchain-deepseek python-dotenv
```

`.env` 文件内容（放在项目根目录，不提交到 git）：
```
DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxx
DEEPSEEK_BASE_URL=https://api.deepseek.com
```

### 3.2 `init_chat_model()` — 统一模型入口

这是 LangChain 1.0 后最重要的模型初始化函数。一行代码初始化，一行代码切换模型供应商。

**位置**：`langchain.chat_models`

```python
from langchain.chat_models import init_chat_model

# DeepSeek
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

# 切到 OpenAI（只需改两个参数，不需要改其他代码）
# model = init_chat_model(model="gpt-4o", model_provider="openai")

# 切到 Anthropic
# model = init_chat_model(model="claude-sonnet-4-6", model_provider="anthropic")
```

**为什么不用 `ChatOpenAI()` / `ChatDeepSeek()` 等直接类？**
- 旧方式每个供应商一个类，切模型要改 import + 类名 + 参数名
- `init_chat_model` 统一入口，供应商无关——这也是 LangChain 的核心设计哲学

### 3.3 动手实验 2：Hello World + 交互式对话

**目标**：跑通第一个调用，然后搭建一个可以连续聊天的终端。

```python
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

print("=" * 50)
print("Hello World — 第一个 LangChain 调用")
print("=" * 50)

# 第一步：最简单的调用
response = model.invoke("你好，LangChain！")
print(f"模型回复：{response.content}")
print(f"回复类型：{type(response)}")
print(f"回复的类型标签：{response.type}")

print("\n" + "=" * 50)
print("交互式对话 Demo（输入 Q 退出，输入 /clear 清空上下文）")
print("=" * 50)

# 第二步：交互式对话
system_msg = SystemMessage("你是一个友好的助手，回答尽量简洁，不超过两句话。")

while True:
    user_input = input("\n你：")
    if user_input.upper() == "Q":
        print("再见！")
        break
    if user_input == "/clear":
        print("（上下文已清空，但当前实现中每次调用是独立的，所以没有影响）")
        continue

    # 构建消息列表：[system] + [human]
    messages = [system_msg, HumanMessage(user_input)]
    response = model.invoke(messages)
    print(f"AI：{response.content}")
```

**运行后观察**：
1. `model.invoke("你好")` 是最简调用——LangChain 自动把纯字符串包装成 `HumanMessage`
2. `response` 不是字符串，是 `AIMessage` 对象——要用 `.content` 取文本
3. 这个简陋的对话终端**没有记忆**——第二轮问"我刚才说了什么？"模型不知道（这正是第5章要解决的问题）
4. SystemMessage 每轮都原样传入——它不累积，只是"前缀指令"

---

### 动手练习 2

**任务**：给上面的交互式对话加三个功能：
1. 命令 `/model` — 打印当前使用的模型名称（提示：`model.model_name`）
2. 命令 `/repeat <内容>` — 直接把 `<内容>` 作为用户输入发给模型（不经过 input 二次确认）
3. 命令 `/system <新提示词>` — 动态修改 system prompt（提示：重新赋值 `system_msg` 变量）

**提示**：在 `while True` 循环内的 `if user_input.upper() == "Q"` 后面加 `elif` 判断。

---

## 四、理解调用流程

### 4.1 基础流程：Prompt → Model → Output

每次 LLM 调用本质上做了三件事：

```
[消息组装]          →    [API 调用]       →    [结果解析]
SystemMessage +         model.invoke()         AIMessage.content
HumanMessage            (网络请求 →            (提取文本)
                        模型推理 →
                        返回 token)
```

LangChain 在这个流程中的角色：

| 阶段 | 不用 LangChain | 用 LangChain |
|------|---------------|-------------|
| 消息组装 | 手写 dict: `{"role": "system", "content": "..."}` | `SystemMessage("...")` 类型安全 + 自动校验 |
| API 调用 | 不同供应商不同的 client 和参数 | `init_chat_model` → 统一 `.invoke()` |
| 结果解析 | `response.choices[0].message.content` | `response.content` — 所有模型返回一致 |

### 4.2 动手实验 3：观察完整的数据流

**目标**：用打印语句"插桩"，观察从输入到输出的每一步数据结构变化。

```python
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

print("=" * 50)
print("数据流观察实验")
print("=" * 50)

# 第1步：准备输入
system = SystemMessage("你是一个翻译助手，把用户输入翻译成英文。")
human = HumanMessage("今天天气真好，适合出去散步。")

print("\n📥 第1步：准备消息")
print(f"   SystemMessage: {system}")
print(f"   HumanMessage:  {human}")
print(f"   消息列表: {[system, human]}")

# 第2步：传给模型
print("\n📤 第2步：发送给模型...")
response = model.invoke([system, human])

# 第3步：检查返回
print("\n📥 第3步：收到回复")
print(f"   类型: {type(response)}")
print(f"   完整对象: {response}")
print(f"   .type 属性: {response.type}")
print(f"   .content 属性: {response.content}")
print(f"   .id 属性: {response.id}")

# 第4步：附加信息（token 用量等）
print(f"   usage_metadata: {response.usage_metadata}")

# 第5步：完整的消息历史（对模型而言这次对话的样子）
print("\n📋 完整对话历史（模型看到的）：")
all_msgs = [system, human, response]
for i, m in enumerate(all_msgs):
    role = f"[{m.type}]"
    content_preview = m.content[:60] if m.content else "(空)"
    print(f"  {i+1}. {role} {content_preview}")
```

**运行后观察**：
1. `model.invoke()` 接收列表，返回 `AIMessage`——输入输出都是**对象**，不是 dict
2. `usage_metadata` 包含 token 消耗信息——这是做成本控制的基础（第14章）
3. 完整的对话历史 = 输入的 messages + 返回的 AIMessage——每次调用后把回复追加回历史，就是"记忆"的雏形
4. `SystemMessage` 不会被模型修改或消耗——它像一个持续生效的"背景指令"

---

### 动手练习 3

**任务**：基于上面的数据流观察，写一个简单的"对话日志记录器"。要求：

1. 在循环对话中，用一个列表 `conversation_log` 保存每一轮的 `{role: ..., content: ...}`
2. 每次模型回复后，把"用户说了什么"和"AI 回了什么"都追加到日志
3. 当用户输入 `/log` 时，打印完整的对话日志（格式：`[时间] 角色：内容`）
4. 使用 `datetime.datetime.now()` 获取时间戳

**提示**：这会让你直观感受"对话历史是如何一步步累积的"——这就是第5章记忆系统的本质。

---

## 五、本章核心概念回顾

```
┌─────────────────────────────────────────────────────┐
│                    LangChain 四大组件                 │
├───────────┬──────────┬───────────┬──────────────────┤
│ LangChain │ LangSmith│ LangServe │ LangGraph        │
│ 编排框架  │ 调试监控  │ 部署上线   │ 有状态工作流     │
└───────────┴──────────┴───────────┴──────────────────┘

┌─────────────────────────────────────────────────────┐
│                    四种消息类型                      │
├──────────────┬──────────────────────────────────────┤
│ SystemMessage│ 开发者设定的规则（角色、约束）         │
│ HumanMessage │ 用户输入                              │
│ AIMessage    │ 模型回复（可能含 tool_calls）          │
│ ToolMessage  │ 工具函数返回结果                       │
└──────────────┴──────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│                   基础调用流程                       │
│  [SystemMessage + HumanMessage] → model.invoke()    │
│  → AIMessage → .content 取文本                      │
└─────────────────────────────────────────────────────┘
```

---

## 文件索引

| 文件 | 内容 |
|------|------|
| `LangChain-01-概述与环境搭建.md` | 本教程 |
| `LangChain-01-概述与环境搭建.html` | 飞书可复制版本 |
| `练习题.ipynb` | 本章练习题（Jupyter Notebook） |
| `练习题.html` | 练习题飞书可复制版本 |

---

> **下一步**：第2章《模型》将深入 `temperature`、`max_tokens`、`bind_tools()`、`with_structured_output()` 等模型核心能力。理解消息类型后，下一步是学会**控制模型的行为**。
