---
noteId: "model-chapter-02"
tags: []
---

# LangChain 模型

> 基于 LangChain 1.x+ / Python 3.14。本章深入模型的核心能力——参数调优（temperature/max_tokens/top_p）、token 计数、工具绑定（bind_tools）、结构化输出（with_structured_output）、回退与缓存。理解这些能力后，你就能精确控制模型的**输出风格、成本和可靠性**。

---

## 一、为什么需要理解模型参数

### 1.1 模型不是"黑盒"

很多人第一次调 LLM 是这样的：

```python
response = model.invoke("写一首诗")
print(response.content)
```

能跑，但问题层出不穷：

| 痛点 | 说明 |
|------|------|
| 每次答案不一样 | 需要确定性的场景（如提取关键信息、分类）却得到不同结果 |
| 回复太长/太短 | 不知道如何限制输出长度，浪费 token 和钱 |
| 不知道花了多少钱 | 调了一整天，不知道消耗了多少 token，月底账单吓一跳 |
| 想要结构化数据 | 比如 JSON、表格，但模型返回的是自由文本 |
| 想让模型用外部工具 | 如计算器、搜索，但不知道如何声明工具 |
| 单一模型不可靠 | 某个模型偶尔抽风，不知道怎么自动切备用模型 |

**本章目标**：逐一解决这些痛点，让模型从"能用"变成"可控"。

### 1.2 三维控制模型

```
         temperature (随机性)
            ↑
        高发散·有创意
            |
            |    模型的行为空间
            |
        低确定·可预测──→ max_tokens (长度)
                         ↓ top_p (候选范围)
```

---

## 二、核心抽象：模型参数

### 2.1 关键参数一览

**位置**：`langchain.chat_models` — `init_chat_model`

| 参数 | 默认值 | 作用 | 推荐值 |
|------|--------|------|--------|
| `temperature` | 0.7 | 控制随机性。0 = 确定（每次结果几乎一样），1 = 发散（每次有变化） | 0（分类/提取）、0.3（对话）、0.8（创意写作） |
| `max_tokens` | 4096 | 限制模型**返回**的最大 token 数（注意：不是限制输入） | 按需设置，回答越短越省钱 |
| `top_p` | 1.0 | 核采样：模型只从累计概率达到 top_p 的 token 中选 | 0.9~0.95 常用 |
| `model` | 必填 | 模型名称字符串 | `deepseek-chat` / `gpt-4o` 等 |
| `model_provider` | 必填 | 供应商标识 | `deepseek` / `openai` / `anthropic` |

**关键关系**：
- `temperature=0` 和 `top_p=1` 不冲突——temperature=0 直接选概率最高的 token，top_p 此时不生效
- `max_tokens` 是**硬上限**，模型在生成这么多 token 后强制截断（可能不完整）
- 以上三个参数可叠加：每次调用时 `model.invoke(..., temperature=0.3, max_tokens=100)`

### 2.2 废弃警告

旧 API（`langchain.llms.OpenAI()`、`langchain.chat_models.ChatOpenAI()`）已不推荐使用。新项目统一使用：

```python
from langchain.chat_models import init_chat_model
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")
```

---

## 三、动手实验

### 3.1 实验 1：temperature 对比实验

**目标**：同一个 prompt，用 temperature=0、0.5、1.0 各调用 3 次，观察输出差异。

```python
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

prompt = "写一句话描述夏日的黄昏，限30字以内。"

print("=" * 50)
print("实验 1：temperature 对比")
print("=" * 50)

for temp in [0, 0.5, 1.0]:
    print(f"\n--- temperature = {temp} ---")
    for i in range(3):
        response = model.invoke(prompt, temperature=temp, max_tokens=60)
        print(f"  第{i+1}次: {response.content.strip()}")
```

**运行后观察**：
1. temperature=0 的三次输出**几乎一模一样**——因为模型每次都选概率最高的 token
2. temperature=0.5 的三次输出**有变化但不离谱**——既保证质量又有一定多样性
3. temperature=1.0 的三次输出**差异最大**——模型有更大的"创作自由"
4. `max_tokens=60` 确保回复不会太长，不会浪费 token

---

### 动手练习 1

**任务**：写一个程序，让用户输入一个问题，然后用三种 temperature（0、0.5、1.0）分别调用模型，并排打印结果。对比三个版本的差异。

**提示**：参考实验 1 的循环结构，但改成用一个 input() 获取 prompt，然后三次 `model.invoke()` 分别指定 temperature。

---

### 3.2 实验 2：Token 计数与成本预估

**目标**：用 `model.get_num_tokens()` 估算每次调用的 token 消耗和成本。

```python
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

# 准备不同长度的消息
short_msg = "你好"
long_msg = "请你详细解释一下量子纠缠的原理，包括EPR悖论、贝尔不等式以及近年来的实验验证，用通俗易懂的语言，越详细越好。"

messages_short = [HumanMessage(short_msg)]
messages_long = [SystemMessage("你是一个物理学教授。"), HumanMessage(long_msg)]

print("=" * 50)
print("实验 2：Token 计数")
print("=" * 50)

# 计算输入 token
tokens_short = model.get_num_tokens_from_messages(messages_short)
tokens_long = model.get_num_tokens_from_messages(messages_long)

print(f"\n短消息: \"{short_msg}\"")
print(f"  输入 token 数: {tokens_short}")

print(f"\n长消息: \"{long_msg[:50]}...\"")
print(f"  输入 token 数: {tokens_long}")

# 发送请求，查看 API 返回的实际用量
print("\n--- 长消息实际调用 ---")
response = model.invoke(messages_long, max_tokens=200)
actual_tokens = response.usage_metadata

print(f"  实际输入 token: {actual_tokens.get('input_tokens', 'N/A')}")
print(f"  实际输出 token: {actual_tokens.get('output_tokens', 'N/A')}")
print(f"  实际总 token:   {actual_tokens.get('total_tokens', 'N/A')}")

# 成本估算（DeepSeek 参考价格：输入约 1元/百万token，输出约 2元/百万token）
if actual_tokens:
    input_t = actual_tokens.get('input_tokens', 0)
    output_t = actual_tokens.get('output_tokens', 0)
    cost = (input_t / 1_000_000) * 1.0 + (output_t / 1_000_000) * 2.0
    print(f"\n  预估成本: 约 {cost:.6f} 元 (参考价格)")
```

**运行后观察**：
1. 中文消息的 token 数比英文字符数多——一个中文字约占 1~2 个 token
2. `get_num_tokens_from_messages` 给出的是**预估值**，实际以 API 返回的 `usage_metadata` 为准
3. 即使 `max_tokens=200`，如果回复不到 200 token，实际输出 token 会更少
4. 成本非常低——单次对话通常不到 0.01 元

---

### 动手练习 2

**任务**：写一个"token 计算器"。用户输入一段话，程序打印：
1. 这段文本的估算 token 数
2. 如果作为输入，按输入价格估算成本
3. 如果作为输出，按输出价格估算成本

**提示**：`model.get_num_tokens()` 可以估算单个字符串的 token 数（不含消息包装开销）。

---

### 3.3 实验 3：bind_tools 初体验

**目标**：用 `@tool` 装饰器定义一个工具，用 `bind_tools()` 绑到模型上，观察模型返回的 `tool_calls`（注意：模型**不执行**工具，只返回调用意图）。

```python
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

# 定义工具：一个简单的加法计算器
@tool
def add(a: int, b: int) -> int:
    """计算两个整数的和。参数 a 和 b 都是整数。"""
    return a + b

# 绑定工具到模型
model_with_tools = model.bind_tools([add])

print("=" * 50)
print("实验 3：bind_tools 初体验")
print("=" * 50)

# 测试 1：普通对话——模型不会调用工具
print("\n【测试 1】普通对话（不应该触发 tool_calls）")
response = model_with_tools.invoke([HumanMessage("你好，介绍一下你自己")])
print(f"  回复: {response.content[:80]}...")
print(f"  tool_calls: {response.tool_calls}")

# 测试 2：需要计算——模型应该返回 tool_calls
print("\n【测试 2】需要计算（应该触发 tool_calls）")
response = model_with_tools.invoke([HumanMessage("123 + 456 等于多少？")])
print(f"  回复 content: {response.content}")
print(f"  tool_calls: {response.tool_calls}")

# 测试 3：观察 tool_calls 的详细结构
if response.tool_calls:
    print("\n【详细】tool_calls 内部结构：")
    for tc in response.tool_calls:
        print(f"    name: {tc['name']}")
        print(f"    args: {tc['args']}")
        print(f"    id: {tc['id']}")
```

**运行后观察**：
1. 测试 1 — 模型判断"自我介绍"不需要工具，`tool_calls` 为空，正常回复
2. 测试 2 — 模型识别出需要计算，`content` 为空，`tool_calls` 包含函数名 `add` 和参数 `{"a": 123, "b": 456}`
3. **关键理解**：`bind_tools` 只是**声明**了可用工具有哪些——模型决定要不要调用、用什么参数，但**不执行**。执行需要 Agent（第9-10章）
4. `tool_calls` 是一个列表——模型可以一次请求调用多个工具

---

### 动手练习 3

**任务**：定义两个工具——`multiply(a, b)` 和 `get_current_weather(city)`（天气工具返回模拟数据即可）。绑到模型上，然后问模型：
1. "24 乘以 15 等于多少？"
2. "北京的天气怎么样？"
3. "上海天气怎么样？还有 7 乘以 8 等于多少？"

观察每次的 `tool_calls` 内容。第三个问题可能会触发多个 `tool_calls`。

**提示**：参考实验 3，用 `@tool` 装饰器定义工具，`bind_tools` 接受列表：`.bind_tools([multiply, get_current_weather])`。

---

### 3.4 实验 4：with_structured_output —— 强制 JSON 输出

**目标**：用 Pydantic 定义输出格式，`with_structured_output()` 强制模型按结构返回，不再依赖 prompt 赌博。

```python
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

# 定义输出结构
class MovieReview(BaseModel):
    """电影评价的结构化输出"""
    title: str = Field(description="电影名称")
    director: str = Field(description="导演姓名")
    year: int = Field(description="上映年份")
    rating: float = Field(description="评分，1-10 分")
    summary: str = Field(description="一句话评价，50字以内")

# 绑定结构化输出
structured_model = model.with_structured_output(MovieReview)

print("=" * 50)
print("实验 4：with_structured_output")
print("=" * 50)

# 调用——返回的是 Pydantic 对象，不是字符串
result = structured_model.invoke(
    "请评价电影《肖申克的救赎》，给出导演、上映年份和评分"
)

print(f"\n返回类型: {type(result).__name__}")
print(f"  电影名: {result.title}")
print(f"  导演:   {result.director}")
print(f"  年份:   {result.year}")
print(f"  评分:   {result.rating}")
print(f"  评价:   {result.summary}")

# 可以直接转 dict 和 json
print(f"\n转为 dict: {result.model_dump()}")
print(f"转为 json: {result.model_dump_json(indent=2, ensure_ascii=False)}")
```

**运行后观察**：
1. `result` 的类型是 `MovieReview`，而不是 `AIMessage` — 模型内部完成了 JSON → Pydantic 的转换
2. 每个字段都自动填好了，不需要写正则或 json.loads() 去解析
3. `.model_dump()` 和 `.model_dump_json()` 让你可以方便地序列化结果
4. 如果模型返回的 JSON 不合法（如字段类型错误），LangChain 会自动重试——这比手动 prompt 工程可靠得多

---

### 动手练习 4

**任务**：定义一个 `ContactInfo` Pydantic 模型，包含字段：`name`(str)、`phone`(str)、`email`(str)、`address`(str)。然后用 `with_structured_output` 绑到模型上，让模型从一段自然语言中提取联系人信息。

测试文本：`"张三的联系方式是：电话13800138000，邮箱zhangsan@example.com，他住在北京市朝阳区建国路100号。"`

**提示**：Pydantic 模型中的 `Field(description=...)` 不是必须的，但加了能帮模型更好地理解字段含义。

---

### 3.5 实验 5：回退与缓存

**目标**：用 `with_fallbacks()` 指定备用模型链，用 `InMemoryCache` 缓存相同请求。

```python
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langchain_core.caches import InMemoryCache
from langchain_core.globals import set_llm_cache
from dotenv import load_dotenv

load_dotenv()

# 主模型和备用模型
primary = init_chat_model(model="deepseek-chat", model_provider="deepseek")
# 如果主模型失败，自动切到 backup
# backup = init_chat_model(model="gpt-4o", model_provider="openai")
# 这里演示：用同一个模型当 backup（实际项目应换不同的供应商）
fallback_model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

model_with_fallback = primary.with_fallbacks([fallback_model])

# 设置全局缓存
set_llm_cache(InMemoryCache())

print("=" * 50)
print("实验 5：回退与缓存")
print("=" * 50)

# 测试缓存：同一个 prompt 调两次
print("\n【测试缓存】同一个问题问两次，观察速度差异")
import time

prompt = "用一句话解释什么是机器学习。"

# 第一次调用（无缓存）
start = time.time()
response1 = model_with_fallback.invoke(prompt)
elapsed1 = time.time() - start
print(f"  第1次: {response1.content[:60]}...")
print(f"  耗时: {elapsed1:.2f}秒")

# 第二次调用（命中缓存——几乎是瞬间返回）
start = time.time()
response2 = model_with_fallback.invoke(prompt)
elapsed2 = time.time() - start
print(f"  第2次: {response2.content[:60]}...")
print(f"  耗时: {elapsed2:.2f}秒")

if elapsed2 < elapsed1 * 0.5:
    print(f"\n  缓存命中！第2次比第1次快 {elapsed1/elapsed2:.1f} 倍")

print("\n【关于 with_fallbacks】")
print("在开发环境中，主模型和备用模型都正常工作，fallback 不会被触发。")
print("在生产环境中，如果主模型 API 超时或返回错误，会自动切到备用模型。")
```

**运行后观察**：
1. 第2次调用明显快于第1次——因为缓存命中了完全相同的 prompt，模型没被真正调用
2. `InMemoryCache` 是进程内的，重启程序缓存就没了。生产环境可用 Redis 等持久化缓存
3. `with_fallbacks` 的机制是：按顺序尝试，第一个成功就返回，全部失败才报错
4. 缓存 key 默认基于 prompt 文本——同样的问题会被缓存，但不同的 wording 不会命中

---

### 动手练习 5

**任务**：设计一个"温度大比拼"的交互式程序。用户输入一句话，程序用 temperature=0、0.3、0.6、1.0 四个值分别调用模型，用 `max_tokens=80` 控制长度。输出格式：

```
你: <用户输入>
temp=0.0: <回复>
temp=0.3: <回复>
temp=0.6: <回复>
temp=1.0: <回复>
```

**提示**：循环四次 `for temp in [0, 0.3, 0.6, 1.0]`，每次 `.invoke()` 时传入 `temperature=temp, max_tokens=80`。

---

## 四、总结回顾

```
┌──────────────────────────────────────────────────────────┐
│                    模型控制四维空间                       │
├─────────────┬────────────────────────────────────────────┤
│ 随机性       │ temperature=0(确定) ←→ 1(发散)            │
│ 长度         │ max_tokens 控制回复长度，降成本            │
│ 工具调用     │ bind_tools() 声明工具，模型返回 tool_calls │
│ 结构化输出   │ with_structured_output() 强制 Pydantic     │
├─────────────┼────────────────────────────────────────────┤
│ 可靠性       │ with_fallbacks() 自动切备用模型             │
│ 效率         │ InMemoryCache 缓存相同请求                  │
│ 成本估算     │ get_num_tokens_from_messages()              │
└─────────────┴────────────────────────────────────────────┘
```

**核心口诀**：
```
温度零是确定性，温度一是创造型
Token 计数估成本，max_tokens 控长度
bind_tools 声明工具，模型决定调不调
structured_output 强制格式，Pydantic 自动解析
fallback 链上保底，InMemoryCache 省时省钱
```

---

## 文件索引

| 文件 | 内容 |
|------|------|
| `LangChain-02-模型.md` | 本教程 |
| `LangChain-02-模型.html` | 飞书可复制版本 |
| `练习题.ipynb` | 本章练习题（Jupyter Notebook） |
| `练习题.html` | 练习题飞书可复制版本 |

---

> **下一步**：第3章《提示词》将深入 PromptTemplate、ChatPromptTemplate、Few-shot 学习和示例选择器。掌握了模型参数，下一步是学会**构建高质量 prompt**。
