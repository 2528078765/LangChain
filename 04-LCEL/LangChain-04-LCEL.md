---
noteId: "lcel-chapter-04"
tags: []
---

# LangChain LCEL（LangChain 表达式语言）

> 基于 LangChain 1.x+ / Python 3.14。这是全书最重要的一章——LCEL 是 LangChain 的核心设计模式，用 `|` 管道语法将 prompt、model、parser 串联成链。后续所有章节的代码都基于 LCEL。本章不讲 LLMChain、SimpleSequentialChain 等旧 API——那些已在 1.0 中废弃。

---

## 一、为什么需要 LCEL

### 1.1 从"手写数据流"到"管道声明"

看一个典型的 LLM 调用流程：

```python
# 不用 LCEL：手动传递数据
prompt = template.invoke({"topic": "Python"})       # 步骤 1：构建消息
response = model.invoke(prompt)                      # 步骤 2：调模型
text = response.content                              # 步骤 3：取文本
cleaned_text = text.strip().upper()                   # 步骤 4：后处理
```

每一步都要显式传递变量，代码"竖着写"——越长越难维护。LCEL 的做法：

```python
# 用 LCEL：声明管道
chain = template | model | (lambda x: x.content.strip().upper())
result = chain.invoke({"topic": "Python"})
```

| 手写数据流的问题 | LCEL 的解决方案 |
|-----------------|----------------|
| 每一步需要中间变量 | 管道自动传递，不需要命名 |
| 增删步骤要改大量代码 | 在 `\|` 中间增删即可 |
| 无法自动并行 | `RunnableParallel` 声明即可 |
| 无法自动重试 | `.with_retry()` 链式调用 |
| 不支持流式 | `.stream()` 一行启用 |
| 不支持批量 | `.batch()` 一行启用 |

**一句话**：LCEL 让你**声明数据流**而不是**编写数据传递代码**。

### 1.2 LCEL 的核心接口

所有 LCEL 组件都实现 `Runnable` 接口：

| 方法 | 签名 | 用途 |
|------|------|------|
| `.invoke(input)` | (dict) -> dict/str | 单次调用，等结果 |
| `.batch(inputs)` | (list[dict]) -> list | 批量调用，一次传入多个 |
| `.stream(input)` | (dict) -> Iterator | 流式返回，逐个 token 输出 |
| `.ainvoke(input)` | async | 异步调用 |
| `.abatch(inputs)` | async | 异步批量 |
| `.astream(input)` | async | 异步流式 |

---

## 二、核心抽象：Runnable 族

### 2.1 关键类

**位置**：`langchain_core.runnables`

| 类 | 作用 | 典型用法 |
|----|------|---------|
| `RunnablePassthrough` | 透传数据（不做任何处理） | `RunnablePassthrough()` |
| `RunnableParallel` | 真正并发执行多个分支 | `{"a": branch1, "b": branch2}` |
| `RunnableLambda` | 包装普通 Python 函数 | `RunnableLambda(lambda x: x.upper())` |
| `RunnableBranch` | 条件分支（if/elif/else） | `RunnableBranch((cond, handler), default)` |
| `RunnableSequence` | 顺序链（`\|` 操作符的结果） | 自动由 `\|` 创建 |

### 2.2 废弃警告（重要！）

以下旧 API **已废弃**，本章不会讲：

| 旧 API | 替代方案 |
|--------|---------|
| `LLMChain` | `prompt \| model \| parser` |
| `SimpleSequentialChain` | `chain1 \| chain2 \| chain3` |
| `SequentialChain` | `RunnableParallel` + `\|` |
| `RouterChain` | `RunnableBranch` |
| `TransformChain` | `RunnableLambda` |

如果你在老代码或旧教程中看到这些名字——用 LCEL 重写。

---

## 三、动手实验

### 3.1 实验 1：第一个管道 -- prompt | model | parser

**目标**：用 `|` 把三个组件串联起来，构建第一条链。

```python
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

# 构建链：prompt -> model -> 字符串解析
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个翻译助手，把内容翻译成{target_language}。"),
    ("human", "{text}"),
])

chain = prompt | model | StrOutputParser()

print("=" * 50)
print("实验 1：第一个 LCEL 管道")
print("=" * 50)

# 测试
test_cases = [
    {"target_language": "英文", "text": "人工智能正在改变世界。"},
    {"target_language": "日文", "text": "今天天气真好。"},
]

for case in test_cases:
    result = chain.invoke(case)
    print(f"[{case['target_language']}] {case['text']}")
    print(f"  -> {result}\n")

# 对比：不用 LCEL 的写法
print("--- 不用 LCEL 的等价写法 ---")
case = test_cases[0]
messages = prompt.invoke(case)
response = model.invoke(messages)
text = StrOutputParser().invoke(response)
print(f"结果: {text}")
```

**运行后观察**：
1. `prompt | model | StrOutputParser()` 定义了一条数据流——数据从左到右流经每个组件
2. `chain.invoke(case)` 一次调用完成全部三步骤——prompt 填充、模型推理、输出解析
3. `StrOutputParser()` 自动取出 `response.content`——你不需要手动写 `.content`
4. 管道中间的组件可以随时增删——加一个 `RunnableLambda`、加一个解析器，只需在 `|` 中插入

---

### 动手练习 1

**任务**：构建一条"邮件润色链"。用 ChatPromptTemplate 做 prompt，StrOutputParser 做输出解析。管道接受 `{tone}` 和 `{draft}` 两个变量，输出润色后的邮件。对比用 LCEL 和不用 LCEL 的代码量差异。

**提示**：参照实验 1 的管道结构，只需替换 prompt 模板内容。

---

### 3.2 实验 2：RunnableParallel -- 并行处理

**目标**：用 `RunnableParallel` 同时做翻译和摘要，两条分支真正并发执行。

```python
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

# 分支 1：翻译成英文
translate_chain = (
    ChatPromptTemplate.from_messages([
        ("system", "把以下内容翻译成英文，只输出翻译结果。"),
        ("human", "{text}"),
    ])
    | model
    | StrOutputParser()
)

# 分支 2：生成摘要
summary_chain = (
    ChatPromptTemplate.from_messages([
        ("system", "用一句话概括以下内容的要点，不超过30字。"),
        ("human", "{text}"),
    ])
    | model
    | StrOutputParser()
)

# 并行执行两条分支
parallel_chain = RunnableParallel(
    translation=translate_chain,
    summary=summary_chain,
)

print("=" * 50)
print("实验 2：RunnableParallel 并行处理")
print("=" * 50)

import time

text = """LangChain 是一个用于构建 LLM 应用的框架。它提供了 prompt 管理、
模型调用、输出解析、记忆系统、检索增强生成（RAG）和智能体（Agent）等功能。
LCEL 是其核心设计模式，用管道语法串联所有组件。"""

start = time.time()
result = parallel_chain.invoke({"text": text})
elapsed = time.time() - start

print(f"原文: {text[:50]}...")
print(f"\n翻译: {result['translation']}")
print(f"\n摘要: {result['summary']}")
print(f"\n耗时: {elapsed:.2f} 秒")
```

**运行后观察**：
1. `result` 是一个 dict，包含两个 key：`translation` 和 `summary`——对应并行分支的名称
2. 两个分支是**真正并发**执行的（不是串行），所以总耗时约等于较慢的那一个，而不是两者之和
3. `RunnableParallel` 的 key 可以是任意字符串——它就是输出 dict 的 key 名
4. 如果两个分支之间没有依赖关系，用 `RunnableParallel` 可以显著提升性能

---

### 动手练习 2

**任务**：用 `RunnableParallel` 构建一个"文章分析器"，输入一段文本，三个分支并行输出：
1. `sentiment`：情感分析（正面/负面/中性）
2. `keywords`：提取 3 个关键词
3. `length`：统计字数（用 RunnableLambda + `len()`，不需要调模型）

**提示**：前两个分支用 prompt | model | parser，第三个分支用 `RunnableLambda(lambda x: ...)` 包装纯 Python 函数。

---

### 3.3 实验 3：RunnableBranch -- 条件分支

**目标**：根据用户输入的语言，自动路由到不同的翻译目标。如果输入是中文 -> 翻英文，英文 -> 翻中文，日文 -> 翻英文。

```python
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

# 定义各条翻译链
chinese_to_english = (
    ChatPromptTemplate.from_template("把以下中文翻译成英文：{text}")
    | model
    | StrOutputParser()
)

english_to_chinese = (
    ChatPromptTemplate.from_template("把以下英文翻译成中文：{text}")
    | model
    | StrOutputParser()
)

default_translate = (
    ChatPromptTemplate.from_template("把以下内容翻译成英文：{text}")
    | model
    | StrOutputParser()
)

# 定义判断函数（这里简化：用规则判断，实际可用模型判断）
def is_chinese(text):
    """简单判断：是否包含中文"""
    return any('一' <= c <= '鿿' for c in text)

def is_english(text):
    """简单判断：是否全部为 ASCII"""
    return all(ord(c) < 128 for c in text if c.isalpha())

# 构建条件分支
branch_chain = RunnableBranch(
    (lambda x: is_chinese(x["text"]), chinese_to_english),
    (lambda x: is_english(x["text"]), english_to_chinese),
    default_translate,  # 兜底
)

print("=" * 50)
print("实验 3：RunnableBranch 条件分支")
print("=" * 50)

test_texts = [
    "人工智能正在改变世界。",
    "Artificial intelligence is changing the world.",
    "今日はいい天気ですね。",
]

for text in test_texts:
    result = branch_chain.invoke({"text": text})
    print(f"\n输入: {text}")
    print(f"输出: {result}")
```

**运行后观察**：
1. `RunnableBranch` 的语法：`RunnableBranch((条件1, 处理1), (条件2, 处理2), 默认处理)`
2. 条件函数接收完整的输入 dict（这里是 `{"text": "..."}`），返回 True/False
3. 第一个匹配的条件对应的分支被执行，后面的不再检查
4. 这是**规则驱动的路由**——生产环境中判断函数可以换成模型调用（例如先用模型判断语言再路由）

---

### 动手练习 3

**任务**：构建一个"客服分流"的条件分支链。根据输入内容判断：
- 如果包含"退款"、"退货"等关键词 -> 转退款处理链（system prompt 设定为退款专员）
- 如果包含"投诉"、"差评"等关键词 -> 转投诉处理链
- 其他情况 -> 转常规客服链

测试三种不同的输入，观察路由是否正确。

**提示**：用 `lambda x: "退款" in x["text"]` 这种简单规则做条件判断。

---

### 3.4 实验 4：RunnableLambda 插桩调试

**目标**：用 `RunnableLambda` 在管道中间插入 `print()` 语句，观察数据在管道中的流动。

```python
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

# 定义调试用的 Lambda
def log_step(step_name):
    """返回一个打印日志的 lambda 函数"""
    def _log(data):
        print(f"\n  [{step_name}] 数据类型: {type(data).__name__}")
        if isinstance(data, dict):
            for k, v in data.items():
                v_preview = str(v)[:50] if v else "(空)"
                print(f"  [{step_name}] {k}: {v_preview}")
        else:
            print(f"  [{step_name}] {str(data)[:80]}")
        return data  # 关键：必须返回原数据，让管道继续
    return _log

# 构建带插桩的链
chain = (
    ChatPromptTemplate.from_messages([
        ("system", "你是一个{role}。"),
        ("human", "{question}"),
    ])
    | RunnableLambda(log_step("1.prompt输出"))        # 第1个插桩点
    | model
    | RunnableLambda(log_step("2.model输出"))          # 第2个插桩点
    | StrOutputParser()
    | RunnableLambda(log_step("3.parser输出"))         # 第3个插桩点
)

print("=" * 50)
print("实验 4：RunnableLambda 插桩调试")
print("=" * 50)

result = chain.invoke({
    "role": "翻译助手",
    "question": "把'hello'翻译成中文",
})

print(f"\n最终结果: {result}")
```

**运行后观察**：
1. 第 1 个插桩点显示 `ChatPromptValue`——这是模板填充后的消息对象
2. 第 2 个插桩点显示 `AIMessage`——这是模型返回的完整对象（包含 metadata 等）
3. 第 3 个插桩点显示 `str`——这是 `StrOutputParser` 提取的纯文本
4. `RunnableLambda` 的核心规则：**接收一个输入，返回一个输出**。如果返回的恰好也是 dict/str，管道可以继续传递

---

### 动手练习 4

**任务**：在实验 1 的翻译管道中插入一个插桩点，打印 model 返回的 `usage_metadata`（token 用量）。提示：`RunnableLambda` 的 lambda 函数接收的是 `AIMessage` 对象，可以用 `data.usage_metadata` 获取用量信息。

---

### 3.5 实验 5：重试与容错

**目标**：掌握 `.with_retry()` 和 `.with_fallbacks()`，让链更健壮。

```python
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

# 构建一条链
chain = (
    ChatPromptTemplate.from_template("用一句话介绍{name}。")
    | model
    | StrOutputParser()
)

# 给链加 retry 和 fallback
robust_chain = chain.with_retry(
    stop_after_attempt=3,        # 最多重试 3 次
    wait_exponential_multiplier=1,  # 重试间隔倍增
)

print("=" * 50)
print("实验 5：重试与容错")
print("=" * 50)

# 正常调用
print("\n【正常调用】")
result = robust_chain.invoke({"name": "Python"})
print(f"结果: {result}")

# 演示 batch：批量调用
print("\n【批量调用】")
inputs = [
    {"name": "Python"},
    {"name": "JavaScript"},
    {"name": "Rust"},
]
results = robust_chain.batch(inputs)
for inp, res in zip(inputs, results):
    print(f"  {inp['name']}: {res[:40]}...")

# 演示 stream：流式输出
print("\n【流式输出】")
for chunk in chain.stream({"name": "Docker"}):
    print(chunk, end="", flush=True)
print()

# 演示 RunnablePassthrough
print("\n【RunnablePassthrough 透传】")
pass_chain = (
    {"name": RunnablePassthrough()}  # 直接把输入透传给 prompt 的 name 变量
    | chain
)
result = pass_chain.invoke("Kubernetes")
print(f"结果: {result}")
```

**运行后观察**：
1. `.invoke()` 单次调用——传入 dict，返回字符串
2. `.batch()` 批量调用——传入 list[dict]，返回 list[str]。内部会尽可能并行处理
3. `.stream()` 流式输出——一个 token 一个 token 地输出，适合需要实时反馈的场景
4. `RunnablePassthrough()` 不加工数据，只是透传——在 `{"name": RunnablePassthrough()}` 中，直接把整个输入（字符串 `"Kubernetes"`）赋给 `name` 字段
5. `.with_retry()` 是声明式的——不需要在代码中写 try/except 重试逻辑

---

### 动手练习 5

**任务**：构建一条"多轮翻译链"，综合运用本章所有知识：

1. 用 `RunnableParallel` 设计两个分支：一个翻译英文、一个翻译日文
2. 用 `RunnableLambda` 在每个分支后插桩打印 token 用量
3. 用 `.with_retry(stop_after_attempt=2)` 给链加重试
4. 用 `.batch()` 传入 3 段文本，一次批量处理

**提示**：先构建单条翻译链（带 retry），然后用 `RunnableParallel` 组合两条，再用插桩包裹。

---

## 四、小结

```
┌──────────────────────────────────────────────────────────────┐
│                      LCEL 核心组件                           │
├────────────────────┬─────────────────────────────────────────┤
│ | 管道操作符        │ 串联组件，数据从左到右流动               │
│ RunnableParallel   │ 真正并发，多分支同时执行                 │
│ RunnablePassthrough│ 透传数据，管道中的"透明玻璃"             │
│ RunnableLambda     │ 包装任意 Python 函数                     │
│ RunnableBranch     │ 条件路由，if/elif/else                   │
├────────────────────┼─────────────────────────────────────────┤
│ .invoke()          │ 单次调用                                 │
│ .batch()           │ 批量调用                                 │
│ .stream()          │ 流式输出                                 │
│ .with_retry()      │ 自动重试                                 │
│ .with_fallbacks()  │ 模型回退                                 │
│ .bind()            │ 预绑定参数                               │
└────────────────────┴─────────────────────────────────────────┘
```

**核心口诀**：
```
管道串联用竖线，数据从左流到右
并行分支 RunnableParallel，互不依赖就并发
条件路由 RunnableBranch，先匹配先执行
插桩调试 RunnableLambda，打印完返回原数据
流式批量一行换，invoke batch stream 任你选
重试回退链上加，声明式代码不写 try/catch
```

---

## 五、历史备注

以下 API 已在 LangChain 1.0 中废弃，不要再学：

```
LLMChain -> 用 prompt | model | parser 替代
SimpleSequentialChain -> 用 chain1 | chain2 替代
SequentialChain -> 用 RunnableParallel + | 替代
RouterChain -> 用 RunnableBranch 替代
TransformChain -> 用 RunnableLambda 替代
```

---

## 文件索引

| 文件 | 内容 |
|------|------|
| `LangChain-04-LCEL.md` | 本教程 |
| `LangChain-04-LCEL.html` | 飞书可复制版本 |
| `练习题.ipynb` | 本章练习题（Jupyter Notebook） |
| `练习题.html` | 练习题飞书可复制版本 |

---

> **下一步**：第5章《记忆系统》将深入对话历史管理——用 LCEL 构建带记忆的对话链。LCEL 是工具，记忆是应用。
