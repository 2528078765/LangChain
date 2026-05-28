---
noteId: "prompt-chapter-03"
tags: []
---

# LangChain 提示词

> 基于 LangChain 1.x+ / Python 3.14。本章深入提示词工程——PromptTemplate 与 ChatPromptTemplate 的选择、Few-shot 学习、MessagesPlaceholder 的历史管理、语义相似度示例选择器。掌握这些能力后，你就能构建**可复用、高质量、上下文感知**的 prompt 系统。

---

## 一、为什么需要模板引擎

### 1.1 硬编码 prompt 的噩梦

```python
# 直接拼接字符串——你能维护吗？
name = "张三"
topic = "人工智能"
response = model.invoke(f"你是一个{name}的助手，请用通俗的语言解释{topic}，字数不超过200字。")
```

当项目有 50 个不同的 prompt 时，这段代码的问题全面暴露：

| 痛点 | 说明 |
|------|------|
| 无法复用 | 每次都要手写 f-string，容易写错变量名 |
| 无法版本管理 | prompt 散落在代码各处，想统一修改格式几乎不可能 |
| 无类型安全 | 拼错变量名没有提示，运行时才发现 |
| 无部分填充 | 不能"先填一部分，剩下的后面再填" |
| 无法做 Few-shot | 没有示例选择器，手动管理示例列表很痛苦 |
| 多轮对话混乱 | 手动管理 SystemMessage + 历史消息 + 新消息，代码很快就变成面条 |

**LangChain Prompt 模板解决的就是这些问题**——它不是简单的字符串替换，而是**结构化的 prompt 构建器**。

### 1.2 两种模板的选择

| 特性 | PromptTemplate | ChatPromptTemplate |
|------|---------------|-------------------|
| 输出格式 | 纯字符串 | 消息列表（SystemMessage + HumanMessage 等） |
| 适用场景 | 旧模型（只接受字符串）、单轮调用 | **新项目首选**，所有聊天模型 |
| 多角色支持 | 不支持 | 支持 System/Human/AI 多角色 |
| 历史插入 | 手写 | MessagesPlaceholder 自动占位 |

**选择标准**：新项目统一用 `ChatPromptTemplate`。`PromptTemplate` 仅在需要输出纯字符串时使用。

---

## 二、核心抽象：ChatPromptTemplate

### 2.1 关键 API

**位置**：`langchain_core.prompts`

| API | 用途 | 示例 |
|-----|------|------|
| `ChatPromptTemplate.from_messages()` | 从消息列表构建模板 | 直接指定 System + Human 消息 |
| `ChatPromptTemplate.from_template()` | 从单字符串快速构建 | 等同于 `from_messages([HumanMessagePromptTemplate.from_template()])` |
| `.invoke()` / `.format()` | 填充变量 | `chain.invoke({"name": "张三"})` |
| `.partial()` | 部分填充 | `template.partial(language="中文")` |
| `MessagesPlaceholder` | 为历史消息预留位置 | `MessagesPlaceholder("history")` |

### 2.2 废弃警告

- `PromptTemplate.from_template()` 仍然可用，但新项目优先用 `ChatPromptTemplate`
- 直接用 `model.invoke()` + f-string 在 Demo 中可以，但在工程中不可接受

---

## 三、动手实验

### 3.1 实验 1：ChatPromptTemplate 翻译助手

**目标**：用 ChatPromptTemplate 构建一个可复用的翻译模板，支持切换目标语言。

```python
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

# 构建翻译模板
translation_template = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的翻译助手。只翻译，不回答问题。"),
    ("human", "把以下内容翻译成{target_language}：\n\n{content}")
])

print("=" * 50)
print("实验 1：翻译模板")
print("=" * 50)

# 测试不同目标语言
test_cases = [
    {"target_language": "英文", "content": "人工智能正在改变世界。"},
    {"target_language": "日文", "content": "今天天气真好。"},
    {"target_language": "法文", "content": "知识就是力量。"},
]

for case in test_cases:
    messages = translation_template.invoke(case)
    response = model.invoke(messages, temperature=0)
    print(f"[{case['target_language']}] {case['content']}")
    print(f"  -> {response.content.strip()}\n")
```

**运行后观察**：
1. `.invoke()` 返回的消息列表已经填充好变量——SystemMessage 的 content 不变，HumanMessage 中的 `{target_language}` 和 `{content}` 被替换
2. `temperature=0` 确保翻译一致——每次同样的输入得到同样的输出
3. 同一个模板可以用于任意目标语言——只需改变 `target_language` 参数

---

### 动手练习 1

**任务**：构建一个"邮件润色"模板。SystemMessage 指定角色（专业的商务邮件写作助手），HumanMessage 接收 `{tone}`（风格：正式/友好/简洁）和 `{draft}`（原始草稿）。测试三种风格的润色效果。

**提示**：参考实验 1，只需修改 SystemMessage 内容和 HumanMessage 模板中的变量名。

---

### 3.2 实验 2：Few-shot 示例学习

**目标**：给模型 3 个示例，让它学会反义词生成的固定输出格式。

```python
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

# 准备 Few-shot 示例
examples = [
    {"input": "大", "output": "反义词：小"},
    {"input": "快", "output": "反义词：慢"},
    {"input": "开心", "output": "反义词：悲伤"},
]

# 构建示例模板
example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("ai", "{output}"),
])

# 构建 Few-shot 提示词
few_shot_prompt = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    examples=examples,
)

# 组合成完整模板
final_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个反义词词典。严格按格式回复：反义词：<答案>"),
    few_shot_prompt,
    ("human", "{word}"),
])

print("=" * 50)
print("实验 2：Few-shot 示例学习")
print("=" * 50)

# 测试：要求相同格式输出
test_words = ["黑暗", "勇敢", "美丽"]

for word in test_words:
    messages = final_prompt.invoke({"word": word})
    response = model.invoke(messages, temperature=0)
    print(f"输入: {word} -> {response.content.strip()}")

# 观察：没有示例时的输出对比
print("\n--- 对照组：无 Few-shot ---")
plain_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个反义词词典。"),
    ("human", "{word}"),
])
for word in test_words[:2]:
    messages = plain_prompt.invoke({"word": word})
    response = model.invoke(messages, temperature=0)
    print(f"输入: {word} -> {response.content.strip()}")
```

**运行后观察**：
1. Few-shot 组的输出严格遵循"反义词：XX"格式——示例是最好的格式约束
2. 对照组虽然也给了反义词，但格式自由——可能带额外的解释文字
3. Few-shot 的本质：用**示例代替指令**，模型通过模仿来学会输出格式
4. `temperature=0` 确保 Few-shot 示例的效果稳定

---

### 动手练习 2

**任务**：构建一个 Few-shot 情感分析模板。准备 3 个示例，格式为：
- 输入："这家餐厅的服务太差了" -> 输出："负面 | 关键词：服务"
- 输入："产品质量非常好" -> 输出："正面 | 关键词：质量"
- 输入："物流速度还行吧" -> 输出："中性 | 关键词：物流"

然后测试 3 条新评论，观察模型是否学会了统一的输出格式。

**提示**：参考实验 2 的 `FewShotChatMessagePromptTemplate` 用法。

---

### 3.3 实验 3：语义相似度示例选择器

**目标**：当示例很多时，用 `SemanticSimilarityExampleSelector` 自动选最相关的示例，避免把所有示例都塞进 prompt。

```python
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_core.example_selectors import SemanticSimilarityExampleSelector
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

# 准备大量示例
examples = [
    {"input": "这电影太烂了，浪费钱", "output": "负面"},
    {"input": "剧情很精彩，推荐", "output": "正面"},
    {"input": "服务态度很差", "output": "负面"},
    {"input": "物流很快，包装完好", "output": "正面"},
    {"input": "味道一般，还行吧", "output": "中性"},
    {"input": "客服态度特别好", "output": "正面"},
    {"input": "质量太差，用了两天就坏了", "output": "负面"},
]

# 构建语义选择器
example_selector = SemanticSimilarityExampleSelector.from_examples(
    examples,
    embeddings=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2"),
    vectorstore_cls=InMemoryVectorStore,
    k=2,  # 只选最相关的 2 个示例
)

# 构建示例模板
example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("ai", "{output}"),
])

# 构建 Few-shot 提示词（带选择器）
few_shot_prompt = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    example_selector=example_selector,
)

final_prompt = ChatPromptTemplate.from_messages([
    ("system", "判断情感倾向，只回复：正面 / 负面 / 中性"),
    few_shot_prompt,
    ("human", "{input}"),
])

print("=" * 50)
print("实验 3：语义相似度示例选择器")
print("=" * 50)

# 测试：输入与哪个示例最相似？
test_inputs = [
    "这个产品简直是垃圾",
    "快递员态度超好，下次还在这买",
    "吃了一次，没什么特别的",
]

for test in test_inputs:
    # 查看选了哪些示例
    selected = example_selector.select_examples({"input": test})
    print(f"\n输入: {test}")
    print(f"  选中的示例:")
    for s in selected:
        print(f"    [{s['output']}] {s['input']}")

    # 实际调用
    messages = final_prompt.invoke({"input": test})
    response = model.invoke(messages, temperature=0)
    print(f"  结果: {response.content.strip()}")
```

**运行后观察**：
1. 语义选择器不是随机选——它会根据向量相似度找到与当前输入最相关的示例
2. `k=2` 控制每个请求选几个示例——示例越多上下文越长（token 消耗越多），通常 2~5 个就够
3. `HuggingFaceEmbeddings` 负责将文本转为向量——这是选择器的"语义理解"引擎
4. 你不需要手动写规则决定"这个输入应该配哪个示例"——选择器自动完成

---

### 动手练习 3

**任务**：把动手练习 2 的情感分析示例从 3 个扩展到 8 个（覆盖不同领域：餐饮、电商、旅游、影视等），用语义选择器只选最相关的 2 个示例。观察不同类型的评论（餐饮 vs 电商）是否被匹配到了领域相关的示例。

**提示**：参考实验 3，替换 `examples` 列表。注意 `k` 参数控制选择数量。

---

### 3.4 实验 4：MessagesPlaceholder —— 聊天历史管理

**目标**：用 `MessagesPlaceholder` 在模板中预留位置，手动插入历史消息，为第5章的记忆系统做铺垫。

```python
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

# 构建带历史占位符的模板
chat_template = ChatPromptTemplate.from_messages([
    ("system", "你是一个友好的助手，回答简洁，不超过两句话。"),
    MessagesPlaceholder("history"),  # 历史消息会插入到这里
    ("human", "{input}"),
])

print("=" * 50)
print("实验 4：MessagesPlaceholder 聊天历史")
print("=" * 50)

# 模拟多轮对话历史
conversation_history = []

print("\n--- 第 1 轮（无历史）---")
messages = chat_template.invoke({
    "history": conversation_history,
    "input": "你好，我叫张三，我喜欢编程。"
})
response = model.invoke(messages)
print(f"AI: {response.content.strip()}")

# 把本轮对话加入历史
conversation_history.append(HumanMessage("你好，我叫张三，我喜欢编程。"))
conversation_history.append(AIMessage(response.content))

print("\n--- 第 2 轮（有历史）---")
messages = chat_template.invoke({
    "history": conversation_history,
    "input": "你还记得我叫什么吗？我喜欢什么？"
})
response = model.invoke(messages)
print(f"AI: {response.content.strip()}")

# 查看传给模型的消息列表
print(f"\n--- 第 2 轮模型看到的消息结构 ---")
for i, msg in enumerate(messages):
    role_tag = f"[{msg.type}]"
    preview = msg.content[:50] if msg.content else "(空)"
    print(f"  {i+1}. {role_tag} {preview}")
```

**运行后观察**：
1. `MessagesPlaceholder("history")` 在最终的消息列表中会被替换为 `history` 变量中传入的消息列表
2. 第 2 轮调用时，模型看到了第 1 轮的历史——所以能"记住"用户的名字和爱好
3. 这是 LangChain 记忆系统的核心机制——模板中预留位置，运行时插入历史
4. 手动维护 `conversation_history` 列表比较繁琐——第5章会介绍自动化的记忆组件

---

### 动手练习 4

**任务**：基于实验 4 的模板，实现一个简单的交互式对话程序。要求：
1. 维护一个 `conversation_history` 列表
2. 每轮对话后追加 HumanMessage 和 AIMessage 到历史
3. 输入 `/history` 时打印目前历史中有几轮对话
4. 输入 `/forget` 时清空历史

**提示**：参考实验 4 的消息追加逻辑，在 while 循环中手动管理 `conversation_history`。

---

## 四、总结回顾

```
┌──────────────────────────────────────────────────────────────┐
│                    Prompt 构建四层金字塔                      │
├─────────────────┬────────────────────────────────────────────┤
│ 基础模板         │ ChatPromptTemplate.from_messages()         │
│                  │ → System/Human/Assistant 角色化管理        │
├─────────────────┼────────────────────────────────────────────┤
│ Few-shot 学习   │ FewShotChatMessagePromptTemplate            │
│                  │ → 用示例教模型格式                          │
├─────────────────┼────────────────────────────────────────────┤
│ 示例选择器       │ SemanticSimilarityExampleSelector          │
│                  │ → 海量示例中自动选最相关的                  │
├─────────────────┼────────────────────────────────────────────┤
│ 历史管理         │ MessagesPlaceholder                        │
│                  │ → 为多轮对话预留历史位置                    │
└─────────────────┴────────────────────────────────────────────┘
```

**核心口诀**：
```
模板分离代码与提示，variable 替换不硬拼
Few-shot 用示例教格式，三五个就有效果
示例多了用选择器，语义相似自动挑
历史占位 MessagesPlaceholder，多轮对话靠它撑
```

---

## 文件索引

| 文件 | 内容 |
|------|------|
| `LangChain-03-提示词.md` | 本教程 |
| `LangChain-03-提示词.html` | 飞书可复制版本 |
| `练习题.ipynb` | 本章练习题（Jupyter Notebook） |
| `练习题.html` | 练习题飞书可复制版本 |

---

> **下一步**：第4章《LCEL》是全书最重要的一章——用 `|` 管道语法构建处理链。掌握了 Prompt 模板，下一步是学会用链式调用组合所有组件。
