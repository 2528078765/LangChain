---
noteId: "13-structured-output"
tags: []
---

# LangChain 结构化输出

> 基于 LangChain 1.x+ / Python 3.14。使用 DeepSeek 作为模型提供商，`uv` 作为包管理器。本章聚焦**让模型返回可编程解析的 JSON 对象**，而非自由文本 -- 这是 LLM 应用从"聊天玩具"走向"工程组件"的关键一步。

---

## 一、为什么需要结构化输出

### 1.1 自由文本的困境

调用 LLM 返回一段文字很简单，但工程中你需要：

| 场景 | 需要的不是 | 需要的是 |
|------|-----------|---------|
| 电影评价分析 | "这部电影不错，7分" | `{"title": "...", "rating": 7, "genre": "..."}` |
| 简历解析 | "张三，3年经验..." | `{"name": "...", "years": 3, "skills": [...]}` |
| 客服分流 | "建议转人工" | `{"action": "transfer", "department": "billing"}` |

**自由文本不稳定** -- 换一个模型、换一个 prompt 措辞，格式就可能变化。工程系统需要**可预测的数据结构**。

### 1.2 四种结构化方案对比

| 方案 | 原理 | 可靠性 | 难度 |
|------|------|--------|------|
| `with_structured_output()` | 模型原生 function calling / JSON mode | 最高 | 低 |
| `PydanticOutputParser` | Prompt 指导 + 解析 + 重试 | 中高 | 中 |
| `JsonOutputParser` | Prompt 指导输出 JSON + 简单解析 | 中 | 低 |
| 正则/手工提取 | 自己写正则匹配 | 低 | 高 |

**一句话建议**：`with_structured_output()` > `PydanticOutputParser` > `JsonOutputParser` > 正则提取。

---

## 二、核心方案一：with_structured_output()

### 2.1 原理

`model.with_structured_output()` 底层调用模型的 **native function calling**（或 JSON mode），让模型直接返回符合 JSON Schema 的结果。这是最可靠的方式，因为格式约束发生在模型推理层面，而非后处理。

### 2.2 三步使用法

```python
# 第1步：用 Pydantic BaseModel 定义输出结构
class MovieReview(BaseModel):
    title: str = Field(description="电影名称")
    rating: float = Field(description="评分，1-10")
    genre: str = Field(description="电影类型")
    summary: str = Field(description="一句话评价")

# 第2步：创建结构化模型
structured_model = model.with_structured_output(MovieReview)

# 第3步：调用（返回 Pydantic 对象，不是字符串！）
result = structured_model.invoke("评价一下电影《肖申克的救赎》")
print(result.title)   # 点号访问字段
print(result.rating)
```

---

## 三、动手实验 1：with_structured_output 基础

**目标**：用 Pydantic 定义电影评价 Schema，调用结构化模型获取 JSON 结果。

```python
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import List, Optional

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

# ============================================================
# 第1步：定义输出 Schema
# ============================================================
class MovieReview(BaseModel):
    """电影评价结构化输出"""
    title: str = Field(description="电影名称")
    rating: float = Field(description="评分，1.0-10.0，保留一位小数")
    genre: str = Field(description="电影类型，如科幻、剧情、动作等")
    pros: List[str] = Field(description="优点列表，至少2条")
    cons: List[str] = Field(description="缺点列表，至少1条")
    summary: str = Field(description="一句话总体评价")

# ============================================================
# 第2步：创建结构化模型
# ============================================================
structured_model = model.with_structured_output(MovieReview)

print("=" * 50)
print("实验 1：with_structured_output 基础")
print("=" * 50)

# ============================================================
# 第3步：调用 -- 返回的是 Pydantic 对象
# ============================================================
result = structured_model.invoke("请评价电影《肖申克的救赎》")

print(f"\n类型: {type(result)}")
print(f"是否 Pydantic: {isinstance(result, BaseModel)}")
print(f"\n电影名: {result.title}")
print(f"评分:   {result.rating}")
print(f"类型:   {result.genre}")
print(f"优点:   {result.pros}")
print(f"缺点:   {result.cons}")
print(f"总结:   {result.summary}")

# 可以 .model_dump() 转为 dict
import json
print(f"\nJSON 格式:\n{json.dumps(result.model_dump(), ensure_ascii=False, indent=2)}")
```

**运行后观察**：
1. `result` 是 `MovieReview` 实例，不是字符串 -- 可以 `result.title` 直接访问字段
2. `model_dump()` 可以转成 dict，方便序列化存入数据库或返回前端
3. 模型严格遵守 Schema -- 即使 prompt 没有明确要求"用 JSON 回答"，模型也会输出符合结构的数据
4. 类型安全 -- `rating` 是 float，`pros` 是 list，不需要手动类型转换

---

## 四、动手实验 2：嵌套 Schema + 可选字段

**目标**：定义包含嵌套对象的 Schema，处理可选字段和枚举类型。

```python
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import List, Optional
from enum import Enum

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

# ============================================================
# 定义枚举和嵌套结构
# ============================================================
class Sentiment(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"

class Address(BaseModel):
    """地址结构"""
    country: str = Field(description="国家")
    city: str = Field(description="城市")
    street: Optional[str] = Field(default=None, description="街道，可能没有")

class Person(BaseModel):
    """人物信息卡"""
    name: str = Field(description="姓名")
    age: int = Field(description="年龄")
    address: Address = Field(description="地址信息")
    skills: List[str] = Field(description="技能列表")
    sentiment: Sentiment = Field(description="对这个人的整体感觉")

# ============================================================
# 创建结构化模型并调用
# ============================================================
structured_model = model.with_structured_output(Person)

print("=" * 50)
print("实验 2：嵌套 Schema")
print("=" * 50)

# 模拟简历解析场景
resume_text = """
张三，28岁，现居中国北京市朝阳区。精通 Python、SQL、Docker。
为人勤奋踏实，团队合作能力强，是一个很靠谱的工程师。
"""

result = structured_model.invoke(f"从以下简历中提取人物信息：\n{resume_text}")

print(f"\n姓名: {result.name}")
print(f"年龄: {result.age}")
print(f"国家: {result.address.country}")
print(f"城市: {result.address.city}")
print(f"街道: {result.address.street}")
print(f"技能: {result.skills}")
print(f"情感: {result.sentiment}")

# 完整 JSON
import json
print(f"\n完整 JSON:\n{json.dumps(result.model_dump(), ensure_ascii=False, indent=2)}")
```

**运行后观察**：
1. 嵌套对象自动解析 -- `result.address.city` 直接访问子级字段
2. `Optional[str]` 字段正确处理 -- 没有街道信息时返回 `None`
3. `Enum` 约束输出值 -- `sentiment` 只能是 `"positive"` / `"negative"` / `"neutral"` 之一
4. 复杂结构也能稳定输出 -- 不需要写复杂的解析代码

---

## 五、动手实验 3：Output Parser 大对比

**目标**：对比四种解析方式的用法和可靠性。

```python
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import (
    StrOutputParser,
    JsonOutputParser,
    PydanticOutputParser,
    CommaSeparatedListOutputParser,
)
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import json

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

# ============================================================
# 定义 Schema（PydanticOutputParser 用）
# ============================================================
class BookInfo(BaseModel):
    title: str = Field(description="书名")
    author: str = Field(description="作者")
    year: int = Field(description="出版年份")
    tags: list[str] = Field(description="标签列表")

# ============================================================
# 准备 Parser
# ============================================================
pydantic_parser = PydanticOutputParser(pydantic_object=BookInfo)
json_parser = JsonOutputParser()
str_parser = StrOutputParser()
csv_parser = CommaSeparatedListOutputParser()

print("=" * 50)
print("实验 3：四种 Parser 对比")
print("=" * 50)

# 共同输入
input_text = "请介绍《三体》这本书的信息"

# ============================================================
# 方案 1：with_structured_output（最推荐）
# ============================================================
print("\n--- 方案 1：with_structured_output ---")
structured_model = model.with_structured_output(BookInfo)
result1 = structured_model.invoke(input_text)
print(f"类型: {type(result1).__name__}")
print(f"书名: {result1.title}, 作者: {result1.author}, 年份: {result1.year}")
print(f"标签: {result1.tags}")

# ============================================================
# 方案 2：PydanticOutputParser
# ============================================================
print("\n--- 方案 2：PydanticOutputParser ---")
format_instructions = pydantic_parser.get_format_instructions()
prompt = f"{input_text}\n\n请按以下格式返回：\n{format_instructions}"
response = model.invoke(prompt)
try:
    result2 = pydantic_parser.parse(response.content)
    print(f"书名: {result2.title}, 作者: {result2.author}")
except Exception as e:
    print(f"解析失败: {e}")

# ============================================================
# 方案 3：JsonOutputParser
# ============================================================
print("\n--- 方案 3：JsonOutputParser ---")
format_instructions = json_parser.get_format_instructions()
prompt = f"{input_text}\n\n{format_instructions}"
response = model.invoke(prompt)
try:
    result3 = json_parser.parse(response.content)
    print(f"类型: {type(result3).__name__}")  # dict
    print(f"数据: {result3}")
except Exception as e:
    print(f"解析失败: {e}")

# ============================================================
# 方案 4：CommaSeparatedList（简单场景）
# ============================================================
print("\n--- 方案 4：CommaSeparatedListOutputParser ---")
format_instructions = csv_parser.get_format_instructions()
prompt = f"列出5本经典科幻小说书名。\n{format_instructions}"
response = model.invoke(prompt)
result4 = csv_parser.parse(response.content)
print(f"结果: {result4}")

# ============================================================
# 对比总结
# ============================================================
print("\n" + "=" * 50)
print("对比总结")
print("=" * 50)
print("with_structured_output:  Pydantic 对象，类型安全，最推荐")
print("PydanticOutputParser:    Pydantic 对象，需写 prompt")
print("JsonOutputParser:        dict 对象，简单场景")
print("CommaSeparatedList:      列表，简单枚举场景")
```

**运行后观察**：
1. `with_structured_output` 返回强类型 Pydantic 对象，代码提示友好
2. `PydanticOutputParser` 需要在 prompt 里拼接格式说明，多一步操作
3. `JsonOutputParser` 返回普通 dict，没有类型校验
4. `CommaSeparatedList` 只适用于"列几个东西"这种简单场景

---

## 六、动手实验 4：OutputFixingParser -- 错误修复

**目标**：当模型输出格式不规范时，用 `OutputFixingParser` 自动修复。

```python
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import PydanticOutputParser, OutputFixingParser
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

class ContactInfo(BaseModel):
    name: str = Field(description="姓名")
    phone: str = Field(description="电话号码，格式 xxxx-xxxxxxx")
    email: str = Field(description="邮箱地址")
    age: int = Field(description="年龄")

parser = PydanticOutputParser(pydantic_object=ContactInfo)

# ============================================================
# 故意制造错误格式的输出
# ============================================================
# 一个"不标准"的回复：age 是字符串 "二十八" 而不是整数
bad_output = """
{
    "name": "李四",
    "phone": "1234-5678901",
    "email": "lisi@example.com",
    "age": "二十八"
}
"""

print("=" * 50)
print("实验 4：OutputFixingParser 修复")
print("=" * 50)

# 不用 Fixing Parser -- 会失败
print("\n--- 直接解析（会报错）---")
try:
    result = parser.parse(bad_output)
    print(f"成功: {result}")
except Exception as e:
    print(f"解析失败: {type(e).__name__}: {e}")

# 用 OutputFixingParser -- 自动修复
print("\n--- OutputFixingParser 修复 ---")
fixing_parser = OutputFixingParser.from_llm(
    parser=parser,
    llm=model,
)
try:
    result = fixing_parser.parse(bad_output)
    print(f"修复成功！")
    print(f"  姓名: {result.name}")
    print(f"  电话: {result.phone}")
    print(f"  邮箱: {result.email}")
    print(f"  年龄: {result.age} (类型: {type(result.age).__name__})")
except Exception as e:
    print(f"修复也失败: {e}")

print(f"\n原理：OutputFixingParser 解析失败时，会把原始输出+错误信息一起发给 LLM，让它重新生成正确格式。")
```

**运行后观察**：
1. 直接 parse 时 `"二十八"` 无法转 int，抛出 `ValidationError`
2. `OutputFixingParser` 将错误结果交给 LLM 修复，LLM 理解语义后把 `"二十八"` 转成了 `28`
3. 适合处理"模型偶尔不听话"的场景，但不是银弹 -- 严重格式错误也可能修复失败

---

## 动手练习

**练习 1**：定义一个 `Recipe` Pydantic 模型，包含 `dish_name`、`ingredients`（列表）、`steps`（列表）、`cooking_time`（整数，分钟）、`difficulty`（枚举：easy/medium/hard）。用 `with_structured_output` 让模型生成一道"宫保鸡丁"的菜谱。

**练习 2**：使用 `OutputFixingParser` 包裹 `PydanticOutputParser`，构造一个故意缺少必填字段 `email` 的 JSON，观察修复效果。

**练习 3**：对比 `with_structured_output` + 流式输出：能否在流式过程中逐步解析 JSON？写一段代码尝试。

---

## 总结

```
┌──────────────────────────────────────────────────────────────┐
│                      结构化输出方案选择                       │
├─────────────────────────┬────────────────────────────────────┤
│ with_structured_output  │ 最推荐！原生 function calling      │
│ PydanticOutputParser    │ 传统方案，需手动拼 prompt           │
│ JsonOutputParser        │ 轻量方案，返回 dict 无类型校验      │
│ CommaSeparatedList      │ 极简场景：列举几个东西              │
│ OutputFixingParser      │ 容错方案：包一层自动修复            │
│ RetryOutputParser       │ 重试方案：失败后自动重试            │
└─────────────────────────┴────────────────────────────────────┘
```

**核心口诀**：
- 能结构化就结构化 -- `with_structured_output()` 是首选
- Pydantic 定义 Schema -- 类型安全、代码提示、自动校验
- 嵌套 + 枚举 + Optional -- Pydantic 全支持
- 容错 -- `OutputFixingParser` 包一层，失败后 LLM 自修复

---

## 文件索引

| 文件 | 内容 |
|------|------|
| `LangChain-13-结构化输出.md` | 本教程 |
| `LangChain-13-结构化输出.html` | 飞书可复制版本 |
| `练习题.ipynb` | 本章练习题（Jupyter Notebook） |
| `练习题.html` | 练习题飞书可复制版本 |

---

> **下一步**：第14章《部署与最佳实践》将学习如何用 LangServe 把 chain 部署成 REST API、成本控制、缓存策略、LangSmith 追踪等工程化技能。
