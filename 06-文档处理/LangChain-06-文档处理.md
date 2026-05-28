---
noteId: "6b8f9e12abc123def456"
tags: []

---

# LangChain 文档处理

> 基于 LangChain 1.x+ / Python 3.14。使用 DeepSeek 作为模型提供商，`uv` 作为包管理器。本章学习文档加载与文本分割——理解 chunk 设计对 RAG 质量的决定性影响。

---

## 一、为什么需要文档处理

### 1.1 LLM 的"知识边界"问题

LLM 训练数据有截止日期，且不包含你的私有文档。要让 LLM 回答"公司内部政策是什么"或"这份 PDF 合同第 3 条怎么理解"，你必须把文档内容放进 prompt。

但这面临三个约束：

| 约束 | 说明 |
|------|------|
| 上下文窗口有限 | 一本书 20 万字，GPT-4 窗口 128K tokens，DeepSeek 64K tokens——大文档装不下 |
| 成本与延迟 | 每次调用把整本书塞进 prompt，token 开销巨大，响应变慢 |
| 信息密度 | 用户问题通常只和文档中某几个段落相关，全量输入是噪音 |

**文档处理的核心任务**：把大文档切成小块（chunk），只把相关的块送给 LLM。

### 1.2 文档处理的三大步骤

```
原始文档 → [加载] → Document 对象 → [分割] → List[Document] → [向量化存储] → 可检索
```

- **加载（Loader）**：从 PDF / CSV / Web / Markdown 等读取原始内容，转成 `Document` 对象
- **分割（Splitter）**：按语义边界把长文档切分成 chunks
- **向量化存储**：将 chunks 转为向量存入数据库（第 7 章）

本章聚焦前两步，第 7 章讲第三步。

---

## 二、Document 对象

### 2.1 基本结构

`Document` 是 LangChain 中所有文档的统一表示。它只有两个属性：

```python
from langchain_core.documents import Document

doc = Document(
    page_content="这是文档的正文内容",
    metadata={"source": "file.txt", "page": 1, "author": "张三"}
)
```

| 属性 | 类型 | 说明 |
|------|------|------|
| `page_content` | `str` | 文档的正文内容——这是会被 embedding 和检索的部分 |
| `metadata` | `dict` | 元数据：来源、页码、作者、标题等——用于过滤和溯源 |

**关键认知**：`page_content` 决定"能否被搜到"，`metadata` 决定"搜到后能否定位回原文"。

### 2.2 动手实验 1：理解 Document 对象

**目标**：手动创建 Document 对象，观察其结构，并用 model 基于 Document 回答。

```python
from langchain_core.documents import Document
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

print("=" * 50)
print("实验 1：理解 Document 对象")
print("=" * 50)

# 创建几个 Document
docs = [
    Document(
        page_content="LangChain 是一个用于构建 LLM 应用的编排框架，支持 Python 和 JavaScript。",
        metadata={"source": "langchain_intro.txt", "chapter": "1"}
    ),
    Document(
        page_content="DeepSeek 是一个国产大模型，支持 64K 上下文窗口，性价比极高。",
        metadata={"source": "deepseek_intro.txt", "chapter": "2"}
    ),
    Document(
        page_content="RAG（检索增强生成）是当前最主流的 LLM 应用架构，通过检索外部文档来增强模型回答。",
        metadata={"source": "rag_overview.txt", "chapter": "3"}
    ),
]

print("\n【Document 对象结构】")
for i, doc in enumerate(docs):
    print(f"\nDoc {i+1}:")
    print(f"  page_content (前50字): {doc.page_content[:50]}...")
    print(f"  metadata: {doc.metadata}")
    print(f"  类型: {type(doc)}")

# 将 Document 的内容拼接为上下文，让模型回答
print("\n" + "=" * 50)
print("测试：让模型基于 Document 内容回答问题")
print("=" * 50)

context = "\n".join([f"- {doc.page_content}" for doc in docs])

question = "LangChain 和 DeepSeek 分别是什么？它们之间有什么关系？"
prompt_text = f"""请基于以下信息回答问题。如果信息不足，就说"信息不足"。

已知信息：
{context}

问题：{question}"""

response = model.invoke(prompt_text)
print(f"\n问题：{question}")
print(f"回答：{response.content}")
```

**运行后观察**：
1. `Document` 是一个简单的数据类，核心就是 `page_content` + `metadata`
2. 手动拼接 Document 内容到 prompt 可以实现简单的"基于文档回答"
3. 但这种方式很原始——如果你有 1000 个 Document，不能全塞进去。这正是 RAG 要解决的问题

---

## 三、文档加载器

### 3.1 加载器一览

LangChain 内置了上百种加载器，以下是开发中最常用的：

| 加载器 | 用途 | 安装 |
|--------|------|------|
| `TextLoader` | 加载纯文本 `.txt` | 内置 |
| `CSVLoader` | 加载 CSV 表格 | 内置 |
| `PyPDFLoader` | 加载 PDF | `uv add pypdf` |
| `WebBaseLoader` | 加载网页文章 | `uv add langchain_community` |
| `DirectoryLoader` | 批量加载文件夹 | 内置 |

### 3.2 动手实验 2：多种加载器对比

**目标**：用不同加载器加载不同格式的文件，观察返回的 Document 对象差异。

由于加载真实文件依赖具体路径，本实验用**文本内容直接模拟**不同格式的加载结果，让你在无需文件的情况下理解加载器的行为。

```python
from langchain_core.documents import Document

print("=" * 50)
print("实验 2：模拟不同加载器的输出")
print("=" * 50)

# 模拟 TextLoader 的输出——整个文件内容为 1 个 Document
print("\n【TextLoader 模拟】整个 txt 文件 → 1 个 Document")
text_doc = Document(
    page_content="第一行内容\n第二行内容\n第三行内容\n这是第四行",
    metadata={"source": "example.txt"}
)
print(f"  page_content: {text_doc.page_content}")
print(f"  metadata: {text_doc.metadata}")

# 模拟 CSVLoader 的输出——每行 1 个 Document
print("\n【CSVLoader 模拟】CSV 每行 → 1 个 Document")
import csv
import io

csv_data = "姓名,年龄,城市\n张三,28,北京\n李四,32,上海\n王五,25,深圳"
reader = csv.DictReader(io.StringIO(csv_data))
for row in reader:
    doc = Document(
        page_content=f"姓名: {row['姓名']}, 年龄: {row['年龄']}, 城市: {row['城市']}",
        metadata={"source": "users.csv", "row": row}
    )
    print(f"  page_content: {doc.page_content}")

# 模拟 PyPDFLoader 的输出——每页 1 个 Document
print("\n【PyPDFLoader 模拟】PDF 每页 → 1 个 Document")
pdf_docs = [
    Document(
        page_content=f"这是第 {i} 页的内容。本页介绍了关于主题 {chr(65+i)} 的详细信息...",
        metadata={"source": "report.pdf", "page": i}
    )
    for i in range(1, 4)
]
for doc in pdf_docs:
    print(f"  page {doc.metadata['page']}: {doc.page_content[:50]}...")

# 模拟 WebBaseLoader 的输出——网页文章 → 1 个 Document
print("\n【WebBaseLoader 模拟】网页 → 1 个 Document")
web_doc = Document(
    page_content="这是一篇从网页加载的技术文章，标题为'深入理解 LLM 推理优化'...",
    metadata={"source": "https://example.com/article", "title": "深入理解 LLM 推理优化"}
)
print(f"  title: {web_doc.metadata.get('title')}")
print(f"  source: {web_doc.metadata.get('source')}")
print(f"  content 前50字: {web_doc.page_content[:50]}...")
```

### 3.3 动手实验 2b：加载真实文件

如果你有真实文件，可以运行以下代码。把文件路径替换为你本机的实际路径。

```python
from langchain_community.document_loaders import TextLoader

# 加载文本文件
loader = TextLoader("path/to/your/file.txt", encoding="utf-8")
docs = loader.load()
print(f"加载了 {len(docs)} 个 Document")
print(f"内容前 100 字：{docs[0].page_content[:100]}")
```

> **注意**：`PyPDFLoader` 需要 `pip install pypdf`，`WebBaseLoader` 需要 `pip install langchain_community`。

---

## 四、文本分割器

### 4.1 为什么需要分割 + 核心参数

加载完文档后，你需要把长文档切成小块。两个核心参数：

| 参数 | 含义 | 典型值 |
|------|------|--------|
| `chunk_size` | 每个 chunk 的最大字符数 | 500-1000 |
| `chunk_overlap` | 相邻 chunk 的重叠字符数 | chunk_size 的 10%-20% |

**为什么需要 overlap？** 如果 chunk 边界刚好切断一个完整句子或概念，相邻 chunk 各有一半信息，哪个都检索不到。overlap 确保边界处的语义不会丢失。

```
chunk1: "LangChain 是一个强大的 LLM 编排框架，它支持"
                  |--- overlap ---|
chunk2:              "它支持多种模型提供商，包括 OpenAI、Anthropic、DeepSeek 等。"
```

### 4.2 RecursiveCharacterTextSplitter（最重要）

这是 LangChain 的默认分割器，也是推荐首选。它按优先级递归尝试分割：

```
分割优先级：\n\n → \n → 空格 → 空字符串（逐字符）
              (段落)  (行)   (词)    (字)
```

优先级从高到低：先在段落边界切，段落太长再在换行处切，还不行再按空格切词，最后才按字符硬切。这样最大程度保留语义连贯性。

### 4.3 动手实验 3：分割器参数对比

**目标**：用不同 chunk_size 和 chunk_overlap 分割同一文本，直观对比效果。

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

print("=" * 50)
print("实验 3：分割器参数对比")
print("=" * 50)

# 一段较长的示例文本
sample_text = """LangChain 是一个用于构建 LLM 应用的编排框架。

它提供了三大核心能力：消息管理、工具调用和文档检索。消息管理让你轻松维护多轮对话历史。
工具调用让 LLM 能够执行外部操作，例如搜索网页、计算数学公式、操作数据库。
文档检索（RAG）是 LangChain 最重要的功能之一，它通过向量搜索找到相关信息并传递给模型。

相比直接调用 API，LangChain 解决的核心问题是"LLM 调用之外的事"。它不训练模型，
不做推理，它是编排框架。一句话总结：LangChain = 调用前组装 + 调用后解析 + 调用间状态管理。

DeepSeek 是一个国产大语言模型，支持 64K 上下文窗口，在代码生成、数学推理等任务上
表现优异。通过 LangChain 的 init_chat_model 接口，一行代码即可切换到 DeepSeek。"""

# 实验：不同参数组合
configs = [
    {"chunk_size": 200, "chunk_overlap": 0},
    {"chunk_size": 200, "chunk_overlap": 50},
    {"chunk_size": 500, "chunk_overlap": 100},
]

for cfg in configs:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg["chunk_size"],
        chunk_overlap=cfg["chunk_overlap"],
        separators=["\n\n", "\n", "。", "，", " ", ""],
    )
    chunks = splitter.split_text(sample_text)

    print(f"\n{'='*50}")
    print(f"chunk_size={cfg['chunk_size']}, chunk_overlap={cfg['chunk_overlap']}")
    print(f"产生 {len(chunks)} 个 chunks")
    print(f"{'='*50}")

    for i, chunk in enumerate(chunks):
        print(f"\n  Chunk {i+1} (长度 {len(chunk)}):")
        print(f"  {chunk[:120]}...")
```

**运行后观察**：
1. chunk_size 越大，chunks 越少（同样文本，500 的只有 2-3 个，200 的有 5-7 个）
2. chunk_overlap 越大，chunk 之间的重复内容越多
3. 分隔符的优先级保证了在段落/句子边界切割，很少切断完整句子

### 4.4 动手实验 4：Document 分割（结合加载器）

**目标**：模拟加载文本文件后进行分割，这是 RAG 管道中的标准流程。

```python
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

print("=" * 50)
print("实验 4：Document 分割——RAG 标准流程")
print("=" * 50)

# 模拟加载了 3 个 Document
raw_docs = [
    Document(
        page_content="第一章：LangChain 简介\nLangChain 是一个用于构建 LLM 应用的框架，"
                     "它提供了消息管理、工具调用、检索增强生成等核心功能。LangChain 的"
                     "设计哲学是'供应商无关'——你可以随时在 OpenAI、Anthropic 和 DeepSeek "
                     "之间切换，而无需修改业务逻辑代码。",
        metadata={"source": "tutorial.md", "chapter": "1"}
    ),
    Document(
        page_content="第四章：文档处理\n在 RAG 应用中，文档处理是最关键的第一步。"
                     "你需要将原始文档（PDF、网页、CSV）加载为 Document 对象，然后"
                     "通过文本分割器切成小块。分割时要注意 chunk_size 和 chunk_overlap 的平衡。",
        metadata={"source": "tutorial.md", "chapter": "4"}
    ),
]

# 关键步骤：split_documents() 而非 split_text()
splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=40,
    separators=["\n\n", "\n", "。", "，", " ", ""],
)

# split_documents 会保留每个 chunk 的原始 metadata
chunks = splitter.split_documents(raw_docs)

print(f"原始 Document 数: {len(raw_docs)}")
print(f"分割后 chunk 数: {len(chunks)}")
print()

for i, chunk in enumerate(chunks):
    source = chunk.metadata.get("source", "unknown")
    print(f"Chunk {i+1} [来源: {source}]:")
    print(f"  {chunk.page_content[:120]}...")
    print()
```

**运行后观察**：
1. `split_documents()` 会保留原始 metadata——每个 chunk 知道自己的来源
2. 2 个原始 Document 被拆分成了多个 chunk
3. 在实际 RAG 中，这些 chunk 会被向量化存储（第 7 章），检索时根据 metadata 追溯到源文档

### 4.5 专用分割器

除了 `RecursiveCharacterTextSplitter`，LangChain 还提供了针对特定格式的分割器：

| 分割器 | 适用场景 | 核心逻辑 |
|--------|---------|---------|
| `MarkdownHeaderTextSplitter` | Markdown 文档 | 按 `#`/`##`/`###` 标题层级切分 |
| `PythonCodeTextSplitter` | Python 代码 | 按函数、类定义边界切分（基于 AST） |
| `TokenTextSplitter` | 精确 token 控制 | 按 token 数切分（而非字符数） |

### 4.6 动手实验 5：MarkdownHeaderTextSplitter

**目标**：观察 Markdown 分割器如何按标题层级切分，每个 chunk 的 metadata 会记录所属的标题层级。

```python
from langchain_text_splitters import MarkdownHeaderTextSplitter

print("=" * 50)
print("实验 5：Markdown 标题分割器")
print("=" * 50)

markdown_text = """# LangChain 教程

## 第一章：入门

LangChain 是一个强大的 LLM 编排框架。

### 1.1 环境搭建

首先安装依赖：`uv add langchain`。

### 1.2 第一个程序

用 `init_chat_model` 初始化模型。

## 第二章：文档处理

文档处理是 RAG 的基础。

### 2.1 加载器

TextLoader 加载 txt，PyPDFLoader 加载 PDF。

### 2.2 分割器

RecursiveCharacterTextSplitter 是首选。
"""

# 指定要识别的标题层级
headers_to_split_on = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
]

splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on,
    strip_headers=False,  # 保留标题文本在 page_content 中
)

chunks = splitter.split_text(markdown_text)

print(f"产生 {len(chunks)} 个 chunks\n")
for i, chunk in enumerate(chunks):
    print(f"Chunk {i+1}:")
    print(f"  h1: {chunk.metadata.get('h1', 'N/A')}")
    print(f"  h2: {chunk.metadata.get('h2', 'N/A')}")
    print(f"  h3: {chunk.metadata.get('h3', 'N/A')}")
    content_preview = chunk.page_content[:80].replace("\n", "\\n")
    print(f"  content: {content_preview}...")
    print()
```

**运行后观察**：
1. 每个 chunk 的 metadata 自动记录了它所属的 h1、h2、h3
2. 这样可以实现"只检索第 2 章的内容"这类元数据过滤
3. `strip_headers=False` 让标题保留在 `page_content` 中，检索时可以命中标题关键词

---

## 五、Chunk 设计原则（RAG 质量的关键）

### 5.1 四要四不要

| 原则 | 说明 |
|------|------|
| **要语义完整** | 每个 chunk 应该是独立可理解的最小语义单元，而不是机械切割 |
| **要大小适中** | 太小丢失上下文（碎片化），太大降低检索精度。500-1000 字符是常用区间 |
| **要有 overlap** | chunk_size 的 10-20%，防止边界语义断裂 |
| **要保留 metadata** | 记录来源文件、页码、标题层级——检索后再去原文件确认 |

| 不要 | 说明 |
|------|------|
| **不要硬切句子** | 优先在 `\n\n`（段落）、`。`（句号）处切 |
| **不要忽略文档结构** | Markdown 用标题分割器，代码用 AST 分割器 |
| **不要迷信一个 size** | 不同类型文档可能需要不同 chunk_size |
| **不要丢弃原始文档** | chunk 用于检索，但最终展示给用户的应是可以追溯到原文的结果 |

### 5.2 chunk_size 经验值

| 文档类型 | 推荐 chunk_size | 原因 |
|----------|----------------|------|
| 技术文档 (Markdown) | 500-800 | 段落较小，结构清晰 |
| 长文章 / 论文 | 800-1200 | 上下文依赖较强 |
| 对话记录 | 300-500 | 对话轮次较短 |
| 代码文件 | 500-1000 | 按函数边界切分 |
| 法律合同 | 1000-2000 | 条款之间相互引用 |

---

## 六、动手练习

### 练习 6.1：参数对比实验

**任务**：用 `RecursiveCharacterTextSplitter` 对一段 2000 字左右的文本，分别测试 6 组参数：

```
(chunk_size, chunk_overlap) = (100, 0), (100, 20), (500, 0), (500, 100), (1000, 0), (1000, 200)
```

统计每组产生的 chunk 数量，并人工检查边界处的语义连贯性。

**提示**：写个循环遍历参数组合，打印 chunk 数量即可。关键是对比 chunk_overlap=0 和 overlap>0 时，边界处是否有句子被切断。

### 练习 6.2：设计分割策略

**任务**：假设你要为一个包含以下内容的网站做 RAG 应用：
- 产品文档（Markdown 格式，含 3 级标题）
- API 参考（Python 代码示例）
- 用户评论（每条约 50-200 字）

为每种内容设计最合适的分割策略（包括分割器类型、chunk_size、chunk_overlap），并说明理由。

---

## 七、本章核心概念回顾

```
┌─────────────────────────────────────────────────────┐
│                  文档处理三步骤                      │
│  原始文档 → [加载器] → Document → [分割器] → chunks │
└─────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│              Document = page_content + metadata      │
│  page_content → 被 embedding 和检索的正文           │
│  metadata     → 来源/页码/标题，用于过滤和溯源       │
└─────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│    RecursiveCharacterTextSplitter（首选分割器）      │
│  分隔符优先级：\n\n → \n → 。→ ，→ 空格 → ""       │
│  核心参数：chunk_size (500-1000), chunk_overlap (10-20%) │
└─────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│          常用加载器                                  │
│  TextLoader | CSVLoader | PyPDFLoader               │
│  WebBaseLoader | DirectoryLoader                    │
└─────────────────────────────────────────────────────┘
```

---

## 文件索引

| 文件 | 内容 |
|------|------|
| `LangChain-06-文档处理.md` | 本教程 |
| `LangChain-06-文档处理.html` | 飞书可复制版本 |
| `练习题.ipynb` | 本章练习题（Jupyter Notebook） |
| `练习题.html` | 练习题飞书可复制版本 |

---

> **下一步**：第 7 章《Embeddings 与向量存储》将学习如何把本章切好的 chunks 转为向量并存入数据库，实现语义搜索。文档分割决定"存什么"，向量检索决定"怎么搜"。
