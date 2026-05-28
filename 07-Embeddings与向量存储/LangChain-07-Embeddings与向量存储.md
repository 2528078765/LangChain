---
noteId: "7c9f0e23bcd456efg789"
tags: []

---

# LangChain Embeddings 与向量存储

> 基于 LangChain 1.x+ / Python 3.14。本章学习 Embedding 原理、向量化和向量数据库——打通"文本 → 向量 → 检索"的完整链路，为第 8 章 RAG 做最后准备。

---

## 一、为什么需要 Embedding 和向量存储

### 1.1 从关键词到语义

传统搜索用关键词匹配——搜"电脑"找不到"计算机"，搜"便宜"找不到"实惠"。Embedding 解决了这个问题：**把文本映射到高维空间中的点，语义相近的文本在空间中距离近**。

```
"你好"  →  [0.12, -0.34, 0.56, ..., 0.78]   1536维向量
"您好"  →  [0.13, -0.32, 0.58, ..., 0.76]   ← 距离很近（语义相似）
"今天天气真好" → [0.89, 0.21, -0.67, ..., -0.12]  ← 距离很远（语义不同）
```

### 1.2 为什么不能直接存文本

| 方案 | 问题 |
|------|------|
| 存原始文本 | 用户问"怎么部署"，遍历所有文档找包含"部署"的段落——慢且漏 |
| 全文索引 (Elasticsearch) | 无法处理同义词和语义相似问题——"报错"找不到"error" |
| 向量存储 | 把文本转为向量，用向量相似度做搜索——快、准、语义理解 |

### 1.3 全链路预览

```
文档 → Loader → Document → Splitter → chunks
                                           ↓
用户查询 → embed_query → 查询向量 → 相似度搜索 → 相关 chunks → 送给 LLM
                                           ↑
                              [向量数据库: Chroma / FAISS]
```

第 6 章完成了左半边，本章完成右半边。第 8 章把它们串起来。

---

## 二、Embedding 基础

### 2.1 什么是 Embedding

Embedding 模型（也叫 embedding model）将文本转换为固定长度的浮点数向量。它的核心特性是：**语义相近 → 向量距离近**。

| 概念 | 通俗理解 |
|------|---------|
| 向量 | 一串数字（如 1536 个），类似文本的"数字指纹" |
| 余弦相似度 | 衡量两个向量"方向有多接近"的指标，范围 [-1, 1] |
| embedding 模型 | 专门做"文本 → 向量"转换的模型，不同于聊天模型 |

### 2.2 两个核心方法

```python
embeddings.embed_documents(["文本A", "文本B", ...])  # 批量文本 → 向量列表
embeddings.embed_query("用户查询")                    # 单条查询 → 向量
```

**两者底层用同一个模型，但 encode 策略可能不同**——`embed_query` 可能在尾部加特殊 token 以优化检索表现。

### 2.3 动手实验 1：Embedding 初体验

**目标**：对比"你好""您好""今天天气真好"三句话的向量余弦相似度，直观感受 Embedding 的语义表示能力。

> **注意**：DeepSeek 目前没有公开的 embedding API。本实验使用 `sentence-transformers`（开源免费）演示。你也可以替换为 OpenAI `text-embedding-3-small`。

安装依赖：`uv add sentence-transformers`

```python
from sentence_transformers import SentenceTransformer
import numpy as np

print("=" * 50)
print("实验 1：Embedding 语义相似度对比")
print("=" * 50)

# 加载开源 embedding 模型（首次运行会下载，约 100MB）
model = SentenceTransformer("all-MiniLM-L6-v2")

# 三组测试文本
texts = [
    "你好",
    "您好",
    "今天天气真好",
]

print("\n【Step 1】文本 → 向量")
print("-" * 30)
vectors = model.encode(texts)
for i, (text, vec) in enumerate(zip(texts, vectors)):
    print(f"\n  文本: '{text}'")
    print(f"  向量维度: {len(vec)}")
    print(f"  向量前5维: {vec[:5]}")

print("\n" + "=" * 50)
print("【Step 2】余弦相似度矩阵")
print("=" * 50)

# 计算余弦相似度
def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

print(f"\n{'文本对':<30} {'相似度':>8}")
print("-" * 42)
for i in range(len(texts)):
    for j in range(i+1, len(texts)):
        sim = cosine_sim(vectors[i], vectors[j])
        pair = f"'{texts[i]}' vs '{texts[j]}'"
        print(f"{pair:<30} {sim:>8.4f}")

print("\n【观察结论】")
print("  '你好' vs '您好'   → 高相似度（同为问候语）")
print("  '你好' vs '今天天气真好' → 低相似度（语义无关）")
```

**运行后观察**：
1. "你好"和"您好"的余弦相似度 > 0.7（高），说明 Embedding 捕获了问候的语义
2. "你好"和"今天天气真好"的相似度 < 0.3（低），语义不相关
3. 每个文本被压缩为 384 维向量（`all-MiniLM-L6-v2`），GPT/OpenAI 模型则是 1536 维
4. 向量间用余弦相似度比较，范围是 [-1, 1]，1 表示完全相同，0 表示无关

---

## 三、向量数据库：Chroma

### 3.1 Chroma 简介

Chroma 是向量数据库里的"SQLite"——轻量、零配置、Python 原生。适合本地开发和中小规模应用。

| 特性 | 说明 |
|------|------|
| 安装 | `uv add chromadb` |
| 运行模式 | 内存模式（开发）、持久化模式（保留数据） |
| 核心操作 | `add_texts()` 写入、`similarity_search()` 搜索 |
| 元数据支持 | 支持每条文档附带 metadata，支持过滤查询 |

安装：`uv add chromadb`

### 3.2 动手实验 2：Chroma 全流程

**目标**：从零开始，完成"文本 → embedding → 存 Chroma → 语义搜索"的完整流程。

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

print("=" * 50)
print("实验 2：Chroma 全流程")
print("=" * 50)

# Step 1: 准备文档
raw_text = """LangChain 是一个用于构建 LLM 应用的编排框架。
它支持 Python 和 JavaScript，提供了消息管理、工具调用、检索增强生成等功能。

DeepSeek 是一个国产大语言模型，支持 64K 上下文窗口。
它由深度求索公司开发，在代码生成和数学推理方面表现优异。

RAG（检索增强生成）是当前最主流的 LLM 应用架构。
它通过检索外部文档来增强模型回答，有效解决幻觉问题。

Chroma 是一个轻量级向量数据库，适合本地开发和中小规模应用。
它使用内存模式时零配置，持久化模式可以将数据保存到磁盘。

FAISS 是 Meta 开源的高性能向量检索库，支持 GPU 加速。
与 Chroma 不同，FAISS 需要手动调用 save_local() 持久化。"""

# Step 2: 分割
splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=40,
    separators=["\n\n", "\n", "。", "，", " ", ""],
)
chunks = splitter.split_text(raw_text)
print(f"分割成 {len(chunks)} 个 chunks\n")
for i, c in enumerate(chunks):
    print(f"  Chunk {i+1}: {c[:80]}...")
print()

# Step 3: 初始化 embedding 模型和 Chroma
embedding = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
)

# 持久化模式（数据存到 ./chroma_db 目录，下次运行还在）
vectorstore = Chroma.from_texts(
    texts=chunks,
    embedding=embedding,
    collection_name="tutorial_docs",
    persist_directory="./chroma_db",
)

print(f"向量库中有 {vectorstore._collection.count()} 条记录")

# Step 4: 语义搜索
print("\n" + "=" * 50)
print("开始语义搜索")
print("=" * 50)

queries = [
    "LangChain 是什么",
    "哪个国产模型效果好",
    "向量数据库有哪些选择",
]

for query in queries:
    print(f"\n查询：'{query}'")
    results = vectorstore.similarity_search(query, k=2)
    for j, doc in enumerate(results):
        print(f"  [{j+1}] {doc.page_content[:100]}...")
```

**运行后观察**：
1. `Chroma.from_texts()` 是一个快捷方法，内部自动做 embedding 并存储
2. `similarity_search()` 返回的是 `List[Document]`——是的，就是第 6 章的 Document 对象
3. 搜索结果与查询语义相关，而不是关键词匹配——搜"国产模型"能找到 DeepSeek 相关内容
4. `persist_directory` 参数让数据持久化——程序关了再开还在

### 3.3 动手实验 3：相似度分数 + 阈值过滤

**目标**：用 `similarity_search_with_score` 获取每条结果的相似度分数，设置阈值过滤低质量结果。

```python
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# 复用已有的向量库（如果存在），否则创建
try:
    vectorstore = Chroma(
        collection_name="tutorial_docs",
        embedding_function=embedding,
        persist_directory="./chroma_db",
    )
except Exception:
    print("向量库不存在，请先运行实验 2")
    exit()

print("=" * 50)
print("实验 3：相似度分数 + 阈值过滤")
print("=" * 50)

queries = [
    "LangChain 是什么",
    "今天晚饭吃什么",  # 无关查询
]

for query in queries:
    print(f"\n查询：'{query}'")
    results = vectorstore.similarity_search_with_score(query, k=3)

    for j, (doc, score) in enumerate(results):
        # Chroma 返回的是 L2 距离，越小越相关
        # 转成相似度（0-1，越大越相关）
        similarity = 1 / (1 + score)
        status = "通过" if similarity > 0.3 else "阈值外"
        print(f"  [{j+1}] score={score:.4f} similarity={similarity:.4f} [{status}]")
        print(f"       {doc.page_content[:80]}...")
```

**运行后观察**：
1. 相关查询的分数低（L2 距离小），不相关查询的分数高
2. chroma 的 score 是 L2 距离（越小越相似），要转成相似度（1/(1+score)）
3. 阈值是 RAG 的重要保护机制——如果所有结果都低于阈值，应回复"找不到相关信息"

---

## 四、检索策略进阶

### 4.1 MMR 检索

基础 `similarity_search` 只追求"和查询最相关"，但如果有 5 个高度相关的文档说同一件事，你只需要 1-2 个就够了。MMR（最大边际相关性）在"和查询相关"与"结果之间不重复"之间做平衡。

```python
results = vectorstore.max_marginal_relevance_search(
    query, k=4, fetch_k=10, lambda_mult=0.5
)
```

| 参数 | 说明 |
|------|------|
| `k` | 最终返回的结果数 |
| `fetch_k` | 先检索的候选集大小（取 top-N 再在内部做多样性筛选） |
| `lambda_mult` | 0=仅多样性，1=仅相关性。0.5-0.7 是常用值 |

### 4.2 动手实验 4：MMR 对比基础检索

**目标**：对比基础检索和 MMR 检索的结果差异。

```python
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

try:
    vectorstore = Chroma(
        collection_name="tutorial_docs",
        embedding_function=embedding,
        persist_directory="./chroma_db",
    )
except Exception:
    print("向量库不存在，请先运行实验 2")
    exit()

print("=" * 50)
print("实验 4：基础检索 vs MMR 检索")
print("=" * 50)

query = "LLM 应用开发相关"

print(f"\n查询：'{query}'")

print("\n--- 基础检索 (similarity_search) ---")
results_basic = vectorstore.similarity_search(query, k=3)
for j, doc in enumerate(results_basic):
    print(f"  [{j+1}] {doc.page_content[:100]}...")

print("\n--- MMR 检索 (max_marginal_relevance_search) ---")
results_mmr = vectorstore.max_marginal_relevance_search(
    query, k=3, fetch_k=8, lambda_mult=0.6
)
for j, doc in enumerate(results_mmr):
    print(f"  [{j+1}] {doc.page_content[:100]}...")

print("\n【观察】如果基础搜索返回的结果内容高度相似，")
print("MMR 会尝试选出更多样化的结果，避免信息冗余。")
```

### 4.3 元数据过滤

向量数据库支持在搜索时按 metadata 过滤——这在 RAG 中非常实用。

```python
# 写入带 metadata 的文档
vectorstore.add_texts(
    texts=["LangChain 入门", "LangChain 高级"],
    metadatas=[{"level": "basic"}, {"level": "advanced"}],
)

# 只搜索 level=basic 的文档
results = vectorstore.similarity_search(
    "如何开始", k=3,
    filter={"level": "basic"}
)
```

### 4.4 as_retriever() — 转成 Retriever 对象

这是连接"向量检索"和"RAG 链"的关键桥梁。`as_retriever()` 把向量数据库封装成标准的 `Retriever` 接口。

```python
retriever = vectorstore.as_retriever(
    search_type="similarity",  # 或 "mmr"、"similarity_score_threshold"
    search_kwargs={"k": 4},
)

# Retriever 统一接口：输入查询字符串，输出 List[Document]
docs = retriever.invoke("LangChain 教程")
```

`search_type` 选项：

| search_type | 说明 | search_kwargs |
|-------------|------|---------------|
| `"similarity"` | 基础相似度检索 | `{"k": 4}` |
| `"mmr"` | 多样性检索 | `{"k": 4, "fetch_k": 10, "lambda_mult": 0.6}` |
| `"similarity_score_threshold"` | 带阈值的相似度检索 | `{"k": 4, "score_threshold": 0.5}` |

---

## 五、FAISS：高性能替代方案

### 5.1 FAISS 简介

FAISS 是 Meta 开源的向量检索库，用 C++ 实现，支持 GPU 加速。与 Chroma 的主要区别：

| 特性 | Chroma | FAISS |
|------|--------|-------|
| 安装 | `uv add chromadb` | `uv add faiss-cpu` |
| 持久化 | 自动（persist_directory） | 手动（save_local / load_local） |
| 性能 | 适合中小规模 | 大规模数据下更快 |
| GPU 支持 | 不支持 | 支持（faiss-gpu） |
| Web 管理面板 | 有 | 无 |
| 学习成本 | 低 | 中 |

### 5.2 动手实验 5：FAISS 全流程

**目标**：用 FAISS 完成存储和检索，对比 Chroma 的 API 差异。

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

print("=" * 50)
print("实验 5：FAISS 全流程")
print("=" * 50)

embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

raw_text = """LangChain 是一个用于构建 LLM 应用的编排框架。
它支持 Python 和 JavaScript，提供了消息管理、工具调用、检索增强生成等功能。

DeepSeek 是一个国产大语言模型，支持 64K 上下文窗口。
它由深度求索公司开发，在代码生成和数学推理方面表现优异。

RAG（检索增强生成）是当前最主流的 LLM 应用架构。"""

splitter = RecursiveCharacterTextSplitter(
    chunk_size=200, chunk_overlap=40,
    separators=["\n\n", "\n", "。", "，", " ", ""],
)
chunks = splitter.split_text(raw_text)

# 创建 FAISS 向量库
vectorstore = FAISS.from_texts(
    texts=chunks,
    embedding=embedding,
)

print(f"向量库索引大小: {vectorstore.index.ntotal}")

# 搜索
query = "大模型应用开发"
print(f"\n查询：'{query}'")
results = vectorstore.similarity_search(query, k=2)
for j, doc in enumerate(results):
    print(f"  [{j+1}] {doc.page_content[:100]}...")

# 持久化（手动）
vectorstore.save_local("./faiss_index")
print("\n向量库已保存到 ./faiss_index")

# 从磁盘加载
loaded = FAISS.load_local(
    "./faiss_index",
    embeddings=embedding,
    allow_dangerous_deserialization=True,
)
print(f"从磁盘加载后索引大小: {loaded.index.ntotal}")
```

**运行后观察**：
1. FAISS 的 API 与 Chroma 几乎一致——LangChain 统一了向量数据库的接口
2. FAISS 需要手动 `save_local()`，不自动持久化
3. 加载时需要传入同一个 embedding 对象（否则维度不匹配）

---

## 六、动手练习

### 练习 7.1：Embedding 语义探索

**任务**：准备 5-8 句不同主题的短句（问候、天气、编程、美食等），用 embedding 模型计算它们两两之间的余弦相似度，找出相似度最高和最低的两对。验证你的直觉是否正确。

### 练习 7.2：向量搜索 vs 关键词搜索

**任务**：准备一份包含近义词的文本（如"错误/报错/异常"、"便宜/廉价/实惠"），分别用关键词匹配（Python 内置 `in` 操作符）和 Chroma 向量搜索查询。对比两种方式的召回结果。

---

## 七、本章核心概念回顾

```
┌─────────────────────────────────────────────────────┐
│                  Embedding 核心流程                   │
│  文本 → embedding 模型 → 向量 → 向量数据库           │
│  查询 → embed_query → 查询向量 → 相似度搜索          │
│             → List[Document] → 检索结果              │
└─────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│              Chroma vs FAISS 对比                    │
│  Chroma: 轻量/自动持久化/Web面板 → 开发首选           │
│  FAISS:  高性能/手动save/GPU → 生产环境大数据量       │
└─────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│              三种检索策略                             │
│  similarity_search              → 基础语义搜索        │
│  similarity_search_with_score   → 带分数 + 阈值过滤   │
│  max_marginal_relevance_search  → MMR 多样性检索      │
└─────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│            as_retriever() → RAG 桥梁                  │
│  vectorstore.as_retriever() → Retriever 统一接口     │
│  search_type: similarity / mmr / score_threshold     │
└─────────────────────────────────────────────────────┘
```

---

## 文件索引

| 文件 | 内容 |
|------|------|
| `LangChain-07-Embeddings与向量存储.md` | 本教程 |
| `LangChain-07-Embeddings与向量存储.html` | 飞书可复制版本 |
| `练习题.ipynb` | 本章练习题（Jupyter Notebook） |
| `练习题.html` | 练习题飞书可复制版本 |

---

> **下一步**：第 8 章《RAG》将把切好的文档（第 6 章）、向量检索（本章）、LLM 调用（第 1 章）串成完整的 RAG 管道。届时你会真正理解：**RAG = Retriever + Prompt + Model**。
