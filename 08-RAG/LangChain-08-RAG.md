---
noteId: "8d0f1f34cde567fgh890"
tags: []

---

# LangChain RAG（检索增强生成）

> 基于 LangChain 1.x+ / Python 3.14。使用 DeepSeek 作为模型提供商，`uv` 作为包管理器。本章将第 6 章（文档处理）、第 7 章（Embeddings 与向量存储）、第 1 章（LLM 调用）串联成完整的 RAG 管道。

---

## 一、什么是 RAG

### 1.1 RAG 的本质

LLM 有两个根本性问题：

| 问题 | 表现 |
|------|------|
| 幻觉（Hallucination） | 对于不知道的事，模型会"编"一个看似合理的答案 |
| 知识截止 | 训练数据有截止日期，不知道最新信息 |

RAG（Retrieval-Augmented Generation，检索增强生成）的解决方案简洁而优雅：

```
用户提问 → 去知识库检索相关文档 → 把文档塞进 prompt → 模型基于文档回答
```

**RAG 不改变模型本身，而是改变"模型能看到什么"**。它把 prompt 从"回答问题"变成了"基于以下资料回答问题"。

### 1.2 三章联动：RAG 全景

```
[第6章] 文档 → Loader → Splitter → chunks
                                        ↓
[第7章] chunks → Embedding → 向量数据库 → Retriever
                                        ↓
[本章]  用户提问 → Retriever.invoke() → context
                                              ↓
          (context + question) → Prompt → LLM → 回答
```

### 1.3 RAG vs 微调

| 维度 | RAG | 微调（Fine-tuning） |
|------|-----|---------------------|
| 原理 | 检索外部知识，塞进 prompt | 用新数据重新训练模型权重 |
| 知识更新 | 更新数据库即可，实时 | 需要重新训练，不可实时 |
| 可解释性 | 可以指出答案来源 | 黑盒 |
| 成本 | 低（只需 embedding 和检索） | 高（GPU 训练） |
| 适合场景 | 事实性问答、文档问答 | 风格迁移、特定领域推理模式 |

**绝大多数企业 LLM 应用首选 RAG**，微调是进阶选项。

---

## 二、基础 RAG 管道（LCEL 写法）

### 2.1 废弃警告

LangChain 1.0 中，旧的 `RetrievalQA.from_chain_type()` 已被废弃。新的推荐写法是 LCEL（LangChain Expression Language）链式组装：

```python
# 废弃（不要用！）
# qa = RetrievalQA.from_chain_type(llm=model, retriever=retriever)

# 正确（LCEL 写法）
# rag_chain = {"context": retriever, "question": RunnablePassthrough()} | prompt | model | parser
```

**原因**：LCEL 链是声明式的，每一步的输入输出都透明可见，调试方便；旧 `RetrievalQA` 是黑盒，内部行为不可控。

### 2.2 动手实验 1：基础 RAG -- PDF 问答机器人

**目标**：搭建一个完整的 RAG 管道：准备文档 → 分割 → 向量化 → 检索 → LLM 回答。

由于 DeepSeek 没有 embedding API，本实验用 `sentence-transformers` 做 embedding，DeepSeek 做生成。

安装依赖：`uv add chromadb sentence-transformers`

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

load_dotenv()

print("=" * 50)
print("实验 1：基础 RAG -- 文档问答机器人")
print("=" * 50)

# ========== Step 1: 准备知识库文本 ==========
knowledge_base = """LangChain 是一个用于构建 LLM（大语言模型）应用的编排框架。
它由 Harrison Chase 于 2022 年创建，目前是 GitHub 上最受欢迎的 LLM 框架之一。

LangChain 的核心功能包括：
1. 消息管理：通过 SystemMessage、HumanMessage、AIMessage 管理对话历史
2. 工具调用：通过 bind_tools() 让模型调用外部 API 和函数
3. 检索增强生成（RAG）：连接向量数据库，实现基于文档的问答
4. Agent：让模型自主规划和执行多步骤任务

DeepSeek 是由深度求索公司开发的国产大语言模型。DeepSeek-V3 支持 64K 上下文窗口，
在代码生成（HumanEval 评测）和数学推理（MATH 评测）上达到国际领先水平。
DeepSeek 的 API 价格约为 GPT-4 的 1/10，性价比极高。

要初始化 DeepSeek 模型，使用：
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

RAG（检索增强生成）的应用场景包括：
- 企业知识库问答：员工问"年假政策是什么"，系统自动检索公司制度文档回答
- 客服机器人：检索产品手册和历史工单，给出准确的解决方案
- 法律文档分析：律师上传合同，询问关键条款的风险点
- 学术研究辅助：检索论文数据库，回答"XX 领域最新进展"
"""

# ========== Step 2: 分割 ==========
splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=60,
    separators=["\n\n", "\n", "。", "，", " ", ""],
)
chunks = splitter.split_text(knowledge_base)
print(f"\n分割成 {len(chunks)} 个 chunks")

# ========== Step 3: 向量化 + 存储 ==========
embedding = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
)

vectorstore = Chroma.from_texts(
    texts=chunks,
    embedding=embedding,
    collection_name="rag_demo",
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# ========== Step 4: 构建 RAG Prompt ==========
template = """请基于以下已知信息回答问题。如果已知信息不足以回答，就说"根据现有资料无法确定"。

已知信息：
{context}

问题：{question}

回答："""

prompt = ChatPromptTemplate.from_template(template)

# ========== Step 5: 组装 RAG 链（LCEL） ==========
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

def format_docs(docs):
    return "\n\n".join([f"[来源] {doc.page_content}" for doc in docs])

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | model
    | StrOutputParser()
)

# ========== Step 6: 交互式问答 ==========
print("\n" + "=" * 50)
print("RAG 文档问答（输入 Q 退出）")
print("=" * 50)

questions = [
    "LangChain 有哪些核心功能？",
    "DeepSeek 有什么优势？",
    "LangChain 是谁创建的？",
    "RAG 有哪些应用场景？",
]

for q in questions:
    print(f"\n问：{q}")
    answer = rag_chain.invoke(q)
    print(f"答：{answer}")
    print("-" * 40)
```

**运行后观察**：
1. RAG 管道是一次性搭好再调用——`rag_chain` 定义好后，`invoke` 任意多次
2. `format_docs` 把检索到的 Document 列表转成纯文本，拼进 prompt
3. 所有答案都基于知识库——如果问"Python 怎么学"，knowledge_base 里没写，模型会说"根据现有资料无法确定"
4. LCEL 的 `|` 管道符让数据流一目了然：检索 → 格式化 → 提示词 → 模型 → 解析

### 2.3 RAG 链的数据流详解

```
rag_chain.invoke("LangChain 有哪些功能？")
    │
    ├─ retriever.invoke()           → [Document, Document, Document]
    ├─ format_docs(docs)            → "文本1\n\n文本2\n\n文本3"
    ├─ prompt.format(context, q)    → ChatPromptValue
    ├─ model.invoke(prompt_value)   → AIMessage
    └─ StrOutputParser.invoke(msg)  → "LangChain 的核心功能包括..."
```

---

## 三、create_stuff_documents_chain + create_retrieval_chain

### 3.1 两个工厂函数

LangChain 提供了两个工厂函数来简化 RAG 链的构建：

| 函数 | 作用 | 输入 | 输出 |
|------|------|------|------|
| `create_stuff_documents_chain` | 创建"把文档塞进 prompt"的链 | model + prompt | chain |
| `create_retrieval_chain` | 创建"检索 + 生成"的完整链 | retriever + stuff_chain | chain |

### 3.2 动手实验 2：用工厂函数重构

**目标**：用 `create_stuff_documents_chain` + `create_retrieval_chain` 重构实验 1，对比两种写法的差异。

```python
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

print("=" * 50)
print("实验 2：用工厂函数构建 RAG 链")
print("=" * 50)

# 准备知识库（复用实验 1 的数据）
knowledge_base = """LangChain 的核心功能包括消息管理、工具调用、RAG 和 Agent。
DeepSeek 是国产大模型，支持 64K 上下文，性价比极高。
RAG 的应用场景包括企业知识库问答、客服机器人、法律文档分析。"""

splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=40)
chunks = splitter.split_text(knowledge_base)

embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma.from_texts(texts=chunks, embedding=embedding)
retriever = vectorstore.as_retriever()

# Step 1: 创建 stuff 链（处理文档格式化 + 提示词 + 模型调用）
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

system_prompt = (
    "你是一个知识库助手。请基于以下上下文回答问题。"
    "如果上下文中没有相关信息，请说'抱歉，我无法从知识库中找到相关信息'。"
    "\n\n上下文：\n{context}"
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

stuff_chain = create_stuff_documents_chain(model, prompt)

# Step 2: 创建完整的检索链
rag_chain = create_retrieval_chain(retriever, stuff_chain)

# Step 3: 问答
questions = [
    "LangChain 有哪些功能？",
    "今天天气怎么样？",
]

for q in questions:
    print(f"\n问：{q}")
    result = rag_chain.invoke({"input": q})
    print(f"答：{result['answer']}")
    # result 还包含 context（检索到的文档），可以打印溯源
    print(f"检索到的文档数：{len(result['context'])}")
```

**运行后观察**：
1. `create_retrieval_chain` 返回的结果是 dict：`{"answer": "...", "context": [Document, ...]}`——答案和来源一目了然
2. `create_stuff_documents_chain` 自动处理了 Document 列表的拼接，不需要手写 `format_docs`
3. 工厂函数版本代码更简洁，但 LCEL 原版更灵活

---

## 四、带历史的 RAG（追问场景）

### 4.1 问题：追问为什么失败

基础 RAG 对追问无能为力：

```
用户：LangChain 有哪些功能？
RAG：消息管理、工具调用、RAG、Agent

用户：那第二个怎么用？
RAG：？？？（"第二个"指什么？检索器只能搜到"第二个"这个关键词，找不到上下文）
```

**根因**：检索器不知道前面的对话在说什么。要把对话历史也纳入检索条件。

### 4.2 create_history_aware_retriever

这个函数创建一个"理解对话上下文的 retriever"：它先让 LLM 根据聊天历史改写查询，然后检索。

```python
from langchain.chains import create_history_aware_retriever

history_retriever = create_history_aware_retriever(model, retriever, prompt)
```

### 4.3 动手实验 3：历史感知 RAG

**目标**：对比普通 RAG 和历史感知 RAG 在追问场景下的表现。

```python
from langchain.chains import create_retrieval_chain, create_history_aware_retriever
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

print("=" * 50)
print("实验 3：历史感知 RAG")
print("=" * 50)

# 准备知识库
knowledge_text = """Python 是一门解释型编程语言，由 Guido van Rossum 于 1991 年发布。
Python 的设计哲学是代码可读性和简洁性。它广泛应用于数据科学、Web 开发和 AI 领域。

JavaScript 是一门脚本语言，主要用于 Web 前端开发。它由 Brendan Eich 于 1995 年创建。
JavaScript 支持事件驱动和异步编程，是浏览器端的标准语言。

Golang（Go）是 Google 于 2009 年发布的编译型语言。Go 以高并发性能著称，
内置 goroutine 和 channel 机制，适合构建微服务和云原生应用。"""

splitter = RecursiveCharacterTextSplitter(chunk_size=250, chunk_overlap=50)
chunks = splitter.split_text(knowledge_text)

embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma.from_texts(texts=chunks, embedding=embedding)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

# ===== 历史感知检索器的 prompt =====
# 根据聊天历史改写查询，生成一个独立的、不依赖上下文的查询
contextualize_prompt = ChatPromptTemplate.from_messages([
    ("system", "根据聊天历史，将用户的最新问题改写为一个独立的、不依赖上下文的问题。"
               "如果最新问题本身已经完整独立，就直接返回原问题。"),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

history_aware_retriever = create_history_aware_retriever(
    model, retriever, contextualize_prompt
)

# ===== 回答生成链 =====
qa_prompt = ChatPromptTemplate.from_messages([
    ("system", "基于以下上下文回答问题：\n\n{context}"),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

stuff_chain = create_stuff_documents_chain(model, qa_prompt)
rag_chain = create_retrieval_chain(history_aware_retriever, stuff_chain)

# ===== 模拟多轮对话 =====
chat_history = []

conversation = [
    ("Python 是谁创建的？", None),
    ("那 JavaScript 呢？", "它是什么时候发布的？"),
    ("Go 有什么特点？", None),
]

for i, (question, followup) in enumerate(conversation):
    print(f"\n{'='*50}")
    print(f"第 {i+1} 轮对话")
    print(f"{'='*50}")

    # 第一问
    print(f"用户：{question}")
    result = rag_chain.invoke({"input": question, "chat_history": chat_history})
    print(f"AI：{result['answer'][:80]}...")

    chat_history.append(HumanMessage(question))
    chat_history.append(AIMessage(result['answer']))

    # 追问
    if followup:
        print(f"\n用户：{followup}")
        result = rag_chain.invoke({"input": followup, "chat_history": chat_history})
        print(f"AI：{result['answer'][:80]}...")
        chat_history.append(HumanMessage(followup))
        chat_history.append(AIMessage(result['answer']))
```

**运行后观察**：
1. 追问"那 JavaScript 呢？"时，历史感知检索器会自动改写为"JavaScript 是谁创建的？"——这就是它生效的证据
2. `MessagesPlaceholder("chat_history")` 是 prompt 模板中的特殊占位符，运行时自动替换为聊天历史列表
3. 聊天历史以 `List[BaseMessage]` 的形式维护，每轮对话后追加 HumanMessage 和 AIMessage

---

## 五、高级检索器

### 5.1 概览

LangChain 提供了多种检索器来增强基础的向量检索：

| 检索器 | 一句话 | 适用场景 |
|--------|--------|---------|
| `MultiQueryRetriever` | 把一个问题变成多个变体，分别检索后合并 | 查询表述不够精确时 |
| `ContextualCompressionRetriever` | 对检索结果做二次压缩，过滤无关内容 | 文档很长、噪音多 |
| `SelfQueryRetriever` | 让 LLM 自动解析查询中的过滤条件 | 按 metadata 筛选时 |
| `ParentDocumentRetriever` | 检索小 chunk，返回大 chunk | 需要更完整上下文 |
| `EnsembleRetriever` | 组合多个检索器的结果 | 混合关键词+向量搜索 |

### 5.2 动手实验 4：高级检索器实战

**目标**：对比 MultiQueryRetriever 和普通 retriever 的检索结果差异。

```python
from langchain.chat_models import init_chat_model
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
import logging

load_dotenv()
logging.basicConfig(level=logging.WARNING)  # 减少日志噪音

print("=" * 50)
print("实验 4：高级检索器对比")
print("=" * 50)

# 准备知识库
docs_text = """机器学习是人工智能的一个分支，让计算机从数据中学习模式。
深度学习是机器学习的一个子集，使用多层神经网络进行特征提取。
监督学习需要标注数据，无监督学习不需要标注数据。
Python 是机器学习和深度学习最常用的编程语言。
TensorFlow 和 PyTorch 是两个最流行的深度学习框架。
自然语言处理（NLP）是 AI 的重要应用领域，包括文本分类、机器翻译等。"""

splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=40)
chunks = splitter.split_text(docs_text)

embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma.from_texts(texts=chunks, embedding=embedding)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

# ========== 普通检索 ==========
query = "AI 的学习方式"
print(f"\n查询：'{query}'")

print("\n--- 普通检索器 ---")
docs = retriever.invoke(query)
for j, doc in enumerate(docs):
    print(f"  [{j+1}] {doc.page_content[:100]}...")

# ========== MultiQuery 检索 ==========
print("\n--- MultiQueryRetriever ---")
multi_retriever = MultiQueryRetriever.from_llm(
    retriever=retriever,
    llm=model,
    include_original=True,  # 保留原始查询
)

docs_multi = multi_retriever.invoke(query)
for j, doc in enumerate(docs_multi):
    print(f"  [{j+1}] {doc.page_content[:100]}...")

print("\n【观察】MultiQueryRetriever 会生成多个查询变体（如'机器学习的分支有哪些'、"
      "'AI怎么训练'等），从不同角度搜索，覆盖更广。")
```

### 5.3 动手实验 5：上下文压缩检索器

**目标**：使用 `ContextualCompressionRetriever` 对长文档的检索结果做二次压缩，过滤掉不相关的部分。

```python
from langchain.chat_models import init_chat_model
from langchain.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
import logging

load_dotenv()
logging.basicConfig(level=logging.WARNING)

print("=" * 50)
print("实验 5：上下文压缩检索器")
print("=" * 50)

# 准备一段较长的文档
long_doc = """LangChain 框架概述：
LangChain 是一个用于构建 LLM 应用的编排框架，支持 Python 和 JavaScript。
它由 Harrison Chase 于 2022 年创建。LangChain 的核心理念是"供应商无关"——
开发者可以在不同模型提供商之间自由切换，无需修改业务代码。

安装方法：
可以通过 pip 安装 LangChain：pip install langchain
也可以通过 uv 安装：uv add langchain
对于 DeepSeek 用户，需要额外安装：uv add langchain-deepseek

核心模块：
LangChain 包含以下核心模块：
1. Model I/O：与 LLM 交互的接口
2. Retrieval：文档检索和向量存储
3. Chains：组合多个组件的工作流
4. Agents：自主决策和工具调用
5. Memory：对话历史管理
"""

splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=60)
chunks = splitter.split_text(long_doc)

embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma.from_texts(texts=chunks, embedding=embedding)
base_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

# ===== 创建压缩检索器 =====
# LLMChainExtractor 会用 LLM 判断哪些内容与查询相关，只保留相关部分
compressor = LLMChainExtractor.from_llm(model)
compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=base_retriever,
)

query = "LangChain 怎么安装"

print(f"\n查询：'{query}'")

print("\n--- 无压缩 ---")
for j, doc in enumerate(base_retriever.invoke(query)):
    print(f"  [{j+1}] (len={len(doc.page_content)}) {doc.page_content}")

print("\n--- 有压缩 ---")
for j, doc in enumerate(compression_retriever.invoke(query)):
    print(f"  [{j+1}] (len={len(doc.page_content)}) {doc.page_content}")

print("\n【观察】压缩后只保留了与'安装'相关的句子，去掉了'创建者''核心理念'等无关内容。")
```

---

## 六、高级 RAG 技术简介

以下技术在实际工程中使用较少（或仍在发展中），了解其思路即可。

### 6.1 技术速览

| 技术 | 核心思路 | 一句话 |
|------|---------|--------|
| **RAG-Fusion** | 生成多个查询变体，分别检索，用倒数排名融合（RRF）合并结果 | 多角度搜索 + 投票融合 |
| **HyDE** | 先让 LLM 生成一个"假设性答案"，用这个答案去检索（而非原问题） | 用假答案搜真文档 |
| **Corrective RAG** | 检索 → LLM 评估文档质量 → 不相关则重写查询再搜 | 自检 + 自纠正 |
| **Self-RAG** | 模型在生成过程中自己决定是否检索、检索后自己评估文档质量 | 反思式 RAG |

### 6.2 实际建议

- 对于 90% 的 RAG 应用，**基础 RAG + 历史感知检索器** 已经足够
- 遇到查询表述多样性问题时，加入 `MultiQueryRetriever`
- 遇到检索结果噪声大时，加入 `ContextualCompressionRetriever`
- HyDE 和 Self-RAG 更多是论文概念，工程化成本高，按需选择

---

## 七、动手练习

### 练习 8.1：搭建你自己的 RAG 机器人

**任务**：选择一个你感兴趣的主题（如：某个开源项目文档、某个技术概念），手工编写 5-8 段知识文本，用 Chroma + DeepSeek 搭建一个 RAG 问答机器人。要求支持交互式问答。

### 练习 8.2：对比 RAG vs 直接提问

**任务**：准备一个模型训练数据中不太可能包含的问题（如你公司的内部政策、一个冷门开源库），分别用纯 LLM 和 RAG 回答，对比幻觉情况。

---

## 八、本章核心概念回顾

```
┌─────────────────────────────────────────────────────┐
│               RAG 核心公式                            │
│  RAG = Retriever.invoke(query) + Prompt + Model     │
│                                                     │
│  检索相关文档 → 拼入 Prompt → LLM 基于上下文回答     │
└─────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│          基础 RAG（LCEL 写法，推荐）                   │
│  {"context": retriever | format_docs,                │
│   "question": RunnablePassthrough()}                 │
│  | prompt | model | StrOutputParser()                │
└─────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│          工厂函数（简洁版）                            │
│  stuff_chain = create_stuff_documents_chain(m, p)    │
│  rag_chain = create_retrieval_chain(retriever, sc)   │
│  返回 {"answer": str, "context": [Document]}         │
└─────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│          历史感知 RAG（追问场景必备）                   │
│  history_retriever = create_history_aware_retriever()│
│  先根据聊天历史改写查询 → 再检索                      │
└─────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│          高级检索器                                   │
│  MultiQueryRetriever            多查询融合            │
│  ContextualCompressionRetriever 上下文压缩过滤         │
│  SelfQueryRetriever             LLM 解析过滤条件      │
│  ParentDocumentRetriever        小 chunk 搜大 chunk 返│
│  EnsembleRetriever              多检索器结果混合       │
└─────────────────────────────────────────────────────┘
```

---

## 文件索引

| 文件 | 内容 |
|------|------|
| `LangChain-08-RAG.md` | 本教程 |
| `LangChain-08-RAG.html` | 飞书可复制版本 |
| `练习题.ipynb` | 本章练习题（Jupyter Notebook） |
| `练习题.html` | 练习题飞书可复制版本 |

---

> **下一步**：第 9 章将进入 **Agent** 的世界——让模型自主决策用哪个工具、按什么顺序执行。如果说 RAG 是"模型 + 知识"，Agent 就是"模型 + 行动"。
