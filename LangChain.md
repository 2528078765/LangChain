---
noteId: "fa243d20590a11f1acb249c0d84e7c98"
tags: []

---

# LangChain 学习大纲（总索引）

> 本文件是**章节索引 + 生成规范**。每个章节对应一个独立的 `LangChain-XX-章节名.md` 详细教程文件，格式参照 `LN/记忆系统/LangChain记忆系统.md`。

---

## 项目约定（生成章节文件时必须遵守）

### 运行环境
- Python 3.14，包管理器 `uv`，安装命令 `uv add <package>`
- `.env` 文件加载 API Key（`DEEPSEEK_API_KEY`、`DEEPSEEK_BASE_URL`），不硬编码
- Jupyter notebook（`.ipynb`）为主要开发介质，章节代码同时提供 `.py` 可运行版本

### 模型初始化（统一写法）
```python
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")
```

### 章节文件格式规范（参照 `LN/记忆系统/LangChain记忆系统.md`）

每个章节文件必须包含：
1. **版本说明**：标注基于的 LangChain 版本，用 `>` 引用块注明已废弃的 API
2. **"为什么需要 X"**：先讲问题背景和核心挑战，再讲 API——让读者理解**动机**而非死记 API
3. **核心抽象**：列出本章最关键的 1-3 个类/函数，标注 `langchain_xxx.xxx` 导入路径，用表格列出关键方法
4. **动手实验**：每节至少 1 个**完整可运行的代码 demo**（含 `print` 分隔线、交互式 `while True` 循环、`/Q` 退出等），代码后附 **"运行后观察"** 清单（3-5 条具体观察点）
5. **动手练习**：每个实验后跟 1 个练习任务（不给完整答案，给提示和思路），难度递进
6. **总结 + 推荐学习路线**：章节末尾的路线图
7. **文件索引**：列出本章对应的所有文件

### 代码风格
- Demo 统一交互式 CLI（`input()` 循环），方便读者跑起来感受
- 统一打印分隔线 `print("=" * 50)` 和状态提示 `[当前消息数：X]`
- 工具函数统一用 `@tool` 装饰器，带 Google 风格 docstring
- 中文注释，变量名用英文

---

## 章节索引

### 第一部分：基础链路（4 章）

---

### 第1章：概述与环境搭建

**文件名**：`LangChain-01-概述与环境搭建.md`

**学习目标**：理解 LangChain 是什么、能解决什么问题、生态全家桶各自分工。跑通第一个 "Hello World"。

**核心知识点**：
| 点 | 内容 |
|----|------|
| LangChain 定位 | 不是模型服务，是**编排框架**——负责把 LLM 调用、工具、检索、记忆串起来 |
| 生态四件套 | LangChain（编排）、LangSmith（调试/监控）、LangServe（部署）、LangGraph（有状态工作流） |
| 第一个调用 | `init_chat_model()` → `model.invoke("你好")` |
| 消息类型 | `SystemMessage`、`HumanMessage`、`AIMessage`、`ToolMessage`（用表格对比） |
| 基础调用流程 | Prompt → Model → Output（用文字 + 代码示意，不深入） |

**建议的动手实验**：
1. **Hello World**：加载 `.env`，初始化 DeepSeek 模型，`invoke("你好")` 拿到第一个回复
2. **消息角色实验**：分别用 `SystemMessage` + `HumanMessage` 调用，对比有无 system prompt 的回复差异
3. **交互式对话**：`while True` 循环 + `input()`，每次把用户输入发给模型，打印回复

**建议的动手练习**：
- 修改 system prompt，让模型用鲁迅风格回答
- 加一个 `/model` 命令查看当前使用的模型名

**关键洞察**（本章要传达的核心认知）：
1. LangChain 不做模型推理，它只负责"调用前组装参数、调用后解析结果"
2. `SystemMessage` 是唯一能可靠约束模型行为的机制——别用 `HumanMessage` 偷偷塞指令
3. 模型每次调用都是无状态的——这是后续 Memory 章节存在的根本原因

---

### 第2章：模型 (Models)

**文件名**：`LangChain-02-模型.md`

**学习目标**：掌握模型初始化、参数调优、多模型切换、token 计数。理解 `bind_tools()` 和 `with_structured_output()` 两个关键方法。

**核心知识点**：
| 点 | 内容 |
|----|------|
| 统一初始化 | `init_chat_model(model="deepseek-chat", model_provider="deepseek")` — 一行代码切模型 |
| 核心参数 | `temperature`（0=确定，1=发散）、`max_tokens`、`top_p`（核采样）——各参数什么场景用什么值 |
| Token 计数 | `model.get_num_tokens()` / `model.get_num_tokens_from_messages()` — 成本预估 |
| `bind_tools()` | 让模型知道有哪些工具可用，模型返回 `tool_calls` 而不是直接执行（这是 Agent 的基础） |
| `with_structured_output()` | 强制模型输出符合 Pydantic schema 的 JSON（比 prompt 约束可靠 10 倍） |
| 模型回退 | `model.with_fallbacks([backup_model])` — 主模型挂了自动切备用 |
| 缓存 | `InMemoryCache` / SQLite 缓存 — 相同输入不重复调用，省钱 |

**废弃警告**：旧的 `langchain.llms` 模块（`OpenAI()`、`ChatOpenAI()` 等类）已不推荐，统一用 `init_chat_model`。

**建议的动手实验**：
1. **参数调优实验**：同一 prompt，分别设 temperature=0 / 0.5 / 1.0，观察回复的确定性 vs 创造性
2. **Token 计数**：加载一段长文本，计算 token 数，估算单次调用成本
3. **bind_tools 初体验**：定义 1 个 `@tool` 函数，绑到模型上，观察模型何时返回 `tool_calls`（不执行）
4. **with_structured_output**：定义一个 Pydantic 模型 `class WeatherReport(BaseModel)`，让模型分析一段天气描述并输出结构化结果

**建议的动手练习**：
- 用 `with_fallbacks` 配置主模型 + 备用模型，模拟主模型不可用时的切换
- 用 `InMemoryCache` 缓存 `invoke` 结果，第二次同样输入观察是否命中缓存

**关键洞察**：
1. `init_chat_model` 是 1.0 后统一入口，不要再 `from langchain_openai import ChatOpenAI`——后者耦合了供应商
2. `bind_tools` 只是**声明**工具，不执行——执行是 Agent 的事（第10章）
3. `with_structured_output` 底层用模型的 function calling / JSON mode，比手写正则解析可靠得多
4. DeepSeek 的 tokenizer 与 OpenAI 不同——`get_num_tokens` 的结果是近似值，做成本预估 OK，做精确计算不够

---

### 第3章：提示词 (Prompts)

**文件名**：`LangChain-03-提示词.md`

**学习目标**：掌握 PromptTemplate、ChatPromptTemplate、Few-shot、MessagesPlaceholder。理解"提示词工程是 LLM 应用的核心杠杆"。

**核心知识点**：
| 点 | 内容 |
|----|------|
| `PromptTemplate` | 字符串模板 `from_template("你好，{name}")`，`.invoke()` / `.format()` |
| `ChatPromptTemplate` | 消息列表模板，`from_messages([("system", "..."), ("human", "{input}")])` |
| 变量注入 | 单个变量、字典、部分填充（`partial`） |
| `MessagesPlaceholder` | 为聊天历史、多模态内容预留位置（Memory 章依赖此概念） |
| Few-shot | `FewShotChatMessagePromptTemplate` — 给模型几个示例教会它输出格式 |
| 示例选择器 | `SemanticSimilarityExampleSelector` — 从示例库中根据语义相似度挑最相关的 few-shot |
| Pipeline Prompt | 多个模板串联（实际场景少用，LCEL 更灵活） |

**废弃警告**：旧的 `PromptTemplate.from_template()` 仍可用，但新项目优先用 `ChatPromptTemplate`——`SystemMessage` + `HumanMessage` 分离比纯字符串拼接更可控。

**建议的动手实验**：
1. **模板基础**：用 `ChatPromptTemplate` 构建翻译助手，传入 `{source_lang}` `{target_lang}` `{text}` 三个变量
2. **Few-shot 实验**：给模型 3 个"用户问题 → SQL"的示例，再问一个新问题，观察输出格式是否与示例一致
3. **示例选择器**：准备 10 条示例，用 `SemanticSimilarityExampleSelector` + 向量存储，根据用户输入自动选最相关的 2 条
4. **MessagesPlaceholder**：构建聊天模板，用 `MessagesPlaceholder` 给聊天历史占位，手动塞入历史消息

**建议的动手练习**：
- 写两个版本的 prompt（好 prompt vs 差 prompt），让模型做同一任务，对比效果
- 用 `partial` 预设 `target_lang="英文"`，创建一个"专门翻译成英文"的模板变体

**关键洞察**：
1. Prompt 是 LLM 应用里**投资回报率最高**的优化点——同样的模型，好 prompt 效果可以差 10 倍
2. `ChatPromptTemplate` 比 `PromptTemplate` 更适合对话场景——system/human 分离，不会被模型混淆
3. Few-shot 的本质：模型的 in-context learning 能力比你想象的强，示例远比长篇指令有效
4. `MessagesPlaceholder` 不是"可选的高级特性"——没有它就无法做多轮对话和 Memory

---

### 第4章：LCEL（LangChain 表达式语言）

**文件名**：`LangChain-04-LCEL.md`

**学习目标**：用 `|` 管道语法构建链，理解 `RunnableParallel`、`RunnablePassthrough`、`RunnableLambda`、`RunnableBranch`。**本章是整个课程最重要的单章——后续所有章节的代码都用 LCEL 写。**

**核心知识点**：
| 点 | 内容 |
|----|------|
| `|` 管道 | `prompt \| model \| parser` — 从左到右数据流，.invoke() 触发 |
| `RunnablePassthrough` | 把输入原封不动传下去，常用于并行分支中保留原始输入 |
| `RunnableParallel` | 字典形式 `{"a": chain1, "b": chain2}`，多个分支**同时执行** |
| `RunnableLambda` | 把普通 Python 函数包装成 Runnable，`RunnableLambda(lambda x: x.upper())` |
| `RunnableBranch` | `((条件1, 分支1), (条件2, 分支2), 默认分支)` — LCEL 版的 if/elif/else |
| `.bind()` | 给 Runnable 预绑定参数，如 `prompt.bind(lang="英文")` |
| `.with_fallbacks()` | 容错链，主 Runnable 失败时自动切备用 |
| `.with_retry()` | 失败自动重试 N 次 |
| 调用三件套 | `.invoke()` 单次、`.batch()` 批量、`.stream()` 流式 |
| 调试技巧 | 在管道中插入 `RunnableLambda(print)` 打印中间结果 |

**废弃警告**：
- **第4章不讲** `LLMChain`、`SimpleSequentialChain`、`SequentialChain`、`RouterChain`、`TransformChain`——这些都是旧 API，已废弃。如果读者在其他教程看到这些类名，知道它们是过时的即可。
- **第4章不是"旧 Chains 的替代品"**，而是直接讲 LCEL。旧 Chain 类在"历史备注"一节中一句话带过即可。

**建议的动手实验**：
1. **第一个管道**：`prompt | model | StrOutputParser()`，对比直接用 `model.invoke()` 的区别
2. **并行分支**：`RunnableParallel` 同时做翻译 + 摘要，观察两个分支并发执行
3. **条件分支**：`RunnableBranch` 根据用户输入语言（中文/英文/其他）走不同的 prompt 模板
4. **Lambda 插桩**：在管道中插入 `RunnableLambda(lambda x: print(f"中间结果：{x}") or x)`，观察数据流
5. **重试与容错**：模拟模型调用失败，`.with_retry(stop_after_attempt=3)` + `.with_fallbacks()`

**建议的动手练习**：
- 构建一个三阶段管道：翻译 → 摘要 → 提取关键词，每阶段用不同的 prompt
- 用 `RunnableLambda` 实现一个 token 计数器，统计每步的 token 消耗

**关键洞察**：
1. LCEL 的 `|` 不是装饰语法，它背后是完整的流式、异步、并行、重试基础设施——**免费的**
2. `RunnableParallel` 里的分支是**真正并行**的（模型调用并发发出），不是顺序执行
3. 旧 Chain 类的本质问题：每类 Chain 都要学一套新 API。LCEL 只有一种语法，万物皆是 `|`
4. 调试 LCEL 管道：在任意位置插 `RunnableLambda(print)` 就是最轻量的"断点"

---

### 第二部分：上下文与知识（4 章）

---

### 第5章：记忆系统

**文件名**：`LangChain-05-记忆系统.md`

**说明**：本章已有完整的教程文件 `LN/记忆系统/LangChain记忆系统.md`。此处只写索引概要，生成时**直接引用该文件的精简版**或做章节间衔接。

**学习目标**：理解 LLM 无状态问题和记忆的本质。掌握 `BaseChatMessageHistory` / `InMemoryChatMessageHistory`（底层）、LangGraph `MemorySaver` + `SqliteSaver`（现代方案）、消息裁剪与摘要策略、`BaseStore` 跨会话记忆。

**核心知识点**：
| 点 | 内容 |
|----|------|
| 记忆的本质 | 把上一次的消息保存下来，下一次塞回去——不是魔法 |
| 底层接口 | `BaseChatMessageHistory`（5 个方法：add_message、add_messages、clear、messages、a* 变体） |
| 内置实现 | `InMemoryChatMessageHistory` — 纯内存，进程重启即丢失 |
| 现代方案 | LangGraph `checkpointer`（`MemorySaver` / `SqliteSaver` / `PostgresSaver`）替代旧的 `RunnableWithMessageHistory` |
| 会话隔离 | `thread_id`（config 中的 `configurable`）隔离不同用户/会话 |
| 消息裁剪 | `trim_messages()` — token 超限时按策略裁剪 |
| 摘要策略 | Buffer + Summary 混合方案 — 最近 N 轮完整 + 更早的用摘要 |
| 跨会话记忆 | `BaseStore` + `InMemoryStore` — 全局存储用户偏好 |

**废弃警告**：
- `ConversationBufferMemory`、`ConversationSummaryMemory` 等 `langchain.memory` 模块**已完全移除**
- `RunnableWithMessageHistory` **已弃用**（1.3.3 标记，2.0 移除），迁移到 LangGraph checkpointer
- 大量中文教程仍基于这些废弃 API，学习时要识别

**关键洞察**：
1. 记忆不是独立模块——每条消息就是一个对象（HumanMessage/AIMessage/ToolMessage），存储 → 回传即可
2. 真正的问题不是"怎么存"，而是"存什么"和"存多少"——token 窗口是硬约束
3. checkpointer 替代了 Memory 类 + RunnableWithMessageHistory 两个旧概念，一个概念做两件事

---

### 第6章：文档处理与加载

**文件名**：`LangChain-06-文档处理.md`

**学习目标**：掌握从各种数据源加载文档、用合适的策略分割文本。理解 chunk 设计对 RAG 质量的决定性影响。

**核心知识点**：
| 点 | 内容 |
|----|------|
| Document 对象 | `page_content`（文本内容）+ `metadata`（来源、页码等）— 这是 LangChain 中数据的基本单元 |
| 加载器 | `TextLoader`、`CSVLoader`、`JSONLoader`、`PyPDFLoader`、`WebBaseLoader` |
| 目录加载 | `DirectoryLoader` 批量加载文件夹 |
| `RecursiveCharacterTextSplitter` | **最重要**的分割器——按 `\n\n` → `\n` → ` ` → `""` 优先级递归切分 |
| chunk_size | 每个 chunk 的最大字符数——太大检索不准，太小丢失上下文 |
| chunk_overlap | 相邻 chunk 的重叠字符数——防止关键信息被切断在两段之间 |
| 专用分割器 | `MarkdownHeaderTextSplitter`（按标题层级切）、`PythonCodeTextSplitter`（按函数/类切）、`TokenTextSplitter`（按 token 数切） |
| 多模态加载 | 图片、表格（Unstructured 库）——简要提及即可 |

**建议的动手实验**：
1. **加载 PDF**：用 `PyPDFLoader` 加载一个 PDF，观察 `Document` 对象的结构
2. **分割实验**：同一文本，分别设 `chunk_size=200/500/1000`，`chunk_overlap=0/50/100`，对比分出的 chunks 数量和内容连贯性
3. **Markdown 分割**：加载一篇带标题层级的 Markdown 文档，用 `MarkdownHeaderTextSplitter` 按 `#`/`##`/`###` 分割，观察 metadata 中的标题信息
4. **网页加载**：`WebBaseLoader` 加载一篇技术文章，分割后检查 chunk 质量

**建议的动手练习**：
- 加载一个 PDF，建立一个小型向量检索器（衔接第7章），测试不同 chunk_size 对检索准确率的影响
- 用 `DirectoryLoader` 批量加载一个文件夹下的所有 `.txt` 文件

**关键洞察**：
1. Chunk 设计是 RAG 的**第一道质量关口**——chunk 质量差，后面的检索和生成都不可能好
2. `chunk_overlap` 不是越大越好——太大产生冗余，太小切断关键信息，200-500 字文档用 50，长文档用 100-200
3. `RecursiveCharacterTextSplitter` 是 90% 场景的首选——除非你有明确的标题层级（用 Markdown）或代码（用 Code splitter）
4. metadata 不要忽视——后续检索时可以按来源、页码、章节过滤，这是高级 RAG 的基础

---

### 第7章：Embeddings 与向量存储

**文件名**：`LangChain-07-Embeddings与向量存储.md`

**学习目标**：理解 Embedding 的原理，掌握向量化 + 存储 + 相似度检索的完整流程。

**核心知识点**：
| 点 | 内容 |
|----|------|
| Embedding 本质 | 把文本映射为高维空间中的点，语义相近的文本距离近 |
| 嵌入模型 | OpenAI `text-embedding-3-small/large`、DeepSeek embedding（若有）、开源 BGE/M3E |
| `embed_documents()` | 批量向量化文档列表 |
| `embed_query()` | 向量化查询文本 |
| Chroma | 轻量级开源向量数据库，本地开发首选 |
| FAISS | Meta 开源，高性能，无持久化（需手动 save/load） |
| 生产级方案 | Milvus、Pinecone、Qdrant、Weaviate — 简要对比表格 |
| `similarity_search()` | 基础相似度检索 |
| `similarity_search_with_score()` | 带相似度分数——可以设定阈值过滤低相关结果 |
| MMR 检索 | `max_marginal_relevance_search()` — 平衡相关性和多样性 |
| 元数据过滤 | `vectorstore.similarity_search("query", filter={"source": "book_A"})` |
| `as_retriever()` | 把 vectorstore 转为 Retriever 对象（RAG 章的前置概念） |

**建议的动手实验**：
1. **Embedding 初体验**：分别对"你好"、"您好"、"今天天气真好"做 embedding，计算两两余弦相似度，感受语义距离
2. **Chroma 全流程**：加载文档 → 分割 → embedding → 存入 Chroma → `similarity_search("你的问题")`
3. **相似度分数**：用 `similarity_search_with_score` 检索，设定 score 阈值过滤低质量结果
4. **MMR 对比**：同一查询分别用 `similarity_search` 和 `max_marginal_relevance_search`，观察 MMR 返回结果更多样

**建议的动手练习**：
- 搭建一个"本地代码库搜索"：加载项目中的 `.py` 文件，embedding 后存入 Chroma，用自然语言搜代码
- 对比不同 embedding 模型（DeepSeek vs 开源 BGE）在同一查询下的检索效果

**关键洞察**：
1. Embedding 模型的选择比向量数据库的选择更重要——差的向量，再好的数据库也检索不准
2. Chroma 适合开发原型，生产环境考虑 Qdrant（高性能）或 Milvus（大规模）
3. `similarity_search` 返回的 top-k 不是越多越好——k=4 通常比 k=10 的生成质量更高（噪声更少）
4. MMR 的价值：避免返回"内容高度重复只是措辞不同"的 top-k，让模型看到更多样化的上下文

---

### 第8章：RAG（检索增强生成）

**文件名**：`LangChain-08-RAG.md`

**学习目标**：掌握 RAG 的端到端流程和 LCEL 写法。理解多种检索器类型及其适用场景。

**核心知识点**：
| 点 | 内容 |
|----|------|
| RAG 本质 | 检索相关文档 → 塞进 prompt 作为上下文 → 模型基于上下文回答（不是"训练"模型） |
| 基础 RAG 管道 | `{"context": retriever, "question": RunnablePassthrough()} \| prompt \| model \| parser` |
| `create_stuff_documents_chain` | 把检索到的文档列表"塞"进 prompt |
| `create_retrieval_chain` | 组合 retriever + stuff chain |
| `create_history_aware_retriever` | 结合聊天历史改写查询（例如用户说"那上次那个呢？"→ 改写为具体问题再检索） |
| `MultiQueryRetriever` | 一个查询生成多个变体，分别检索，合并去重——提高召回率 |
| `ContextualCompressionRetriever` | 检索后用 LLM 过滤无关内容——"上下文字典压缩" |
| `SelfQueryRetriever` | 从用户问题中自动提取 metadata filter（如"2024 年的论文"→ filter year=2024） |
| `ParentDocumentRetriever` | 检索小 chunk，返回大 chunk（父文档）— 平衡检索精度和上下文完整性 |
| `EnsembleRetriever` | 混合多个检索器（如 BM25 关键词 + 向量语义），加权合并 |
| 高级技术概览 | RAG-Fusion、HyDE（假设文档嵌入）、Corrective RAG——一句话说清每种做什么，不展开 |

**建议的动手实验**：
1. **基础 RAG**：用 LCEL 搭建完整的 文档加载→分割→向量化→检索→生成 管道，做一个 PDF 问答机器人
2. **历史感知检索**：给 RAG 加上聊天历史，用户追问"那个作者还写了什么？"时能正确检索
3. **多查询检索**：对比 `MultiQueryRetriever` 和普通 retriever 的召回率差异
4. **上下文压缩**：用 `ContextualCompressionRetriever` 过滤检索结果中的噪音

**建议的动手练习**：
- 用 `EnsembleRetriever` 混合 Chroma 向量检索 + BM25 关键词检索，观察混合检索对中英混合查询的提升
- 对比 `SelfQueryRetriever` 的效果：给定"帮我找 2023 年发表的关于 LLM 安全的论文"，观察是否能自动提取年份过滤

**关键洞察**：
1. RAG 的瓶颈通常在**检索**而非生成——检索到的文档不相关，模型再强也白搭
2. `create_history_aware_retriever` 是 RAG 聊天机器人**必不可少**的组件——没有它，追问场景的检索质量断崖下降
3. 高级检索器（MultiQuery、Compression、SelfQuery）不是"高级"才用——基础 RAG 遇到检索不准时就应该考虑
4. 永远用 LCEL 写 RAG，不要用旧的 `RetrievalQA` 类——LCEL 让你能自由插入自定义步骤

---

### 第三部分：智能体（3 章）

---

### 第9章：Tool 工具定义

**文件名**：`LangChain-09-Tools工具.md`

**学习目标**：掌握工具的定义、参数设计、错误处理。理解"工具是 Agent 的手"。

**核心知识点**：
| 点 | 内容 |
|----|------|
| `@tool` 装饰器 | 把普通 Python 函数变成 LangChain Tool——最简方式 |
| Tool 的 docstring | 决定模型**何时**调用该工具——docstring 是给模型看的"使用说明书" |
| 参数类型标注 | 类型标注 → 自动生成 JSON Schema，模型据此填参数 |
| `StructuredTool` | 当函数签名不够表达参数约束时，手动定义 input_schema |
| `tool()` 工厂函数 | `tool(func, name="...", description="...")` — 不用装饰器的等价写法 |
| 工具的错误处理 | `handle_tool_error=True` + `handle_validation_error` — 工具报错时把错误信息返回模型让它自我纠正 |
| 内置工具 | `TavilySearchResults`（搜索）、`PythonREPLTool`（执行代码）、`ShellTool`——介绍但不深入 |
| 工具设计原则 | 单一职责、原子性、幂等性、自描述（靠 docstring） |

**建议的动手实验**：
1. **第一个 Tool**：用 `@tool` 装饰器写一个天气查询函数，观察 docstring 如何影响模型调用
2. **多工具定义**：同时定义 `get_weather`、`get_time`、`calculate` 三个工具，`bind_tools` 后观察模型如何选择
3. **错误处理**：故意让工具抛出异常，对比有/无 `handle_tool_error` 时模型的反应
4. **StructuredTool**：定义一个带复杂参数的搜索工具（如 `SearchTool(query, max_results, source, date_range)`），用 Pydantic 定义 input_schema

**建议的动手练习**：
- 写一个"文件管理"工具集：`read_file(path)`、`write_file(path, content)`、`list_dir(path)`，然后用 `bind_tools` 给模型，测试模型能否正确选择工具
- 写两个 docstring 质量不同的工具，观察模型调用正确率的差异

**关键洞察**：
1. **工具名称和 docstring 比代码更重要**——模型靠它们决定何时调用、怎么填参数，代码写得再好，docstring 模糊模型就乱调
2. docstring 必须包含：是什么、何时用、每个参数的含义和格式
3. 工具应该"原子化"——一个工具做一件事，别把查询天气和发送邮件写在一个函数里
4. `handle_tool_error` 是生产必备——模型调用工具传错参数是常态，让它看到报错信息后自我纠正比直接失败好得多

---

### 第10章：Agent 智能体

**文件名**：`LangChain-10-Agent智能体.md`

**学习目标**：理解 Agent 循环（观察→思考→行动→观察）。掌握 `create_agent` 的用法和 Agent 调试方法。

**核心知识点**：
| 点 | 内容 |
|----|------|
| Agent 本质 | 一个循环：LLM 决定"下一步做什么" → 调用工具 → 拿到结果 → 再思考 → 直到输出最终答案 |
| `create_agent()` | **现代标准创建方式**：`create_agent(model, tools, checkpointer, system_prompt)` |
| agent.invoke() | 传入 `{"messages": [HumanMessage("...")]}`，返回的消息列表包含所有中间步骤 |
| 中间步骤 | 返回的 messages 中包含 `AIMessage(tool_calls=[...])` + `ToolMessage(...)` 对 |
| `checkpointer` | 给 Agent 加记忆（第5章知识应用） |
| 调试技巧 | 遍历结果 messages，区分最终回复 vs 中间工具调用 |
| `agent.get_state()` | 查看当前会话的完整状态（消息历史） |
| `stream_mode` | `"values"`（每步完整状态）、`"messages"`（仅新消息）、`"updates"`（变更内容） |
| ReAct 模式 | Reasoning + Acting——先思考再行动，Agent 的底层逻辑 |
| Agent 类型对比 | OpenAI Tools Agent vs ReAct Agent vs 旧 AgentExecutor——现代 Agent 统一用 `create_agent` |

**废弃警告**：
- 旧的 `AgentExecutor`、`create_openai_tools_agent`、`create_react_agent` 等分散的创建函数**已统一为 `create_agent`**
- 旧 `AgentType` 枚举已废弃

**建议的动手实验**：
1. **第一个 Agent**：温度查询 + 计算器工具，`create_agent` 创建，观察 Agent 如何决定调哪个工具
2. **多步推理**：定义一个"需要两步才能回答"的场景（如"北京和上海哪个更热？"），观察 Agent 先查北京天气、再查上海天气、最后比较
3. **中间步骤可视化**：每次 `agent.invoke` 后遍历所有 messages，打印每一步的"思考→工具调用→工具返回"
4. **带记忆的 Agent**：传入 `MemorySaver` checkpointer，实现多轮对话 Agent（衔接第5章）
5. **流式 Agent**：用 `agent.stream(..., stream_mode="updates")` 实时观察 Agent 的每一步决策

**建议的动手练习**：
- 做一个"个人助手 Agent"：天气 + 时间 + 记事本（文件读写），多轮对话测试
- 给 Agent 加一个"人工确认"环节：在执行写文件操作前，要求用户确认

**关键洞察**：
1. Agent 不是"更聪明的模型"——它是**模型 + 工具 + 循环**的组合，循环是 Agent 的核心
2. `create_agent` 返回一个 `CompiledGraph`（LangGraph），比旧 AgentExecutor 更灵活、可定制
3. Agent 的 messages 列表就是"思考链"——每步推理、每次工具调用、每次工具返回全在其中
4. Agent 的 token 消耗是普通 LLM 调用的 3-10 倍——因为中间步骤也在消耗 token
5. Agent 失败的第一原因不是模型笨，而是**工具描述不清**或**工具数量太多**让模型选择困难

---

### 第11章：Agent 高级模式与 LangGraph 入门

**文件名**：`LangChain-11-Agent高级与LangGraph.md`

**学习目标**：理解 LangGraph 的基本概念（StateGraph、节点、边、条件边）。能用 LangGraph 定制 Agent 流程。

**核心知识点**：
| 点 | 内容 |
|----|------|
| 为什么需要 LangGraph | `create_agent` 的流程是固定的（思考→工具→思考），需要自定义流程时就要 LangGraph |
| StateGraph | 定义状态对象 + 节点（处理函数）+ 边（流转规则）→ 编译成可执行的 Graph |
| State | `TypedDict` 或 Pydantic `BaseModel`，定义图内流转的数据结构 |
| 节点 | Python 函数，接收 State 返回部分 State 更新 |
| 普通边 | A → B 固定流转 |
| 条件边 | 根据 State 中的某个字段决定下一步去哪里 |
| `add_messages` reducer | 特殊的 State key，自动追加消息而非覆盖 |
| `compile(checkpointer=...)` | 编译图 + 传入 checkpointer 获得持久化能力 |
| 自定义 Agent 流程 | 在工具调用后插入自定义节点（如"人工审批"、"日志"、"查询改写"） |
| 多 Agent 模式 | 概览：Supervisor Agent（一个主 Agent 调度多个子 Agent）、Swarm 模式 |
| LangGraph Platform | 云端部署 LangGraph 应用（简要提及） |

**建议的动手实验**：
1. **第一个 Graph**：两个节点 A→B，节点 A 给消息加前缀，节点 B 回复用户
2. **条件分支**：A 之后根据用户意图走"查询知识库"或"直接回复"两条路径
3. **手工实现 Agent 循环**：不调 `create_agent`，用 LangGraph 手写一个 ReAct Agent——`agent_node` → `should_continue`（条件边：有 tool_call → `tool_node`，无 → END），深刻理解 Agent 底层机制
4. **插入自定义节点**：在手写 Agent 的工具节点后插入"摘要节点"——当消息超过阈值时自动摘要

**建议的动手练习**：
- 在手工实现的 Agent 循环中加入"人工确认节点"：调用涉及文件写入的工具前暂停，等用户输入 `confirm`
- 实现一个简单的 Supervisor Agent：一个主 Agent 根据问题类型路由到"天气专家"或"计算专家"

**关键洞察**：
1. `create_agent` 只是一个预配置的 LangGraph——拆开来看就是 agent_node + tool_node + 条件边
2. 条件边是 LangGraph 的灵魂——没有它就没有 Agent 循环，只有流水线
3. State 中 `add_messages` reducer 是 LangGraph 为聊天场景专门设计的——自动处理消息追加、tool_call 与 ToolMessage 配对
4. 从 `create_agent` 到手工 LangGraph 不是"从入门到高级"——当你需要 Agent 做超出标准循环的事，就必须用 LangGraph

---

### 第四部分：生产化（4 章）

---

### 第12章：流式输出与 Callbacks

**文件名**：`LangChain-12-流式输出与Callbacks.md`

**学习目标**：掌握 `.stream()` / `.astream()` 流式输出，理解 Callback 事件系统，实现 Token 级别实时展示。

**核心知识点**：
| 点 | 内容 |
|----|------|
| `.stream()` | 流式输出，每次 yield 一个 chunk |
| `stream_mode` | `"values"` — 每步完整状态；`"messages"` — 仅新消息；`"updates"` — 变更；`"events"` — 全部事件；`"custom"` — 自定义 |
| `.astream()` | 异步流式（配合 FastAPI 做 SSE） |
| `.astream_events()` | 最细粒度的事件流，能看到每个 `on_llm_start`、`on_llm_end` 等 |
| `BaseCallbackHandler` | 自定义回调处理器基类 |
| 核心事件 | `on_llm_start`、`on_llm_end`、`on_llm_error`、`on_tool_start`、`on_tool_end`、`on_chain_start`、`on_chain_end` |
| 回调用途 | Token 计数与成本监控、日志记录、速率限制、缓存命中率统计 |
| SSE | Server-Sent Events——前端流式消费的标准方式 |
| `get_openai_callback()` | 上下文管理器，获取单次调用的 token 消耗和费用 |

**建议的动手实验**：
1. **Token 级流式**：用 `.stream()` 逐 token 打印模型回复，实现打字机效果
2. **stream_mode 对比**：同一个 Agent 调用，分别用 `"values"` / `"updates"` / `"messages"` 模式，对比输出差异
3. **自定义 Callback**：继承 `BaseCallbackHandler`，实现 `on_llm_start` + `on_llm_end`，统计每次调用的 token 消耗
4. **事件流监控**：用 `.astream_events()` 捕获 Agent 执行的全过程事件，打印每个步骤的耗时

**建议的动手练习**：
- 实现一个"流式 Agent 聊天终端"：打字机效果 + 实时显示当前正在调用的工具名
- 用自定义 Callback 实现"当日 Token 总量超限时发警告"

**关键洞察**：
1. `.stream()` 不是"锦上添花的 UI 特性"——它是用户体验的**硬需求**。用户等 10 秒看到完整回复 vs 每秒看到新 token，前者会以为系统卡死了
2. `stream_mode="updates"` 看 Agent 的决策过程最直观——每一步做了什么一目了然
3. Callback 是 LangChain 的"AOP（面向切面编程）"——不改业务代码就能注入监控、日志、成本控制
4. 不要在生产环境用 `stream_mode="events"`——事件量巨大，`"updates"` 或 `"messages"` 足够

---

### 第13章：结构化输出

**文件名**：`LangChain-13-结构化输出.md`

**学习目标**：掌握 `with_structured_output()`、PydanticOutputParser、多种输出解析器。让 LLM 输出可被程序消费的结构化数据。

**核心知识点**：
| 点 | 内容 |
|----|------|
| `model.with_structured_output()` | **最推荐**——用模型的 function calling / JSON mode 原生保证结构化输出 |
| Pydantic Schema | 定义 `class MyOutput(BaseModel)` 作为输出模板 |
| `StrOutputParser` | 提取纯文本（LangChain 输出默认是 AIMessage 对象，需解析） |
| `PydanticOutputParser` | Prompt 引导模型输出 JSON → Pydantic 解析（**不如 with_structured_output 可靠**） |
| `JsonOutputParser` | 输出 JSON dict（不校验 schema） |
| `CommaSeparatedListOutputParser` | 输出列表 `["a", "b", "c"]` |
| `OutputFixingParser` | 包装另一个 parser，格式不对时自动调 LLM 修复（成本高） |
| `RetryOutputParser` | 格式不对时重新调用模型（成本更高） |
| 流式 + 结构化 | `model.with_structured_output(..., method="json_mode")` + `.stream()` |
| 选择建议 | `with_structured_output` > PydanticOutputParser > 正则提取 |

**建议的动手实验**：
1. **with_structured_output 基础**：定义 `class MovieReview(BaseModel)`（片名、评分、一句话评价），让模型分析一段影评后输出结构化结果
2. **嵌套 Schema**：定义包含嵌套对象的 Pydantic 模型（如 `Person` 包含 `Address`），观察模型处理复杂结构的能力
3. **Parser 对比**：同一任务，分别用 `with_structured_output`、`PydanticOutputParser`（prompt 引导）、`JsonOutputParser`，对比成功率
4. **OutputFixingParser**：故意让模型输出错误格式，用 `OutputFixingParser` 修复
5. **流式 + 结构化**：用 `.stream()` 流式生成结构化输出（观察 JSON 是逐步出现的）

**建议的动手练习**：
- 做一个"简历解析器"：输入一段自由格式的简历文本，输出结构化的 `Resume(BaseModel)`（姓名、学历、工作经历列表、技能列表）
- 对比两个模型的 `with_structured_output` 效果（DeepSeek vs 另一个你有的模型）

**关键洞察**：
1. **首选永远是 `with_structured_output()`**——它用的是模型原生的 structured output 能力，可靠性远超 prompt 引导
2. `PydanticOutputParser` 的坑：它只是把 Pydantic schema 序列化为 JSON schema 字符串塞进 prompt，模型可能不遵守。仅在没有 function calling 的旧模型上使用
3. `OutputFixingParser` 的隐藏成本：修复格式失败会再调一次模型，按 token 计费
4. 结构化输出的最终目标是**让程序消费，不是人消费**——少了这一步，LLM 应用就无法接入业务流程

---

### 第14章：部署与最佳实践

**文件名**：`LangChain-14-部署与最佳实践.md`

**学习目标**：理解如何把 LangChain 应用部署为 API。掌握成本控制、错误处理、缓存策略。了解 LangServe 和 LangSmith。

**核心知识点**：
| 点 | 内容 |
|----|------|
| LangServe | `langserve add_routes(app, chain)` → 自动生成 REST API + `/playground` 调试页 |
| FastAPI 集成 | LangServe 基于 FastAPI，可以用 `@app.middleware` 等所有 FastAPI 特性 |
| 流式部署 | FastAPI `StreamingResponse` + `chain.astream()` → SSE |
| 成本控制 | 缓存（InMemoryCache / Redis GPCache）+ Prompt 压缩 + 选择更便宜的模型处理简单任务 |
| 错误处理 | `.with_retry()` + `.with_fallbacks()` + try/except 包裹 invoke |
| 速率限制 | FastAPI middleware + `semaphore` 限制并发调用数 |
| LangSmith | Trace 追踪、数据集管理、A/B 实验、回归测试、线上监控 |
| 安全 | 不暴露原始 API Key 给前端、输入过滤、输出审查、tool 权限控制 |
| 容器化 | Dockerfile 模板、环境变量注入、健康检查 |

**建议的动手实验**：
1. **LangServe 部署**：把一个 RAG chain 用 `langserve.add_routes` 暴露为 API，访问 `/playground` 调试
2. **流式 API**：用 FastAPI + SSE 部署流式 Agent，浏览器端逐 token 展示
3. **LangSmith 追踪**：设置环境变量启用 LangSmith，跑一次调用后在 LangSmith 面板查看完整 trace
4. **缓存实验**：对比有缓存和无缓存的调用耗时 + 成本差异

**建议的动手练习**：
- 把之前的"带记忆天气 Agent"用 LangServe 部署，写一个简单的前端页面调用
- 用 FastAPI middleware 实现 IP 级别速率限制

**关键洞察**：
1. LangServe 的价值不在"省代码"——它是让你 5 分钟内拥有 playground 调试页，迭代效率提升 10 倍
2. 生产环境的 token 成本 80% 来自重复调用——缓存（Redis/GPTCache）是最便宜的优化
3. LangSmith 的 trace 不是"出问题才看"——开发阶段就应该开着，每个环节的耗时和 token 一目了然
4. 安全不是"部署前检查一下"——tool 权限控制（如禁止 Agent 执行 `rm -rf`）要从开发第一天就设计

---

### 第15章：实战项目

**文件名**：`LangChain-15-实战项目.md`

**学习目标**：串联前 14 章知识，完成 3 个难度递进的完整项目。每个项目给出需求描述、架构图（文字版）、关键代码骨架、验收标准。

**项目 1：智能文档问答机器人（难度 ⭐⭐）**
- 技术栈：PyPDFLoader + RecursiveCharacterTextSplitter + Chroma + LCEL RAG
- 功能：上传 PDF → 提问 → 回答（带引用来源）
- 验收标准：能回答"第3章讲什么？""作者的核心观点是什么？"

**项目 2：个人 AI 助手 Agent（难度 ⭐⭐⭐）**
- 技术栈：`create_agent` + 自定义 Tools + MemorySaver + LangServe
- 功能：天气查询、网页搜索、文件管理、定时提醒、多轮对话
- 验收标准：能进行 5 轮以上不跑偏的多轮对话；能根据上下文选择合适的工具

**项目 3：全栈知识库应用（难度 ⭐⭐⭐⭐）**
- 技术栈：LangGraph 自定义 Agent 流程 + Chroma + FastAPI + LangServe + 前端（Streamlit 或简单 HTML）
- 功能：上传多文档构建知识库 → 支持追问和澄清 → 不确定时说"不知道"并建议搜索方向 → 用户反馈机制
- 验收标准：多文档跨文档问答；追问时能关联前文；流式输出到前端

---

## 学习路线与课程地图

```
          第1章 概述 ──→ 第2章 模型 ──→ 第3章 提示词 ──→ 第4章 LCEL ★
                                                              │
                         ┌────────────────────────────────────┘
                         ↓
          第5章 记忆 ←── 第6章 文档处理 ←── 第7章 Embeddings ←── 第8章 RAG
              │                                                    
              └──────────────────────────────────────────────────→ 第9章 Tools
                                                                       │
                                                                       ↓
          第12章 流式 ←── 第13章 结构化输出 ←── 第11章 LangGraph ←── 第10章 Agent
              │                                                          │
              └──────────────────────────────────────────────────────────┘
                         ↓
          第14章 部署 ──→ 第15章 实战项目
```

**依赖关系**（箭头 = "学了X才能学Y"）：
- 第4章 LCEL 是**枢纽**——第5-15章的所有代码都用它写
- 第5章 Memory → 第10章 Agent（Agent 用 checkpointer 做记忆）
- 第6-7 章 → 第8章 RAG（文档+向量 = RAG 基础）
- 第8章 RAG + 第9章 Tools → 第10章 Agent（Agent 常结合 RAG）
- 第10章 Agent → 第11章 LangGraph（Agent 底层就是 LangGraph）

---

## 关键 API 速查（废弃 vs 现代对照）

| 场景 | ❌ 废弃/不推荐 | ✅ 现代写法 |
|------|---------------|------------|
| 模型初始化 | `ChatOpenAI(model="gpt-4")` | `init_chat_model(model="...", model_provider="...")` |
| 链 | `LLMChain(llm, prompt)` | `prompt \| model \| parser` |
| 顺序链 | `SimpleSequentialChain` | LCEL `\|` 串联 |
| 对话记忆 | `ConversationBufferMemory` 等 | LangGraph `checkpointer` |
| 带记忆的链 | `RunnableWithMessageHistory` | `checkpointer` + `thread_id` config |
| Agent | `AgentExecutor` + `create_openai_tools_agent` | `create_agent()` |
| RAG | `RetrievalQA.from_chain_type()` | `create_retrieval_chain()` + LCEL |
| 模型绑定工具 | 旧 `bind_functions()` | `model.bind_tools([...])` |
| 结构化输出 | `PydanticOutputParser` + prompt 引导 | `model.with_structured_output(Schema)` |
| 工具定义 | 旧 `Tool` 类 | `@tool` 装饰器 |

---

> **学习建议**：第4章（LCEL）是全教程最重要的单章。学完它之后，后面的每一章你都能看懂代码结构。建议在第4章多花 2-3 天做实验，彻底吃透 `|`、`RunnableParallel`、`RunnableLambda` 三个概念后再继续。
