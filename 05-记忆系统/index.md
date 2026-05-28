---
noteId: "d8f2ac40590f11f1acb249c0d84e7c98"
tags: []

---

# 第5章：记忆系统

> 本章已有完整的教程文件，位于 `LN/记忆系统/LangChain记忆系统.md`

## 已有资源

| 文件 | 路径 |
|------|------|
| 教程 | `../LN/记忆系统/LangChain记忆系统.md` |
| HTML版 | `../LN/记忆系统/LangChain记忆系统.html` |
| 实验代码 | `../LN/记忆系统/动手实验1.py` ~ `动手实验5.py` |
| 练习题 | `../LN/记忆系统/遍历练习题.ipynb` |

## 核心内容概要

- **BaseChatMessageHistory + InMemoryChatMessageHistory**：底层消息历史接口，所有记忆系统的基础抽象。`add_messages()` 追加消息，`get_messages()` 获取历史。
- **LangGraph MemorySaver + SqliteSaver**：现代方案——基于 LangGraph 的状态管理。MemorySaver 用于开发调试（内存），SqliteSaver 用于持久化存储。
- **trim_messages()**：消息裁剪工具——按 token 数、消息数或策略（保留最新的 N 条）自动裁剪历史，避免超出上下文窗口。
- **Buffer + Summary 摘要策略**：滑动窗口（只保留最近 K 轮）+ 摘要（将历史对话压缩为一句摘要），平衡成本与效果。
- **BaseStore 跨会话长期记忆**：LangGraph 的 Store 抽象，支持跨会话、跨线程的持久化存储，用于用户偏好、知识库等长期记忆场景。
- **废弃警告**：`ConversationBufferMemory`、`ConversationSummaryMemory` 等 `langchain.memory` 模块已在 LangChain 1.0 中移除，不再推荐使用。

## 学习路径建议

1. 先阅读教程 `LangChain记忆系统.md`，理解记忆系统的设计动机和架构演变
2. 按顺序运行 `动手实验1.py` ~ `动手实验5.py`（从底层消息历史到 LangGraph 持久化）
3. 完成 `遍历练习题.ipynb` 中的练习
4. 回到本索引，确认已掌握上述核心概念
