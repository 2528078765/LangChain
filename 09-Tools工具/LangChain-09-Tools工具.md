---
noteId: "09-tools"
tags: []
---

# LangChain 第9章：Tools 工具

> 基于 LangChain 1.x+ / Python 3.14。使用 DeepSeek 作为模型提供商。工具是 Agent 的"手"——本章学会用 `@tool` 装饰器把任意 Python 函数变成模型可调用的工具。

---

## 一、为什么需要工具

### 1.1 模型的能力边界

LLM 本质上是"文本预测器"——它只能根据训练数据生成文字，无法与外部世界交互：

| 模型不能做的事 | 例子 |
|---------------|------|
| 获取实时数据 | 今天天气、股价、新闻 |
| 执行计算 | 精确的数学计算、日期运算 |
| 访问私有数据 | 你的数据库、CRM、API |
| 执行操作 | 发送邮件、创建工单、写入文件 |

**工具（Tool）就是给模型装上的"手脚"**——模型决定**何时用哪个工具**，工具负责**执行具体的操作**。

### 1.2 工具的三要素

```
┌─────────────────────────────────────────────────┐
│              一个 Tool 包含三个要素               │
├──────────────┬──────────────────────────────────┤
│ 名称 (name)   │ 模型用来标识"我要调哪个工具"      │
│ 描述 (desc)   │ 模型据此判断"什么场景该用这个工具" │
│ 参数 (schema) │ JSON Schema，约束工具需要什么输入   │
└──────────────┴──────────────────────────────────┘
```

**关键洞察**：docstring 比代码更重要——模型是"读描述"来决定是否调用，不是读代码。

---

## 二、核心抽象

### 2.1 `@tool` 装饰器 -- 最简方式定义工具

`@tool` 装饰器是 LangChain 中最常用的工具定义方式。一个带类型标注和 docstring 的普通函数，加上 `@tool` 就变成了 Tool。

**位置**：`langchain_core.tools`

```python
from langchain_core.tools import tool

@tool
def get_weather(city: str) -> str:
    """查询指定城市的实时天气信息。当用户想了解天气时调用此工具。"""
    return f"{city}：晴，25°C，微风"
```

注意三个关键点：
- **docstring**：决定了模型的"调用意图匹配"——写得越具体，模型越知道什么时候调用
- **参数类型标注**（`city: str`）：自动生成 JSON Schema，告诉模型"工具接受什么参数"
- **返回类型标注**（`-> str`）：告诉模型"工具会返回什么格式的数据"

### 2.2 `bind_tools()` -- 把工具绑定到模型

定义好工具后，需要通过 `bind_tools()` 把工具注册到模型上。绑定后模型就知道"我有这些工具可用"。

```python
model_with_tools = model.bind_tools([get_weather])
response = model_with_tools.invoke("北京今天天气怎么样？")
# response.tool_calls 可能包含工具调用请求
```

### 2.3 `StructuredTool` -- 手动定义输入 Schema

当需要更精细的控制时（如复杂参数验证、自定义名称、自定义 schema），使用 `StructuredTool.from_function()`。

### 2.4 `tool()` 工厂函数

`@tool` 装饰器的函数形式：`tool(func)`，效果与 `@tool` 相同。

### 2.5 错误处理

- `handle_tool_error=True`：工具抛出异常时返回错误消息而非崩溃
- `handle_validation_error`：参数校验失败时的处理策略

---

## 三、动手实验 1：第一个 Tool -- 天气查询

**目标**：用 `@tool` 定义天气查询工具，绑定到模型，观察模型如何通过 `.tool_calls` 请求调用。

```python
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

print("=" * 50)
print("实验 1：第一个 Tool -- 天气查询")
print("=" * 50)

# Step 1：定义工具（docstring 很重要！）
@tool
def get_weather(city: str) -> str:
    """查询指定城市的实时天气信息，返回温度、天气状况和风力。
    当用户询问某城市的天气、温度、会不会下雨时，使用此工具。"""
    # 模拟天气数据（实际项目中会调用真实 API）
    weather_data = {
        "北京": "晴，25°C，微风",
        "上海": "多云，28°C，东南风3级",
        "深圳": "雷阵雨，30°C，西南风2级",
        "成都": "阴，22°C，无持续风向",
    }
    return weather_data.get(city, f"{city}：暂无天气数据")

# Step 2：查看工具的描述和参数（这就是模型看到的一切）
print("\n【工具信息】")
print(f"  名称: {get_weather.name}")
print(f"  描述: {get_weather.description}")
print(f"  参数: {get_weather.args}")
# args 就是自动生成的 JSON Schema

# Step 3：把工具绑定到模型
model_with_tools = model.bind_tools([get_weather])

# Step 4：测试 -- 模型能识别出需要调用工具
print("\n【测试 1】询问天气 -- 期待模型发起工具调用")
response = model_with_tools.invoke([
    SystemMessage("你是一个天气助手，使用 get_weather 工具获取天气数据。"),
    HumanMessage("北京今天天气怎么样？")
])

print(f"  content: {response.content}")
print(f"  tool_calls: {response.tool_calls}")

# Step 5：如果模型要求调用工具，我们手动执行
if response.tool_calls:
    print("\n【执行工具】")
    from langchain_core.messages import ToolMessage
    for tc in response.tool_calls:
        tool_result = get_weather.invoke(tc["args"])
        print(f"  工具: {tc['name']}")
        print(f"  参数: {tc['args']}")
        print(f"  结果: {tool_result}")

# Step 6：测试没有触发工具的场景
print("\n【测试 2】普通闲聊 -- 期待模型直接回复（不调工具）")
response = model_with_tools.invoke([
    SystemMessage("你是一个天气助手，使用 get_weather 工具获取天气数据。"),
    HumanMessage("你好，请问你能做什么？")
])
print(f"  content: {response.content[:80]}...")
print(f"  tool_calls: {response.tool_calls}")
```

**运行后观察**：
1. `get_weather.name` 默认是函数名；`get_weather.description` 取自 docstring 第一段
2. `get_weather.args` 包含自动生成的 JSON Schema——参数类型自动从 Python 类型标注推导
3. 测试 1：`content` 可能为空，`tool_calls` 非空——说明模型决定调用工具
4. 测试 2：模型直接回复，`tool_calls` 为空——模型根据 docstring 判断"这和天气无关，不需要调工具"
5. `tool.invoke(args)` 执行工具后需用 `ToolMessage` 包装结果回传给模型

---

### 动手练习 1

**任务**：仿照 `get_weather`，用 `@tool` 定义一个 `get_time(city: str) -> str` 工具，返回该城市的当前时间（用 `datetime` 模拟即可，如 "北京当前时间 14:30"）。然后绑定到模型，测试模型是否能正确区分"天气问题调 get_weather"和"时间问题调 get_time"。

---

## 四、动手实验 2：多工具 + bind_tools -- 让模型选择

**目标**：定义多个工具，绑定后观察模型如何根据用户问题选择合适的工具。

```python
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

print("=" * 50)
print("实验 2：多工具绑定 -- 让模型决定用哪个")
print("=" * 50)

# 定义三个工具
@tool
def get_weather(city: str) -> str:
    """查询指定城市的实时天气。当用户问天气、温度、是否需要带伞时调用。"""
    data = {"北京": "晴 25°C", "上海": "多云 28°C", "深圳": "雷阵雨 30°C"}
    return data.get(city, f"{city}：暂无天气数据")

@tool
def get_time(city: str) -> str:
    """查询指定城市的当前时间（含时区信息）。当用户问现在几点、时差时调用。"""
    return f"{city}当前时间 14:30，时区 UTC+8"

@tool
def calculate(expression: str) -> str:
    """执行数学计算。当用户要求算数、计算、求值时调用。参数为数学表达式，如 '2+3*4'。"""
    try:
        result = eval(expression)
        return f"计算结果：{expression} = {result}"
    except:
        return f"无法计算：{expression}"

# 绑定全部三个工具
model_with_tools = model.bind_tools([get_weather, get_time, calculate])

# 测试不同问题，观察模型的选择
test_cases = [
    ("天气查询", "深圳今天天气怎么样？"),
    ("时间查询", "北京现在几点了？"),
    ("数学计算", "帮我算一下 123 * 456 等于多少"),
    ("闲聊（不用工具）", "你好，介绍一下你自己"),
]

for label, question in test_cases:
    print(f"\n{'=' * 40}")
    print(f"【{label}】用户：{question}")
    response = model_with_tools.invoke([
        SystemMessage("你是一个全能助手，可以使用工具回答天气、时间、计算类问题。"),
        HumanMessage(question)
    ])
    if response.tool_calls:
        for tc in response.tool_calls:
            print(f"  >> 模型选择工具: {tc['name']}({tc['args']})")
    else:
        print(f"  >> 模型直接回复: {response.content[:60]}...")
```

**运行后观察**：
1. 同一个模型 + 同一批工具，不同的 user 输入触发不同的工具
2. 模型根据 docstring 做路由——docstring 决定触发时机
3. 模型只会选一个工具（或一个都不选）——不会"每问必调"
4. 这就是 Agent 的雏形——"模型推理 → 选工具 → 执行 → 综合回答"

---

### 动手练习 2

**任务**：在上面的代码基础上，新增一个 `search_web(query: str) -> str` 工具（返回模拟的搜索结果）。然后测试："帮我查一下 Python 最新版本"。观察模型的选择策略变动——它是否不再直接"不知道"而是调用 search_web？

---

## 五、动手实验 3：错误处理 -- handle_tool_error

**目标**：工具执行中可能出错。对比有/无 `handle_tool_error` 的行为差异。

```python
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

print("=" * 50)
print("实验 3：工具错误处理")
print("=" * 50)

# 工具 1：没有错误处理的工具（默认行为：抛异常）
@tool
def risky_calculator_normal(expression: str) -> str:
    """执行数学计算。传入合法的数学表达式，如 '2+3'。"""
    return f"结果：{eval(expression)}"

# 工具 2：带 handle_tool_error=True（异常时返回错误消息不崩溃）
@tool(handle_tool_error=True)
def risky_calculator_safe(expression: str) -> str:
    """执行数学计算。传入合法的数学表达式，如 '2+3'。"""
    return f"结果：{eval(expression)}"

# 工具 3：自定义错误消息
@tool(handle_tool_error= lambda _: "计算器出故障了，请换个工具或直接回答。")
def risky_calculator_custom(expression: str) -> str:
    """执行数学计算。传入合法的数学表达式，如 '2+3'。"""
    return f"结果：{eval(expression)}"

print("\n【测试】故意传入非法表达式")
print("-" * 30)

# 测试无错误处理的工具
try:
    result = risky_calculator_normal.invoke({"expression": "hello world"})
    print(f"  无错误处理结果: {result}")
except Exception as e:
    print(f"  无错误处理 -- 抛异常: {type(e).__name__}: {e}")

# 测试带错误处理的工具
result = risky_calculator_safe.invoke({"expression": "hello world"})
print(f"  handle_tool_error=True -- 返回: {result}")

# 测试自定义错误消息
result = risky_calculator_custom.invoke({"expression": "hello world"})
print(f"  自定义错误消息 -- 返回: {result}")

print("\n【关键结论】")
print("  - 默认行为：工具抛异常 → Agent 崩溃")
print("  - handle_tool_error=True：工具异常 → 返回错误消息 → Agent 继续运行")
print("  - 自定义 lambda：可以定制错误消息内容")
```

**运行后观察**：
1. 无 `handle_tool_error` 时，`risky_calculator_normal.invoke(...)` 抛出 `NameError`
2. 有 `handle_tool_error=True` 时，异常被捕获，返回字符串 "Error: ..."
3. 自定义错误消息可以给模型更好的上下文（如"请换个工具"）
4. 在 Agent 场景中，`handle_tool_error` 至关重要——一次工具失败不应导致整个 Agent 崩溃

---

### 动手练习 3

**任务**：定义一个名为 `fetch_stock_price(stock_code: str) -> float` 的工具（模拟调用 API）。故意传入不存在的股票代码。设计三种错误处理策略。思考：对于股票查询场景，哪种错误消息对模型最有帮助？

---

## 六、动手实验 4：StructuredTool -- 复杂参数场景

**目标**：当工具需要多个相关参数（如搜索工具需要 keyword + source + limit）时，用 `StructuredTool` 手动定义输入 Schema。

```python
from langchain.chat_models import init_chat_model
from langchain_core.tools import StructuredTool
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv

load_dotenv()
model = init_chat_model(model="deepseek-chat", model_provider="deepseek")

print("=" * 50)
print("实验 4：StructuredTool -- 复杂参数")
print("=" * 50)

# 定义业务函数（不需要 @tool 装饰器）
def search_knowledge_base(
    keyword: str,
    source: str = "all",
    limit: int = 5
) -> str:
    """在知识库中搜索文档。"""
    mock_data = {
        "python": [
            ("Python入门指南", "https://docs.python.org/zh-cn/3/", "官方文档"),
            ("Python Cookbook", "https://python3-cookbook.readthedocs.io/", "社区"),
        ],
        "langchain": [
            ("LangChain 官方文档", "https://python.langchain.com/", "官方文档"),
            ("LangGraph 教程", "https://langchain-ai.github.io/langgraph/", "官方文档"),
        ],
    }
    results = mock_data.get(keyword.lower(), [])
    if source != "all":
        results = [r for r in results if r[2] == source]
    results = results[:limit]
    if not results:
        return f"未找到关于 '{keyword}' 的文档"
    return "\n".join([f"  - {title} ({source})\n    {url}" for title, url, source in results])

# 手动定义 StructuredTool（控制 name、description、复杂参数）
kb_tool = StructuredTool.from_function(
    func=search_knowledge_base,
    name="search_knowledge_base",
    description=(
        "搜索知识库中的技术文档。"
        "当用户询问某个技术主题的文档、教程、使用指南时调用。"
        "keyword：搜索关键词（必填）"
        "source：文章来源，可选'all'/'官方文档'/'社区'"
        "limit：返回结果数量上限"
    ),
)

print("\n【工具 Schema】")
print(f"  name: {kb_tool.name}")
print(f"  description: {kb_tool.description[:80]}...")
print(f"  args_schema: {kb_tool.args}")

# 绑定并测试
model_with_tools = model.bind_tools([kb_tool])

print("\n【测试】搜索 LangChain 文档")
response = model_with_tools.invoke([
    SystemMessage("你是一个知识库助手，使用 search_knowledge_base 工具搜索文档。"),
    HumanMessage("帮我找一下 LangChain 的官方文档")
])
print(f"  tool_calls: {response.tool_calls}")

if response.tool_calls:
    for tc in response.tool_calls:
        result = kb_tool.invoke(tc["args"])
        print(f"  工具结果:\n{result}")
```

**运行后观察**：
1. `StructuredTool.from_function()` 的三个关键参数：`func`（函数）、`name`（自定义名称）、`description`（自定义描述）
2. 默认参数（`source="all"`, `limit=5`）也会体现在 Schema 中——模型可以不传这些参数
3. 当工具的语义比 "一个函数名" 更复杂时，用 StructuredTool 比 @tool 更灵活

---

### 动手练习 4

**任务**：用 `StructuredTool.from_function` 定义一个"餐厅推荐"工具。参数包括 `city`（城市）、`cuisine`（菜系，默认 "all"）、`price_range`（价格区间，默认 "all"）。函数返回模拟的餐厅列表。绑定到模型，测试"深圳有什么好吃的川菜馆？"

---

## 七、本章核心概念回顾

```
┌─────────────────────────────────────────────────────────┐
│                    工具（Tool）的两种定义方式              │
├─────────────────────┬───────────────────────────────────┤
│ @tool 装饰器         │ 最简方式，适用于参数简单的场景      │
│ StructuredTool      │ 手动定义 Schema，适用于复杂参数     │
└─────────────────────┴───────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│                   工具调用的关键数据流                    │
│  用户提问 → 模型看 docstring 匹配意图                    │
│     → 输出 AIMessage(tool_calls=[{name, args}])          │
│     → 开发者执行 tool.invoke(args) → 得到结果            │
│     → 包装成 ToolMessage 回传给模型                      │
│     → 模型结合结果生成最终回复                           │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│                    错误处理三模式                        │
│  • 不处理：异常直接抛出 → Agent 崩溃                     │
│  • handle_tool_error=True → 返回 "Error: ..."           │
│  • handle_tool_error=lambda → 自定义错误消息             │
└─────────────────────────────────────────────────────────┘
```

**三条黄金法则**：
1. **docstring 是给人看也是给模型看的**——写得越具体，模型越知道什么时候调用
2. **工具应该是单一职责的**——一个工具只做一件事，组合留给 Agent
3. **工具不应该调用模型**——工具做确定性操作，模型做不确定性推理

---

## 八、工具设计原则

| 原则 | 说明 | 反例 |
|------|------|------|
| 单一职责 | 一个工具只做一件事 | 一个函数既查天气又发邮件 |
| 原子性 | 工具调用 = 一个完整的操作单元 | 查天气需要连续调两次 |
| 自描述 | docstring 清晰描述"何时用、输入什么、输出什么" | docstring 只写 "查询天气" |
| 幂等性 | 同样的参数调多次结果一致（查询类） | 工具有副作用如"发邮件"需明确标注 |
| 容错性 | 使用 handle_tool_error，不因一次失败崩溃 | 工具失败直接 throw 不处理 |

---

## 文件索引

| 文件 | 内容 |
|------|------|
| `LangChain-09-Tools工具.md` | 本教程 |
| `LangChain-09-Tools工具.html` | 飞书可复制版本 |
| `练习题.ipynb` | 本章练习题（Jupyter Notebook） |
| `练习题.html` | 练习题飞书可复制版本 |

---

> **下一步**：第10章《Agent 智能体》将把工具组合起来——模型不再只是"选一个工具返回 tool_calls"然后由你手动执行，而是自动循环完成"思考 → 调工具 → 拿结果 → 再思考"的完整推理链。
