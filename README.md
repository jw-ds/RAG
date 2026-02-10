# RAG Demo - 检索增强生成演示

一个完整的 RAG (Retrieval-Augmented Generation) 演示项目，展示了如何构建基于检索增强生成的知识问答系统。

## 功能特性

- **多格式文档加载**：支持 TXT、PDF、Markdown、DOCX 等常见文档格式
- **智能文本分块**：递归分块策略，支持自定义块大小和重叠
- **向量化存储**：基于 ChromaDB 的持久化向量存储
- **语义检索**：基于向量相似度的高效文档检索
- **LLM 增强生成**：结合检索结果和 LLM 生成准确回答
- **双模式交互**：CLI 命令行和 Gradio Web UI 两种交互方式
- **来源追溯**：回答附带参考文档来源信息

## 项目结构

```
.
├── main.py                  # 主程序入口（CLI）
├── requirements.txt         # Python 依赖
├── .env.example             # 环境变量示例
├── .gitignore
├── rag_demo/                # 核心模块
│   ├── __init__.py
│   ├── config.py            # 配置管理
│   ├── document_loader.py   # 文档加载与分块
│   ├── vector_store.py      # 向量存储
│   ├── rag_engine.py        # RAG 核心引擎
│   └── app.py               # Web UI (Gradio)
├── docs/                    # 示例文档
│   ├── 人工智能简介.md
│   ├── Python编程基础.txt
│   └── RAG技术详解.md
└── data/                    # 数据目录（自动创建）
    └── chroma_db/           # ChromaDB 持久化存储
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

复制环境变量示例文件并填入你的 API Key：

```bash
cp .env.example .env
```

编辑 `.env` 文件：

```env
OPENAI_API_KEY=sk-your-api-key-here
OPENAI_BASE_URL=https://api.openai.com/v1
CHAT_MODEL=gpt-3.5-turbo
EMBEDDING_MODEL=text-embedding-ada-002
```

> **注意**：即使没有配置 OpenAI API Key，系统也可以运行（使用 ChromaDB 内置的 embedding），但 LLM 生成功能将不可用，只能查看检索结果。

### 3. 使用方式

#### 方式一：交互式 CLI

```bash
# 启动交互式模式
python main.py

# 在交互模式中：
# /load ./docs          加载示例文档
# /status               查看系统状态
# 输入任意问题进行问答
# /help                 查看所有命令
# /quit                 退出
```

#### 方式二：命令行子命令

```bash
# 加载文档
python main.py load ./docs

# 执行查询
python main.py query "什么是 RAG？"

# 查看系统状态
python main.py status

# 清空向量存储
python main.py clear
```

#### 方式三：Web UI

```bash
# 启动 Gradio Web 界面
python main.py web

# 或直接运行
python -m rag_demo.app

# 访问 http://localhost:7860
```

Web UI 提供了四个功能页面：
- **智能问答**：对话式问答界面
- **文档管理**：上传文件或加载目录
- **语义检索**：仅检索不生成，用于调试
- **系统信息**：查看系统配置和状态

## 核心流程

```
用户提问
   │
   ▼
┌──────────┐    ┌──────────┐    ┌──────────┐
│ 文档加载  │───▶│ 文本分块  │───▶│ 向量存储  │
└──────────┘    └──────────┘    └──────────┘
                                     │
   ┌─────────────────────────────────┘
   │
   ▼
┌──────────┐    ┌──────────┐    ┌──────────┐
│ 语义检索  │───▶│ 构建提示  │───▶│ LLM生成  │
└──────────┘    └──────────┘    └──────────┘
                                     │
                                     ▼
                                  输出回答
                              （含来源引用）
```

## 配置说明

| 配置项 | 环境变量 | 默认值 | 说明 |
|--------|----------|--------|------|
| API Key | `OPENAI_API_KEY` | - | OpenAI API 密钥 |
| API 地址 | `OPENAI_BASE_URL` | `https://api.openai.com/v1` | API 基础地址，兼容其他 OpenAI 格式 API |
| Chat 模型 | `CHAT_MODEL` | `gpt-3.5-turbo` | 对话生成模型 |
| Embedding 模型 | `EMBEDDING_MODEL` | `text-embedding-ada-002` | 文本向量化模型 |
| 向量存储 | `VECTOR_STORE_TYPE` | `chroma` | 向量数据库类型 |
| 存储路径 | `CHROMA_PERSIST_DIR` | `./data/chroma_db` | ChromaDB 持久化路径 |
| 文档目录 | `DOCS_DIR` | `./docs` | 默认文档目录 |
| 分块大小 | `CHUNK_SIZE` | `500` | 文本块最大字符数 |
| 分块重叠 | `CHUNK_OVERLAP` | `50` | 相邻块重叠字符数 |

## 技术栈

- **Python 3.10+**
- **ChromaDB** - 向量数据库
- **OpenAI API** - Embedding 和 LLM
- **Gradio** - Web UI 框架
- **Rich** - CLI 美化输出

## 扩展与定制

### 添加新的文档格式

在 `rag_demo/document_loader.py` 的 `DocumentLoader` 类中添加新的加载方法：

```python
def _load_csv(self, path: Path) -> list[Document]:
    # 实现 CSV 文件加载逻辑
    ...
```

### 使用其他向量数据库

在 `rag_demo/vector_store.py` 中实现 `BaseVectorStore` 接口即可：

```python
class MyVectorStore(BaseVectorStore):
    def add_documents(self, documents): ...
    def search(self, query, top_k): ...
    def clear(self): ...
    def count(self): ...
```

### 使用其他 LLM

修改 `.env` 中的 `OPENAI_BASE_URL` 和模型名称，兼容所有 OpenAI 格式的 API（如 vLLM、Ollama 等）。

## License

MIT
