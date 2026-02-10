"""
RAG 核心引擎
=============

整合文档加载、文本分块、向量存储和 LLM 生成，
实现完整的检索增强生成流程。
"""

from dataclasses import dataclass, field

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from rag_demo.config import Config
from rag_demo.document_loader import DocumentLoader, TextSplitter, Document
from rag_demo.vector_store import (
    BaseVectorStore,
    create_vector_store,
    OpenAIEmbeddingFunction,
)

console = Console()


@dataclass
class RAGResponse:
    """RAG 响应结果"""
    answer: str
    source_documents: list[dict] = field(default_factory=list)
    query: str = ""

    def format_sources(self) -> str:
        """格式化来源信息"""
        if not self.source_documents:
            return "无参考来源"

        lines = []
        for i, doc in enumerate(self.source_documents, 1):
            source = doc["metadata"].get("source", "未知")
            score = doc.get("score", 0)
            preview = doc["content"][:100].replace("\n", " ")
            lines.append(f"  [{i}] {source} (相似度: {score:.2%})")
            lines.append(f"      {preview}...")
        return "\n".join(lines)


class RAGEngine:
    """
    RAG 核心引擎

    工作流程:
    1. 加载文档 → 2. 文本分块 → 3. 向量化存储
    4. 用户提问 → 5. 语义检索 → 6. 构建提示词 → 7. LLM 生成回答

    Usage:
        engine = RAGEngine(config)
        engine.load_documents("./docs")
        response = engine.query("什么是机器学习？")
        print(response.answer)
    """

    def __init__(self, config: Config):
        self.config = config
        self.loader = DocumentLoader()
        self.splitter = TextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
        self.vector_store: BaseVectorStore | None = None
        self.llm_client = None

        self._init_vector_store()
        self._init_llm()

    def _init_vector_store(self):
        """初始化向量存储"""
        embedding_fn = None

        # 如果有 OpenAI API Key，使用 OpenAI Embedding
        if self.config.openai_api_key:
            try:
                embedding_fn = OpenAIEmbeddingFunction(
                    api_key=self.config.openai_api_key,
                    base_url=self.config.openai_base_url,
                    model=self.config.embedding_model,
                )
                console.print(
                    f"[green]使用 OpenAI Embedding 模型: {self.config.embedding_model}[/green]"
                )
            except Exception as e:
                console.print(
                    f"[yellow]OpenAI Embedding 初始化失败，使用默认 Embedding: {e}[/yellow]"
                )

        self.config.ensure_dirs()
        self.vector_store = create_vector_store(
            store_type=self.config.vector_store_type,
            persist_dir=self.config.chroma_persist_dir,
            embedding_function=embedding_fn,
        )

    def _init_llm(self):
        """初始化 LLM 客户端"""
        if not self.config.openai_api_key:
            console.print(
                "[yellow]未配置 OpenAI API Key，LLM 生成功能不可用[/yellow]"
            )
            return

        try:
            from openai import OpenAI

            self.llm_client = OpenAI(
                api_key=self.config.openai_api_key,
                base_url=self.config.openai_base_url,
            )
            console.print(
                f"[green]LLM 初始化完成: {self.config.chat_model}[/green]"
            )
        except Exception as e:
            console.print(f"[red]LLM 初始化失败: {e}[/red]")

    def load_documents(self, path: str) -> int:
        """
        加载文档并存入向量存储

        Args:
            path: 文件路径或目录路径

        Returns:
            添加到向量存储的文本块数量
        """
        import os

        console.print(Panel(f"[bold]开始加载文档: {path}[/bold]", style="blue"))

        # 加载文档
        if os.path.isfile(path):
            documents = self.loader.load_file(path)
        elif os.path.isdir(path):
            documents = self.loader.load_directory(path)
        else:
            console.print(f"[red]路径不存在: {path}[/red]")
            return 0

        if not documents:
            console.print("[yellow]未找到可加载的文档[/yellow]")
            return 0

        # 文本分块
        chunks = self.splitter.split_documents(documents)

        if not chunks:
            console.print("[yellow]文档分块结果为空[/yellow]")
            return 0

        # 存入向量存储
        count = self.vector_store.add_documents(chunks)
        return count

    def query(self, question: str, top_k: int | None = None) -> RAGResponse:
        """
        执行 RAG 查询

        Args:
            question: 用户问题
            top_k: 检索的文档数量

        Returns:
            RAGResponse 包含回答和来源文档
        """
        if top_k is None:
            top_k = self.config.top_k

        console.print(f"\n[bold cyan]问题:[/bold cyan] {question}")

        # Step 1: 检索相关文档
        console.print("[dim]正在检索相关文档...[/dim]")
        search_results = self.vector_store.search(question, top_k=top_k)

        if not search_results:
            return RAGResponse(
                answer="抱歉，向量存储中没有相关文档。请先加载文档后再提问。",
                source_documents=[],
                query=question,
            )

        # 展示检索结果
        self._display_search_results(search_results)

        # Step 2: 构建上下文
        context = self._build_context(search_results)

        # Step 3: LLM 生成回答
        if not self.llm_client:
            # 无 LLM 时，直接返回检索结果
            answer = self._format_retrieval_only(search_results)
            return RAGResponse(
                answer=answer,
                source_documents=search_results,
                query=question,
            )

        console.print("[dim]正在生成回答...[/dim]")
        answer = self._generate_answer(question, context)

        return RAGResponse(
            answer=answer,
            source_documents=search_results,
            query=question,
        )

    def _build_context(self, search_results: list[dict]) -> str:
        """构建上下文文本"""
        context_parts = []
        for i, result in enumerate(search_results, 1):
            source = result["metadata"].get("source", "未知来源")
            context_parts.append(
                f"[文档 {i}] (来源: {source})\n{result['content']}"
            )
        return "\n\n---\n\n".join(context_parts)

    def _generate_answer(self, question: str, context: str) -> str:
        """使用 LLM 生成回答"""
        user_prompt = (
            f"请根据以下参考资料回答问题。\n\n"
            f"## 参考资料\n\n{context}\n\n"
            f"## 用户问题\n\n{question}\n\n"
            f"## 请回答"
        )

        try:
            response = self.llm_client.chat.completions.create(
                model=self.config.chat_model,
                messages=[
                    {"role": "system", "content": self.config.system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"LLM 生成回答时出错: {e}"

    def _format_retrieval_only(self, search_results: list[dict]) -> str:
        """无 LLM 时格式化检索结果作为回答"""
        lines = ["（未配置 LLM，以下为检索到的相关文档片段）\n"]
        for i, result in enumerate(search_results, 1):
            source = result["metadata"].get("source", "未知")
            score = result.get("score", 0)
            lines.append(f"--- 片段 {i} (来源: {source}, 相似度: {score:.2%}) ---")
            lines.append(result["content"])
            lines.append("")
        return "\n".join(lines)

    def _display_search_results(self, results: list[dict]):
        """展示检索结果表格"""
        table = Table(title="检索结果", show_lines=True)
        table.add_column("#", style="cyan", width=4)
        table.add_column("来源", style="green", max_width=30)
        table.add_column("相似度", style="yellow", width=10)
        table.add_column("内容预览", style="white", max_width=60)

        for i, result in enumerate(results, 1):
            source = result["metadata"].get("source", "未知")
            score = f"{result.get('score', 0):.2%}"
            preview = result["content"][:120].replace("\n", " ")
            table.add_row(str(i), source, score, preview + "...")

        console.print(table)

    def get_stats(self) -> dict:
        """获取系统统计信息"""
        return {
            "向量存储类型": self.config.vector_store_type,
            "存储文档数": self.vector_store.count() if self.vector_store else 0,
            "Embedding 模型": self.config.embedding_model,
            "Chat 模型": self.config.chat_model,
            "分块大小": self.config.chunk_size,
            "分块重叠": self.config.chunk_overlap,
            "检索 Top-K": self.config.top_k,
        }

    def clear_store(self):
        """清空向量存储"""
        if self.vector_store:
            self.vector_store.clear()
