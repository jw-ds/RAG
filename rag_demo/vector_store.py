"""
向量存储模块
============

将文本块转换为向量表示，并存储到向量数据库中，
支持基于语义相似度的高效检索。

支持的向量数据库：
- ChromaDB（默认，支持持久化）
- FAISS（内存模式，适合快速测试）
"""

import hashlib
from abc import ABC, abstractmethod

from rich.console import Console

from rag_demo.document_loader import Document

console = Console()


class BaseVectorStore(ABC):
    """向量存储基类"""

    @abstractmethod
    def add_documents(self, documents: list[Document]) -> int:
        """添加文档到向量存储，返回添加数量"""
        ...

    @abstractmethod
    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """
        根据查询文本检索最相似的文档块

        返回格式:
        [
            {
                "content": "文本内容",
                "metadata": {...},
                "score": 0.95
            },
            ...
        ]
        """
        ...

    @abstractmethod
    def clear(self):
        """清空向量存储"""
        ...

    @abstractmethod
    def count(self) -> int:
        """返回存储的文档数量"""
        ...


class ChromaVectorStore(BaseVectorStore):
    """
    基于 ChromaDB 的向量存储

    特点：
    - 支持持久化存储
    - 内置 embedding 计算
    - 支持元数据过滤
    """

    def __init__(
        self,
        persist_dir: str = "./data/chroma_db",
        collection_name: str = "rag_demo",
        embedding_function=None,
    ):
        try:
            import chromadb
            from chromadb.config import Settings
        except ImportError:
            raise ImportError("请安装 chromadb: pip install chromadb")

        self.persist_dir = persist_dir
        self.collection_name = collection_name

        # 创建 ChromaDB 客户端（持久化模式）
        self.client = chromadb.Client(Settings(
            chroma_db_impl="duckdb+parquet",
            persist_directory=persist_dir,
            anonymized_telemetry=False,
        )) if False else chromadb.PersistentClient(path=persist_dir)

        # 获取或创建集合
        if embedding_function:
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                embedding_function=embedding_function,
            )
        else:
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
            )

        console.print(
            f"[green]ChromaDB 初始化完成[/green] "
            f"(存储路径: {persist_dir}, 已有 {self.count()} 条记录)"
        )

    def add_documents(self, documents: list[Document]) -> int:
        """添加文档到 ChromaDB"""
        if not documents:
            return 0

        ids = []
        texts = []
        metadatas = []

        for doc in documents:
            # 生成唯一 ID
            doc_id = hashlib.md5(
                (doc.content + str(doc.metadata)).encode()
            ).hexdigest()
            ids.append(doc_id)
            texts.append(doc.content)
            # ChromaDB 要求 metadata 值为基本类型
            clean_meta = {
                k: str(v) for k, v in doc.metadata.items()
            }
            metadatas.append(clean_meta)

        # 批量添加（ChromaDB 默认使用内置 embedding）
        batch_size = 100
        total_added = 0

        for i in range(0, len(ids), batch_size):
            batch_ids = ids[i:i + batch_size]
            batch_texts = texts[i:i + batch_size]
            batch_metas = metadatas[i:i + batch_size]

            self.collection.upsert(
                ids=batch_ids,
                documents=batch_texts,
                metadatas=batch_metas,
            )
            total_added += len(batch_ids)
            console.print(
                f"  [dim]已添加 {total_added}/{len(ids)} 个文本块[/dim]"
            )

        console.print(
            f"[green]成功添加 {total_added} 个文本块到向量存储[/green]"
        )
        return total_added

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """检索最相似的文档块"""
        if self.count() == 0:
            console.print("[yellow]向量存储为空，请先添加文档[/yellow]")
            return []

        results = self.collection.query(
            query_texts=[query],
            n_results=min(top_k, self.count()),
            include=["documents", "metadatas", "distances"],
        )

        search_results = []
        if results and results["documents"]:
            for doc, meta, distance in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                # ChromaDB 返回的是距离（越小越相似），转换为相似度分数
                score = 1.0 / (1.0 + distance)
                search_results.append({
                    "content": doc,
                    "metadata": meta,
                    "score": round(score, 4),
                })

        return search_results

    def clear(self):
        """清空集合"""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
        )
        console.print("[yellow]向量存储已清空[/yellow]")

    def count(self) -> int:
        """返回文档数量"""
        return self.collection.count()


class OpenAIEmbeddingFunction:
    """OpenAI Embedding 函数封装，供 ChromaDB 使用"""

    def __init__(self, api_key: str, base_url: str = "https://api.openai.com/v1",
                 model: str = "text-embedding-ada-002"):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("请安装 openai: pip install openai")

        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    def __call__(self, input: list[str]) -> list[list[float]]:
        """计算文本的向量表示"""
        response = self.client.embeddings.create(
            input=input,
            model=self.model,
        )
        return [item.embedding for item in response.data]


def create_vector_store(
    store_type: str = "chroma",
    persist_dir: str = "./data/chroma_db",
    embedding_function=None,
    **kwargs,
) -> BaseVectorStore:
    """
    向量存储工厂函数

    Args:
        store_type: 向量存储类型 ("chroma")
        persist_dir: 持久化存储路径
        embedding_function: 自定义 embedding 函数
    """
    if store_type == "chroma":
        return ChromaVectorStore(
            persist_dir=persist_dir,
            embedding_function=embedding_function,
            **kwargs,
        )
    else:
        raise ValueError(f"不支持的向量存储类型: {store_type}")
