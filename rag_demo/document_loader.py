"""
文档加载与分块模块
==================

支持加载多种格式的文档（TXT、PDF、Markdown、DOCX），
并将文档内容切分为适合向量化的文本块。
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

from rich.console import Console

console = Console()


@dataclass
class Document:
    """文档数据结构"""
    content: str
    metadata: dict = field(default_factory=dict)

    @property
    def source(self) -> str:
        return self.metadata.get("source", "unknown")

    def __repr__(self) -> str:
        preview = self.content[:80].replace("\n", " ")
        return f"Document(source='{self.source}', content='{preview}...')"


class DocumentLoader:
    """
    多格式文档加载器

    支持的文件格式：
    - .txt  - 纯文本文件
    - .md   - Markdown 文件
    - .pdf  - PDF 文件
    - .docx - Word 文档
    """

    SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}

    def load_file(self, file_path: str) -> list[Document]:
        """加载单个文件"""
        path = Path(file_path)

        if not path.exists():
            console.print(f"[red]文件不存在: {file_path}[/red]")
            return []

        ext = path.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            console.print(f"[yellow]不支持的文件格式: {ext}[/yellow]")
            return []

        try:
            if ext == ".txt":
                return self._load_text(path)
            elif ext == ".md":
                return self._load_markdown(path)
            elif ext == ".pdf":
                return self._load_pdf(path)
            elif ext == ".docx":
                return self._load_docx(path)
        except Exception as e:
            console.print(f"[red]加载文件失败 {file_path}: {e}[/red]")
            return []

        return []

    def load_directory(self, dir_path: str, recursive: bool = True) -> list[Document]:
        """加载目录下所有支持的文件"""
        path = Path(dir_path)
        if not path.exists():
            console.print(f"[red]目录不存在: {dir_path}[/red]")
            return []

        documents = []
        pattern = "**/*" if recursive else "*"

        for file_path in sorted(path.glob(pattern)):
            if file_path.is_file() and file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                console.print(f"[green]加载文件:[/green] {file_path}")
                docs = self.load_file(str(file_path))
                documents.extend(docs)

        console.print(f"\n[bold]共加载 {len(documents)} 个文档[/bold]")
        return documents

    def _load_text(self, path: Path) -> list[Document]:
        """加载纯文本文件"""
        content = path.read_text(encoding="utf-8")
        return [Document(
            content=content,
            metadata={"source": str(path), "type": "text"}
        )]

    def _load_markdown(self, path: Path) -> list[Document]:
        """加载 Markdown 文件"""
        content = path.read_text(encoding="utf-8")
        return [Document(
            content=content,
            metadata={"source": str(path), "type": "markdown"}
        )]

    def _load_pdf(self, path: Path) -> list[Document]:
        """加载 PDF 文件"""
        try:
            from pypdf import PdfReader
        except ImportError:
            console.print("[red]请安装 pypdf: pip install pypdf[/red]")
            return []

        reader = PdfReader(str(path))
        documents = []

        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text.strip():
                documents.append(Document(
                    content=text,
                    metadata={
                        "source": str(path),
                        "type": "pdf",
                        "page": i + 1,
                        "total_pages": len(reader.pages),
                    }
                ))

        return documents

    def _load_docx(self, path: Path) -> list[Document]:
        """加载 Word 文档"""
        try:
            from docx import Document as DocxDocument
        except ImportError:
            console.print("[red]请安装 python-docx: pip install python-docx[/red]")
            return []

        doc = DocxDocument(str(path))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        content = "\n\n".join(paragraphs)

        return [Document(
            content=content,
            metadata={"source": str(path), "type": "docx"}
        )]


class TextSplitter:
    """
    文本分块器

    将长文本切分为适合向量化的小块，支持按字符数分块，
    并在块之间保留重叠部分以保持上下文连贯性。
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        separators: Optional[list[str]] = None,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", "。", ".", "！", "!", "？", "?", " ", ""]

    def split_documents(self, documents: list[Document]) -> list[Document]:
        """对文档列表进行分块"""
        chunks = []
        for doc in documents:
            doc_chunks = self.split_text(doc.content)
            for i, chunk_text in enumerate(doc_chunks):
                chunks.append(Document(
                    content=chunk_text,
                    metadata={
                        **doc.metadata,
                        "chunk_index": i,
                        "total_chunks": len(doc_chunks),
                    }
                ))
        console.print(f"[bold]文档分块完成: {len(documents)} 个文档 → {len(chunks)} 个文本块[/bold]")
        return chunks

    def split_text(self, text: str) -> list[str]:
        """将单个文本切分为多个块"""
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        chunks = []
        self._recursive_split(text, chunks, self.separators)
        return chunks

    def _recursive_split(self, text: str, chunks: list[str], separators: list[str]):
        """递归地使用分隔符切分文本"""
        if len(text) <= self.chunk_size:
            if text.strip():
                chunks.append(text.strip())
            return

        # 找到最佳分隔符
        separator = ""
        for sep in separators:
            if sep in text:
                separator = sep
                break

        if not separator:
            # 没有合适的分隔符，强制按字符数切分
            for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
                chunk = text[i:i + self.chunk_size]
                if chunk.strip():
                    chunks.append(chunk.strip())
            return

        # 使用分隔符切分
        parts = text.split(separator)
        current_chunk = ""

        for part in parts:
            test_chunk = current_chunk + separator + part if current_chunk else part

            if len(test_chunk) <= self.chunk_size:
                current_chunk = test_chunk
            else:
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
                # 保留重叠部分
                if self.chunk_overlap > 0 and current_chunk:
                    overlap_text = current_chunk[-self.chunk_overlap:]
                    current_chunk = overlap_text + separator + part
                else:
                    current_chunk = part

                # 如果单个部分就超过了 chunk_size，递归切分
                if len(current_chunk) > self.chunk_size:
                    remaining_seps = separators[separators.index(separator) + 1:]
                    if remaining_seps:
                        self._recursive_split(current_chunk, chunks, remaining_seps)
                        current_chunk = ""

        if current_chunk.strip():
            chunks.append(current_chunk.strip())
