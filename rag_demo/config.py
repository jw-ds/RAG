"""
配置管理模块
============

管理 RAG 系统的所有配置参数，支持从环境变量和 .env 文件加载。
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# 加载 .env 文件
load_dotenv()


@dataclass
class Config:
    """RAG 系统配置"""

    # OpenAI API 配置
    openai_api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "")
    )
    openai_base_url: str = field(
        default_factory=lambda: os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    )

    # 模型配置
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "text-embedding-ada-002")
    )
    chat_model: str = field(
        default_factory=lambda: os.getenv("CHAT_MODEL", "gpt-3.5-turbo")
    )

    # 向量存储配置
    vector_store_type: str = field(
        default_factory=lambda: os.getenv("VECTOR_STORE_TYPE", "chroma")
    )
    chroma_persist_dir: str = field(
        default_factory=lambda: os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")
    )

    # 文档配置
    docs_dir: str = field(
        default_factory=lambda: os.getenv("DOCS_DIR", "./docs")
    )
    chunk_size: int = field(
        default_factory=lambda: int(os.getenv("CHUNK_SIZE", "500"))
    )
    chunk_overlap: int = field(
        default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "50"))
    )

    # 检索配置
    top_k: int = 3
    score_threshold: float = 0.5

    # 生成配置
    max_tokens: int = 1024
    temperature: float = 0.7
    system_prompt: str = (
        "你是一个专业的知识助手。请根据提供的上下文信息来回答用户的问题。\n"
        "如果上下文信息中没有相关内容，请诚实地告知用户你无法从已有资料中找到答案。\n"
        "回答时请注明信息来源。"
    )

    def validate(self) -> list[str]:
        """验证配置是否完整，返回错误信息列表"""
        errors = []
        if not self.openai_api_key:
            errors.append("缺少 OPENAI_API_KEY，请在 .env 文件或环境变量中设置")
        return errors

    def ensure_dirs(self):
        """确保必要的目录存在"""
        Path(self.chroma_persist_dir).mkdir(parents=True, exist_ok=True)
        Path(self.docs_dir).mkdir(parents=True, exist_ok=True)


# 全局配置实例
config = Config()
