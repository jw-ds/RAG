#!/usr/bin/env python3
"""
RAG Demo - 命令行界面
======================

提供命令行交互界面，支持以下功能：
- 加载文档到向量存储
- 交互式问答
- 查看系统状态
- 清空向量存储

Usage:
    python main.py                      # 交互式模式
    python main.py load ./docs          # 加载文档
    python main.py query "你的问题"      # 单次查询
    python main.py status               # 查看状态
    python main.py clear                # 清空存储
    python main.py web                  # 启动 Web UI
"""

import argparse
import sys

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt
from rich.markdown import Markdown

from rag_demo.config import Config, config
from rag_demo.rag_engine import RAGEngine

console = Console()

BANNER = """
╔══════════════════════════════════════════════╗
║           🔍 RAG Demo v1.0                   ║
║     Retrieval-Augmented Generation           ║
║                                              ║
║  输入问题进行问答，输入 /help 查看命令       ║
╚══════════════════════════════════════════════╝
"""


def show_help():
    """显示帮助信息"""
    table = Table(title="可用命令", show_lines=True)
    table.add_column("命令", style="cyan")
    table.add_column("说明", style="white")

    commands = [
        ("/load <路径>", "加载文件或目录中的文档"),
        ("/query <问题>", "执行单次查询（等同于直接输入问题）"),
        ("/status", "查看系统状态和统计信息"),
        ("/clear", "清空向量存储中的所有数据"),
        ("/topk <数字>", "设置检索返回的文档数量"),
        ("/help", "显示此帮助信息"),
        ("/quit 或 /exit", "退出程序"),
    ]
    for cmd, desc in commands:
        table.add_row(cmd, desc)

    console.print(table)


def show_status(engine: RAGEngine):
    """显示系统状态"""
    stats = engine.get_stats()
    table = Table(title="系统状态", show_lines=True)
    table.add_column("项目", style="cyan")
    table.add_column("值", style="green")

    for key, value in stats.items():
        table.add_row(key, str(value))

    console.print(table)


def interactive_mode(engine: RAGEngine):
    """交互式问答模式"""
    console.print(BANNER, style="bold blue")

    # 检查是否有文档
    if engine.vector_store and engine.vector_store.count() == 0:
        console.print(
            "[yellow]提示: 向量存储为空。请使用 /load <路径> 加载文档后再提问。[/yellow]"
        )
        console.print(
            "[dim]示例: /load ./docs[/dim]\n"
        )

    while True:
        try:
            user_input = Prompt.ask("\n[bold cyan]You[/bold cyan]")
            user_input = user_input.strip()

            if not user_input:
                continue

            # 处理命令
            if user_input.startswith("/"):
                parts = user_input.split(maxsplit=1)
                cmd = parts[0].lower()
                arg = parts[1] if len(parts) > 1 else ""

                if cmd in ("/quit", "/exit", "/q"):
                    console.print("[dim]再见！[/dim]")
                    break
                elif cmd == "/help":
                    show_help()
                elif cmd == "/status":
                    show_status(engine)
                elif cmd == "/clear":
                    engine.clear_store()
                    console.print("[green]向量存储已清空[/green]")
                elif cmd == "/load":
                    if not arg:
                        console.print("[red]请指定文件或目录路径[/red]")
                    else:
                        count = engine.load_documents(arg)
                        console.print(
                            f"[green]加载完成，共添加 {count} 个文本块[/green]"
                        )
                elif cmd == "/topk":
                    try:
                        k = int(arg)
                        engine.config.top_k = k
                        console.print(f"[green]Top-K 已设置为 {k}[/green]")
                    except ValueError:
                        console.print("[red]请输入有效数字[/red]")
                elif cmd == "/query":
                    if not arg:
                        console.print("[red]请输入问题[/red]")
                    else:
                        _do_query(engine, arg)
                else:
                    console.print(f"[red]未知命令: {cmd}，输入 /help 查看帮助[/red]")
            else:
                # 直接作为问题处理
                _do_query(engine, user_input)

        except KeyboardInterrupt:
            console.print("\n[dim]再见！[/dim]")
            break
        except EOFError:
            break


def _do_query(engine: RAGEngine, question: str):
    """执行查询并展示结果"""
    response = engine.query(question)

    console.print()
    console.print(Panel(
        Markdown(response.answer),
        title="[bold green]回答[/bold green]",
        border_style="green",
    ))

    if response.source_documents:
        console.print(
            f"\n[dim]参考来源:\n{response.format_sources()}[/dim]"
        )


def cmd_load(args, engine: RAGEngine):
    """命令行: 加载文档"""
    count = engine.load_documents(args.path)
    console.print(f"\n[green]加载完成，共添加 {count} 个文本块到向量存储[/green]")


def cmd_query(args, engine: RAGEngine):
    """命令行: 执行查询"""
    response = engine.query(args.question)
    console.print(Panel(
        Markdown(response.answer),
        title="[bold green]回答[/bold green]",
        border_style="green",
    ))
    if response.source_documents:
        console.print(f"\n[dim]{response.format_sources()}[/dim]")


def cmd_status(args, engine: RAGEngine):
    """命令行: 查看状态"""
    show_status(engine)


def cmd_clear(args, engine: RAGEngine):
    """命令行: 清空存储"""
    engine.clear_store()
    console.print("[green]向量存储已清空[/green]")


def cmd_web(args, engine: RAGEngine):
    """命令行: 启动 Web UI"""
    from rag_demo.app import create_app
    app = create_app(engine)
    app.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
    )


def main():
    parser = argparse.ArgumentParser(
        description="RAG Demo - 检索增强生成演示",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py                          # 交互式模式
  python main.py load ./docs              # 加载 docs 目录下的文档
  python main.py query "什么是深度学习？"   # 单次查询
  python main.py status                   # 查看系统状态
  python main.py web                      # 启动 Web UI
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="子命令")

    # load 子命令
    load_parser = subparsers.add_parser("load", help="加载文档")
    load_parser.add_argument("path", help="文件或目录路径")

    # query 子命令
    query_parser = subparsers.add_parser("query", help="执行查询")
    query_parser.add_argument("question", help="查询问题")

    # status 子命令
    subparsers.add_parser("status", help="查看系统状态")

    # clear 子命令
    subparsers.add_parser("clear", help="清空向量存储")

    # web 子命令
    web_parser = subparsers.add_parser("web", help="启动 Web UI")
    web_parser.add_argument("--host", default="0.0.0.0", help="服务器地址")
    web_parser.add_argument("--port", type=int, default=7860, help="服务器端口")
    web_parser.add_argument("--share", action="store_true", help="创建公共链接")

    args = parser.parse_args()

    # 初始化引擎
    console.print("[dim]正在初始化 RAG 引擎...[/dim]")
    engine = RAGEngine(config)

    if args.command is None:
        interactive_mode(engine)
    elif args.command == "load":
        cmd_load(args, engine)
    elif args.command == "query":
        cmd_query(args, engine)
    elif args.command == "status":
        cmd_status(args, engine)
    elif args.command == "clear":
        cmd_clear(args, engine)
    elif args.command == "web":
        cmd_web(args, engine)


if __name__ == "__main__":
    main()
