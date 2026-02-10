"""
Web UI 模块 (Gradio)
=====================

提供美观的 Web 界面，支持：
- 文档上传与加载
- 交互式问答对话
- 系统状态查看
- 检索结果展示
"""

import os
import tempfile
from pathlib import Path

try:
    import gradio as gr
except ImportError:
    raise ImportError("请安装 gradio: pip install gradio")

from rag_demo.config import Config, config
from rag_demo.rag_engine import RAGEngine


def create_app(engine: RAGEngine = None) -> gr.Blocks:
    """创建 Gradio Web 应用"""

    if engine is None:
        engine = RAGEngine(config)

    # ========== 事件处理函数 ==========

    def upload_files(files):
        """处理文件上传"""
        if not files:
            return "请选择要上传的文件", get_status_text()

        total_chunks = 0
        results = []

        for file in files:
            file_path = file.name if hasattr(file, "name") else str(file)
            try:
                count = engine.load_documents(file_path)
                total_chunks += count
                results.append(f"✅ {Path(file_path).name}: {count} 个文本块")
            except Exception as e:
                results.append(f"❌ {Path(file_path).name}: 加载失败 - {e}")

        result_text = "\n".join(results)
        result_text += f"\n\n📊 共添加 {total_chunks} 个文本块到向量存储"
        return result_text, get_status_text()

    def load_directory(dir_path):
        """加载目录中的文档"""
        if not dir_path or not dir_path.strip():
            return "请输入目录路径", get_status_text()

        dir_path = dir_path.strip()
        if not os.path.isdir(dir_path):
            return f"目录不存在: {dir_path}", get_status_text()

        try:
            count = engine.load_documents(dir_path)
            return f"✅ 成功加载目录 {dir_path}\n📊 共添加 {count} 个文本块", get_status_text()
        except Exception as e:
            return f"❌ 加载失败: {e}", get_status_text()

    def chat(message, history):
        """处理对话"""
        if not message or not message.strip():
            return "", history

        if engine.vector_store is None or engine.vector_store.count() == 0:
            bot_message = (
                "⚠️ 向量存储为空，请先上传文档！\n\n"
                "请在「文档管理」标签页中上传文档，然后再进行提问。"
            )
            history = history + [[message, bot_message]]
            return "", history

        response = engine.query(message)

        # 构建回答文本（包含来源信息）
        answer = response.answer

        if response.source_documents:
            answer += "\n\n---\n📚 **参考来源:**\n"
            for i, doc in enumerate(response.source_documents, 1):
                source = doc["metadata"].get("source", "未知")
                score = doc.get("score", 0)
                source_name = Path(source).name if "/" in source or "\\" in source else source
                answer += f"- [{i}] {source_name} (相似度: {score:.2%})\n"

        history = history + [[message, answer]]
        return "", history

    def clear_chat():
        """清空对话"""
        return [], ""

    def clear_store():
        """清空向量存储"""
        engine.clear_store()
        return "✅ 向量存储已清空", get_status_text()

    def get_status_text():
        """获取系统状态文本"""
        stats = engine.get_stats()
        lines = ["| 项目 | 值 |", "|---|---|"]
        for key, value in stats.items():
            lines.append(f"| {key} | {value} |")
        return "\n".join(lines)

    def search_only(query, top_k):
        """仅检索不生成"""
        if not query or not query.strip():
            return "请输入检索内容"

        if engine.vector_store is None or engine.vector_store.count() == 0:
            return "向量存储为空，请先上传文档"

        results = engine.vector_store.search(query.strip(), top_k=int(top_k))
        if not results:
            return "未检索到相关内容"

        output = []
        for i, result in enumerate(results, 1):
            source = result["metadata"].get("source", "未知")
            score = result.get("score", 0)
            output.append(f"### 片段 {i}")
            output.append(f"**来源:** {source}")
            output.append(f"**相似度:** {score:.2%}")
            output.append(f"\n```\n{result['content']}\n```\n")

        return "\n".join(output)

    # ========== 构建界面 ==========

    with gr.Blocks(
        title="RAG Demo - 检索增强生成",
        theme=gr.themes.Soft(),
        css="""
        .main-header { text-align: center; margin-bottom: 1em; }
        .status-panel { min-height: 200px; }
        """
    ) as app:

        gr.HTML("""
        <div class="main-header">
            <h1>🔍 RAG Demo</h1>
            <p>检索增强生成演示 | Retrieval-Augmented Generation</p>
        </div>
        """)

        with gr.Tabs():
            # ===== Tab 1: 问答对话 =====
            with gr.Tab("💬 智能问答", id="chat"):
                chatbot = gr.Chatbot(
                    label="对话",
                    height=450,
                    show_label=False,
                    bubble_full_width=False,
                )
                with gr.Row():
                    msg_input = gr.Textbox(
                        placeholder="输入你的问题... (按 Enter 发送)",
                        label="",
                        scale=8,
                        container=False,
                    )
                    send_btn = gr.Button("发送", variant="primary", scale=1)
                    clear_btn = gr.Button("清空", scale=1)

                # 事件绑定
                msg_input.submit(chat, [msg_input, chatbot], [msg_input, chatbot])
                send_btn.click(chat, [msg_input, chatbot], [msg_input, chatbot])
                clear_btn.click(clear_chat, outputs=[chatbot, msg_input])

            # ===== Tab 2: 文档管理 =====
            with gr.Tab("📄 文档管理", id="docs"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 上传文件")
                        file_upload = gr.File(
                            label="选择文件（支持 TXT、PDF、MD、DOCX）",
                            file_count="multiple",
                            file_types=[".txt", ".pdf", ".md", ".docx"],
                        )
                        upload_btn = gr.Button("📤 上传并加载", variant="primary")

                    with gr.Column(scale=1):
                        gr.Markdown("### 加载目录")
                        dir_input = gr.Textbox(
                            label="目录路径",
                            placeholder="例如: ./docs",
                            value="./docs",
                        )
                        load_dir_btn = gr.Button("📁 加载目录", variant="primary")

                upload_result = gr.Textbox(
                    label="操作结果",
                    interactive=False,
                    lines=5,
                )

                with gr.Row():
                    clear_store_btn = gr.Button("🗑️ 清空向量存储", variant="stop")

                # 事件绑定
                status_display = gr.Markdown(
                    label="系统状态",
                    value=get_status_text(),
                )

                upload_btn.click(
                    upload_files,
                    inputs=[file_upload],
                    outputs=[upload_result, status_display],
                )
                load_dir_btn.click(
                    load_directory,
                    inputs=[dir_input],
                    outputs=[upload_result, status_display],
                )
                clear_store_btn.click(
                    clear_store,
                    outputs=[upload_result, status_display],
                )

            # ===== Tab 3: 语义检索 =====
            with gr.Tab("🔎 语义检索", id="search"):
                gr.Markdown("### 仅检索模式（不调用 LLM）")
                with gr.Row():
                    search_input = gr.Textbox(
                        label="检索内容",
                        placeholder="输入要检索的文本...",
                        scale=4,
                    )
                    topk_slider = gr.Slider(
                        minimum=1,
                        maximum=10,
                        value=3,
                        step=1,
                        label="返回数量 (Top-K)",
                        scale=1,
                    )
                search_btn = gr.Button("🔍 检索", variant="primary")
                search_result = gr.Markdown(label="检索结果")

                search_btn.click(
                    search_only,
                    inputs=[search_input, topk_slider],
                    outputs=[search_result],
                )

            # ===== Tab 4: 系统信息 =====
            with gr.Tab("ℹ️ 系统信息", id="info"):
                gr.Markdown("### 系统配置与状态")
                info_display = gr.Markdown(value=get_status_text())
                refresh_btn = gr.Button("🔄 刷新状态")
                refresh_btn.click(
                    lambda: get_status_text(),
                    outputs=[info_display],
                )

                gr.Markdown("""
                ### 使用说明

                1. **上传文档**: 在「文档管理」页面上传文件或加载目录
                2. **智能问答**: 在「智能问答」页面输入问题，系统会检索相关内容并生成回答
                3. **语义检索**: 在「语义检索」页面直接检索向量存储中的内容

                ### 支持的文件格式
                - 📝 TXT (纯文本)
                - 📋 Markdown (.md)
                - 📕 PDF
                - 📘 DOCX (Word 文档)

                ### 环境配置
                请在 `.env` 文件中配置以下信息：
                ```
                OPENAI_API_KEY=sk-your-key
                OPENAI_BASE_URL=https://api.openai.com/v1
                CHAT_MODEL=gpt-3.5-turbo
                EMBEDDING_MODEL=text-embedding-ada-002
                ```
                """)

    return app


def main():
    """独立运行 Web UI"""
    engine = RAGEngine(config)
    app = create_app(engine)
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
    )


if __name__ == "__main__":
    main()
