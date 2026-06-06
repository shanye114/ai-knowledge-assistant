# AI 知识库助手 (Local RAG Knowledge Assistant)

一个完全本地运行的 AI 知识库问答系统。把你的笔记、文章、书本内容喂给它，然后用自然语言提问，它会从文档中找到相关段落，并基于内容给出有依据的回答。

**特点：**
- 🤖 基于 Ollama 本地大模型，无需联网，保护隐私
- 📚 支持任意文本文件，自动分割、向量化并存储
- 🔍 语义搜索，理解你的问题含义，而非简单关键词匹配
- 💬 命令行交互，持续提问，并可追溯参考来源
- 💾 向量库持久化，一次创建，反复使用

## 依赖

- Python 3.10+
- [Ollama](https://ollama.com) 并下载以下模型：
    - 对话模型：`qwen2:0.5b` (或其他，如 `llama3.2:1b`)
    - 嵌入模型：`nomic-embed-text`
- Python 库：见 `requirements.txt`

安装 Python 依赖：
```bash
pip install -r requirements.txt