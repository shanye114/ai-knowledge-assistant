import os.path

from langchain_chroma import Chroma
from langchain_classic.chains.retrieval_qa.base import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaEmbeddings, OllamaLLM

PERSIST_DIR = "./chroma_db"

if not os.path.exists(PERSIST_DIR):
    print("❌ 未找到向量数据库，请先运行 vector_store.py 创建知识库")
    exit()

embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)
print("✅ 向量数据库已加载")

llm = OllamaLLM(model="qwen2:0.5b", temperature=0)

template = """你是一个知识渊博的助手。请根据以下参考资料回答问题。
如果参考资料中找不到答案，请直接说“根据现有资料无法回答”，不要编造。

参考资料：
{context}

问题：{question}
回答："""
prompt = PromptTemplate.from_template(template)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
    return_source_documents=True,
    chain_type_kwargs={"prompt": prompt}
)

print("\n🤖 AI 知识库助手已启动 (输入 '退出' 结束)")
while True:
    question = input("\n📝 你的问题：").strip()
    if question == "退出":
        print("👋 再见！")
        break
    if not question:
        continue

    try:
        result = qa_chain.invoke({"query": question})
        print(f"\n🤖 回答：{result['result']}")

        show = input("是否显示参考来源？(y/n)：").strip().lower()
        if show == "y":
            print("\n📚 参考资料来源：")
            for i, doc in enumerate(result["source_documents"], 1):
                src = doc.metadata.get("source", "未知")
                print(f"  [{i}] 来自 {src}:")
                print(f"      {doc.page_content[:200]}...\n")
    except Exception as e:
        print(f"❌ 发生错误：{e}")