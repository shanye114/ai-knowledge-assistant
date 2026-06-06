from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

question = input("请输入你的问题：").strip()
if question:
    docs = retriever.invoke(question)
    print(f"\n你的问题：{question}\n")
    for i, doc in enumerate(docs, 1):
        src = doc.metadata.get("source", "未知")
        print(f"相关片段{i} (来自：{src})：")
        print(doc.page_content[:200])
        print("-" * 50)
else:
    print("问题不能为空")