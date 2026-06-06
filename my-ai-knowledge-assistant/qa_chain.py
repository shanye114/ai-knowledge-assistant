from langchain_chroma import Chroma
from langchain_classic.chains.retrieval_qa.base import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaEmbeddings, OllamaLLM

embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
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

question = input("📝 请输入你的问题：").strip()
if question:
    result = qa_chain.invoke({"query": question})
    print(f"\n🤖 回答：{result['result']}\n")
    print("📚 参考资料来源：")
    for i, doc in enumerate(result["source_documents"], 1):
        print(f"  [{i}] 来自 {doc.metadata.get('source', '未知')}:")
        print(f"      {doc.page_content[:200]}...")
else:
    print("❌ 问题不能为空")