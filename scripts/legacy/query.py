import os
from operator import itemgetter

from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGVector
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_redis import RedisVectorStore

llm = ChatOpenAI(
    model="deepseek-v4-flash",
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com/v1",
    temperature=0,
)

embeddings = HuggingFaceEmbeddings(
    model_name='/app/models/bge-large-zh-v1.5',
    model_kwargs={"device": "cuda"},
    encode_kwargs={"normalize_embeddings": True},
)

CACHE_THRESHOLD = 0.15

answer_cache = RedisVectorStore(
    embeddings=embeddings,
    redis_url=os.environ["REDIS_URL"],
    index_name="rag_answer_cache",   # 自建的缓存索引名
)

def lookup_cache(question: str):
    """拿用户问题去缓存索引做 KNN 检索，距离够近才算命中"""
    results = answer_cache.similarity_search_with_score(question, k=1)
    if results:
        doc, distance = results[0]
        print(f"  [cache] 最近缓存问题: {doc.page_content!r}  距离={distance:.4f}")
        if distance <= CACHE_THRESHOLD:
            return doc.metadata["answer"], doc.metadata["sources"]
    return None, None

def write_cache(question: str, answer: str, sources: str):
    """把 问题+答案+来源 作为一条记录写入缓存，text 字段存问题(用于向量化检索)"""
    answer_cache.add_texts(
        texts=[question],
        metadatas=[{"answer": answer, "sources": sources}],
    )

vectorstore = PGVector(
    connection=os.environ["PG_CONNECTION"],
    embeddings=embeddings,
    collection_name="baike_rag",
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "你是知识库问答助手。请根据以下参考资料回答问题。\n"
     "资料中没有的信息请如实说明，不要编造。\n\n"
     "参考资料：\n{context}"),
    ("human", "{input}"),
])

rag_chain = (
    RunnableParallel(
        context=itemgetter("input") | retriever,
        input=itemgetter("input"),
    )
    | RunnablePassthrough.assign(answer=prompt | llm)
)

while True:
    question = input("\n请输入问题（q 退出）: ")
    if question.lower() == "q":
        break

    # 第一站：查缓存（只比对问题本身）
    answer, sources = lookup_cache(question)

    if answer is not None:
        print("\n回答（来自缓存）:", answer)
        print("来源（来自缓存）:", sources)
        continue

    # 未命中：走完整 RAG 流程
    print("  [cache] 未命中，执行完整 RAG 流程...")
    result = rag_chain.invoke({"input": question})
    answer = result["answer"].content

    # 打包来源信息，与答案绑在一起缓存
    sources = " | ".join(
        f"[{i}] {doc.metadata.get('title', '未知')}"
        for i, doc in enumerate(result["context"], 1)
    )
    write_cache(question, answer, sources)

    print("\n回答:", answer)
    print("来源:", sources)
