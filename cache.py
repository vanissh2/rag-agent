"""cache.py —— 语义答案缓存（Redis）
问题向量化后与历史问题比对，距离够近则直接返回缓存答案。
一致性保证：worker 每次实际写入 PG 新数据后，会调用 clear_cache()。
"""

import os
import redis
from ingest_core import embeddings  # 复用同一个 embedding 模型，保证向量空间一致

from langchain_redis import RedisVectorStore

CACHE_THRESHOLD = 0.15  # 问题间 cosine distance 阈值，越小越严格

answer_cache = RedisVectorStore(
    embeddings=embeddings,
    redis_url=os.environ["REDIS_URL"],
    index_name="rag_answer_cache",
)

def lookup_cache(question: str):
    """拿用户问题去缓存索引做 KNN 检索，距离够近才算命中"""
    results = answer_cache.similarity_search_with_score(question, k=1)
    if not results:
        return None
    doc, distance = results[0]
    print(f"[cache] 最近的历史问题: {doc.page_content!r} 距离={distance:.4f}")
    if distance <= CACHE_THRESHOLD:
        return doc.metadata["answer"]
    return None

def write_cache(question: str, answer: str):
    """text 存问题（用于向量检索），metadata 存答案"""
    answer_cache.add_texts(
        texts=[question],
        metadatas=[{"answer": answer}],
    )
    print(f"[cache] 已缓存: {question!r}")

def clear_cache():
    """PG 数据变更后调用：清空全部答案缓存，避免新旧不同步"""
    r = redis.from_url(os.environ["REDIS_URL"])
    deleted = 0
    for key in r.scan_iter(match="rag_answer_cache:*"):
        r.delete(key)
        deleted += 1
    print(f"[cache] 知识库已更新，清空答案缓存（{deleted} 条）")
