""" retrieval.py —— 混合检索流水线：查询改写 → 向量+关键词双路召回 → RRF 融合 → Rerank """

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import os
import jieba
import psycopg
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from FlagEmbedding import FlagReranker
from ingest_core import vectorstore

llm = ChatOpenAI(
    model="deepseek-v4-flash",
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com/v1",
    temperature=0.7,
)

reranker = FlagReranker(
    '/app/models/bge-reranker-v2-m3',
    use_fp16=False,
    devices=['cuda:0'],
)

RECALL_K = 20    # 每路召回数
FINAL_K = 4      # 最终给模型的块数

def _pg_url():
    return os.environ["PG_CONNECTION"].replace("postgresql+psycopg://", "postgresql://")

def expand_query(question: str) -> list[str]:
    """生成 2 个表述变体 + 原问题。改写失败则只用原问题，不阻塞检索。"""
    try:
        resp = llm.invoke(
            "把下面的问题改写成 2 个意思相同但措辞不同的版本（比如换用同义词、"
            "改变句式），每行一个，直接输出，不要编号和解释：\n" + question
        )
        variants = [l.strip() for l in resp.content.splitlines() if l.strip()][:2]
        return [question] + variants
    except Exception as e:
        print(f"[retrieval] 查询改写失败，只用原问题: {e}")
        return [question]

def _vector_search(query: str, k: int) -> list[Document]:
    return vectorstore.similarity_search(query, k=k)

def _keyword_search(query: str, k: int) -> list[Document]:
    """PG 全文检索（tsvector + jieba 分词）。专有名词/数字比向量更敏感。"""
    tokens = " ".join(jieba.cut(query))
    sql = """
        SELECT document, cmetadata
        FROM langchain_pg_embedding,
             plainto_tsquery('simple', %s) q
        WHERE to_tsvector('simple', coalesce(cmetadata->>'tokens', '')) @@ q
        ORDER BY ts_rank(to_tsvector('simple', coalesce(cmetadata->>'tokens', '')), q) DESC
        LIMIT %s
    """
    with psycopg.connect(_pg_url()) as conn:
        rows = conn.execute(sql, (tokens, k)).fetchall()
    return [Document(page_content=r[0], metadata=r[1]) for r in rows]

def _rrf_merge(*result_lists, k: int = 60) -> list[Document]:
    """倒数排名融合：只看名次不看分值，天然解决两路分数量纲不同的问题"""
    scores: dict[str, float] = {}
    docs: dict[str, Document] = {}
    for results in result_lists:
        for rank, doc in enumerate(results):
            key = doc.page_content
            scores[key] = scores.get(key, 0) + 1.0 / (k + rank + 1)
            docs.setdefault(key, doc)
    ranked = sorted(scores, key=lambda x: scores[x], reverse=True)
    return [docs[k] for k in ranked]

def _rerank(question: str, docs: list[Document], k: int) -> list[Document]:
    pairs = [[question, d.page_content] for d in docs]
    scores = reranker.compute_score(pairs, normalize=True)
    if not isinstance(scores, list):
        scores = [scores]
    order = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)
    return [docs[i] for i in order[:k]]

# ---------- 对外入口 ----------
def hybrid_search(question: str, k: int = FINAL_K) -> list[Document]:
    queries = expand_query(question)
    vec_results, kw_results = [], []
    for q in queries:
        try:
            vec_results += _vector_search(q, RECALL_K)
        except Exception as e:
            print(f"[retrieval] 向量召回失败（跳过该变体）: {e}")
        try:
            kw_results += _keyword_search(q, RECALL_K)
        except Exception as e:
            print(f"[retrieval] 关键词召回失败（跳过该变体）: {e}")
    merged = _rrf_merge(vec_results, kw_results)
    if not merged:
        return []
    try:
        return _rerank(question, merged, k)
    except Exception as e:
        print(f"[retrieval] rerank 失败，退回融合排序: {e}")
        return merged[:k]
