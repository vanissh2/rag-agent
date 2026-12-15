""" tools.py —— 提供给 LLM 调用的工具集 """

import json
import os
import pika
import psycopg
from langchain_core.tools import tool
from retrieval import hybrid_search

QUEUE_NAME = "ingest_queue"
RABBIT_URL = os.environ.get("RABBITMQ_URL", "amqp://admin:admin123@rabbitmq:5672/%2F")

def _format_docs(docs):
    """把检索结果格式化为带相关度分数的文本，供 LLM 评估证据充分性。"""
    chunks = []
    for i, d in enumerate(docs, 1):
        title = d.metadata.get("title", "未知")
        score = d.metadata.get("rerank_score")
        score_str = f", 相关度 {score:.2f}" if isinstance(score, (int, float)) else ""
        chunks.append(f"[资料{i}] 词条: {title}{score_str}\n{d.page_content[:300]}")
    return chunks

@tool
def search_knowledge(query: str, k: int = 4) -> str:
    """在知识库（百度百科语料）中检索与问题相关的内容。

    何时使用：用户询问百科知识、概念解释、人物/事件/事物相关问题时，
    必须先调用此工具获取资料。

    输入要求：query 应是一个语义明确的中文查询语句。
    注意：不要照抄用户的口语化提问，应提炼为"知识库中可能出现的表述"。
    例如用户问"其中感知指什么"，检索词应是"人工智能 感知 机器感知"。

    返回结果的每条资料都带有相关度分数：分数越高越相关；
    若分数普遍很低或内容不对题，请改写检索词后重试。
    """
    try:
        docs = hybrid_search(query, k=k)
        if not docs:
            return f"知识库中没有与'{query}'真正相关的内容。建议改写检索词重试。"
        chunks = _format_docs(docs)
        return "\n\n".join(chunks)
    except Exception as e:
        return f"检索失败: {e}"

@tool
def search_knowledge_batch(queries: list[str], k: int = 4) -> str:
    """批量检索知识库：一次传入多个检索词，每个检索词的结果分别返回。

    何时使用：问题包含多个独立的子部分时（如比较类问题"长江和黄河哪个长"、
    列举多个事物、多跳问题的多个中间关键词），
    优先使用本工具一次性检索，而不是多次调用 search_knowledge。

    输入要求：queries 是检索词列表，每个元素都应是语义明确的中文查询语句，
    分别对应问题的不同子部分。
    """
    try:
        results = {}
        for q in queries:
            docs = hybrid_search(q, k=k)
            if not docs:
                results[q] = ["（无相关结果，建议改写此检索词重试）"]
            else:
                results[q] = _format_docs(docs)
        return json.dumps(results, ensure_ascii=False, indent=1)
    except Exception as e:
        return f"批量检索失败: {e}"

@tool
def submit_ingest_task(file_path: str) -> str:
    """提交一个文本文件到入库队列，系统会自动将其切分、向量化并存入知识库。

    何时使用：当用户要求"导入/入库/学习"某个文件时调用此工具。
    输入是容器内的文件绝对路径，例如 /app/data/new.txt。
    """
    try:
        if not os.path.exists(file_path):
            return f"文件不存在: {file_path}"
        conn = pika.BlockingConnection(pika.URLParameters(RABBIT_URL))
        ch = conn.channel()
        ch.queue_declare(queue=QUEUE_NAME, durable=True)
        ch.basic_publish(
            exchange="",
            routing_key=QUEUE_NAME,
            body=json.dumps({"file_path": file_path}),
            properties=pika.BasicProperties(delivery_mode=2),
        )
        conn.close()
        return f"入库任务已提交: {file_path}（处理需要一些时间，可用 get_queue_status 查询进度）"
    except Exception as e:
        return f"提交失败: {e}"

@tool
def get_queue_status() -> str:
    """查询入库任务队列的状态，返回等待中和处理中的任务数量。

    何时使用：当用户询问入库进度、任务是否完成时调用此工具。无需输入参数。
    """
    try:
        conn = pika.BlockingConnection(pika.URLParameters(RABBIT_URL))
        ch = conn.channel()
        resp = ch.queue_declare(queue=QUEUE_NAME, durable=True, passive=True)
        conn.close()
        return f"等待中的任务: {resp.method.message_count} 个"
    except Exception as e:
        return f"查询队列失败: {e}"

@tool
def get_corpus_stats() -> str:
    """统计知识库规模：文本块数量和去重后的词条数量。无需输入参数。"""
    try:
        url = os.environ["PG_CONNECTION"].replace("postgresql+psycopg://", "postgresql://")
        with psycopg.connect(url) as conn:
            cur = conn.cursor()
            cur.execute("SELECT count(*) FROM langchain_pg_embedding")
            chunks = cur.fetchone()[0]
            cur.execute("SELECT count(DISTINCT cmetadata->>'title') FROM langchain_pg_embedding")
            entries = cur.fetchone()[0]
            return f"知识库共有 {chunks} 个文本块，去重后共 {entries} 个词条。"
    except Exception as e:
        return f"统计失败: {e}"

ALL_TOOLS = [
    search_knowledge,
    search_knowledge_batch,
    submit_ingest_task,
    get_queue_status,
    get_corpus_stats,
]
