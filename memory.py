""" memory.py —— 长期记忆：事实提炼、去重写入、语义召回 """

import os
import re
import psycopg
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name='/app/models/bge-large-zh-v1.5',
    model_kwargs={"device": "cuda"},
    encode_kwargs={"normalize_embeddings": True}
)

llm = ChatOpenAI(
    model="deepseek-v4-flash",
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com/v1",
    temperature=0,
)

DUP_THRESHOLD = 0.10   # 新事实与已有记忆距离低于此值视为重复，跳过

def _connect():
    url = os.environ["PG_CONNECTION"].replace("postgresql+psycopg://", "postgresql://")
    return psycopg.connect(url)

def extract_facts(text: str) -> list[str]:
    """输入对话文本，输出值得长期记住的事实列表（每条是独立陈述句）"""
    prompt = """分析以下对话记录，提取值得长期记住的事实。
只提取：用户的背景/身份、正在做的项目、技术栈、偏好、重要决定。
不要提取：具体的知识问答内容、临时性的对话内容、寒暄。
每条事实写成独立陈述句，不含指代（写"用户在做RAG项目"而不是"他在做这个"）。
如果没有任何值得记住的事实，输出：无
直接输出事实列表，每行一条，不要编号和前言。

=== 对话记录 ===
""" + text

    resp = llm.invoke(prompt)
    content = resp.content.strip()
    if content.startswith("无") or not content:
        return []
    facts = []
    for line in content.splitlines():
        line = re.sub(r"^[-•*\d.、\s]+", "", line.strip())
        if len(line) >= 5:
            facts.append(line)
    return facts

def store_memories(facts: list[str]):
    """新事实先做相似度查重，重复的跳过，不重复的写入"""
    if not facts:
        return
    saved = 0
    with _connect() as conn:
        for fact in facts:
            vec = embeddings.embed_query(fact)
            # 查最相似的一条已有记忆
            row = conn.execute(
                "SELECT content, embedding <=> %s::vector AS dist "
                "FROM long_term_memory ORDER BY dist LIMIT 1",
                (str(vec),),
            ).fetchone()
            if row and row[1] is not None and row[1] < DUP_THRESHOLD:
                continue    # 与已有记忆高度相似，跳过

            conn.execute(
                "INSERT INTO long_term_memory (content, embedding) VALUES (%s, %s::vector)",
                (fact, str(vec)),
            )
            saved += 1
        conn.commit()
    if saved:
        print(f"[memory] 新增长期记忆 {saved} 条（跳过重复 {len(facts) - saved} 条）")

def recall_memories(question: str, k: int = 3) -> list[str]:
    """用当前问题检索最相关的 k 条长期记忆"""
    q_vec = embeddings.embed_query(question)
    with _connect() as conn:
        rows = conn.execute(
            "SELECT content FROM long_term_memory "
            "ORDER BY embedding <=> %s::vector LIMIT %s",
            (str(q_vec), k),
        ).fetchall()
    return [r[0] for r in rows]

def clear_memories():
    with _connect() as conn:
        conn.execute("TRUNCATE long_term_memory RESTART IDENTITY")
        conn.commit()
    print("[memory] 长期记忆已清空")
