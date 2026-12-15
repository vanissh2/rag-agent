""" ingest_core.py —— 入库公共组件
producer / worker / 任何入库入口都从这里取组件，保证配置唯一 """

import os
import hashlib
import psycopg
import jieba

from psycopg.errors import UniqueViolation
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGVector

embeddings = HuggingFaceEmbeddings(
    model_name='/app/models/bge-large-zh-v1.5',
    model_kwargs={"device": "cuda"},
    encode_kwargs={"normalize_embeddings": True}
)

vectorstore = PGVector(
    connection=os.environ["PG_CONNECTION"],
    embeddings=embeddings,
    collection_name="baike_rag",
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", "。", "，", " ", ""]
)

def load_documents(file_path: str) -> list[Document]:
    """解析语料：按50个等号线分隔词条，第一行作为title"""
    with open(file_path, encoding="utf-8") as f:
        content = f.read()
    docs = []
    for section in content.split("=" * 50):
        section = section.strip()
        if not section:
            continue
        title = section.split("\n")[0]
        docs.append(Document(page_content=section, metadata={"title": title}))
    return docs

def process_file(file_path: str) -> int:
    """完整入库流程：解析→切分→去重→向量化→写库，返回实际入库块数"""
    docs = load_documents(file_path)
    chunks = splitter.split_documents(docs)
    for d in chunks:
        d.metadata["tokens"] = " ".join(jieba.cut(d.page_content))
    chunks = _filter_new_docs(chunks)
    if not chunks:
        print("[ingest] 全部块已存在，无需入库")
        return 0
    inserted = _insert_with_conflict_skip(chunks)
    skipped = len(chunks) - inserted
    print(f"[ingest] 完成: {file_path}（新增 {inserted} 块"
          + (f"，并发冲突跳过 {skipped} 块）" if skipped else "）"))
    return inserted

def _insert_with_conflict_skip(chunks: list[Document]) -> int:
    """插入块，唯一约束冲突（多 worker 并发去重）时跳过冲突块。
    快路径：整批插入；撞到冲突则退化为逐块插入，保证其余块照常入库。"""
    try:
        vectorstore.add_documents(chunks)
        return len(chunks)
    except UniqueViolation:
        # 并发竞争被 uq_chunk_hash 约束拦下，逐块重试，冲突块跳过
        inserted = 0
        for d in chunks:
            try:
                vectorstore.add_documents([d])
                inserted += 1
            except UniqueViolation:
                continue
        return inserted

def _filter_new_docs(docs):
    """过滤掉数据库中已存在的块（按 标题+内容 的 md5 判断）。
    快路径：应用层预查挡掉绝大多数重复；
    最后防线：uq_chunk_hash 唯一索引兜底并发窗口（见 _insert_with_conflict_skip）。
    """
    url = os.environ["PG_CONNECTION"].replace("postgresql+psycopg://", "postgresql://")
    # 计算每个块的指纹，并写入 metadata（供唯一索引使用）
    fingerprints = {}
    for d in docs:
        fp = hashlib.md5(
            (d.metadata.get("title", "") + d.page_content).encode()
        ).hexdigest()
        d.metadata["content_hash"] = fp
        fingerprints[fp] = d
    with psycopg.connect(url) as conn:
        cur = conn.cursor()
        # 只查指纹列，不再拉全表内容；coalesce 兼容未经 migrate.py 回填的旧数据
        cur.execute(
            "SELECT coalesce("
            "  cmetadata->>'content_hash',"
            "  md5(coalesce(cmetadata->>'title','') || document)"
            ") FROM langchain_pg_embedding"
        )
        existing = {row[0] for row in cur.fetchall()}
    new_docs = [d for fp, d in fingerprints.items() if fp not in existing]
    skipped = len(docs) - len(new_docs)
    if skipped:
        print(f"[dedup] 跳过 {skipped} 个已存在的块")
    return new_docs
