# migrate.py —— 数据库迁移，幂等，可反复执行，多进程并发安全
import psycopg, os
from psycopg.errors import UndefinedTable, DuplicateTable

MIGRATIONS = [
    "CREATE EXTENSION IF NOT EXISTS vector",

    """UPDATE langchain_pg_embedding
       SET cmetadata = cmetadata || jsonb_build_object(
           'content_hash', md5(coalesce(cmetadata->>'title','') || document))
       WHERE cmetadata->>'content_hash' IS NULL""",

    """CREATE UNIQUE INDEX IF NOT EXISTS uq_chunk_hash
       ON langchain_pg_embedding (collection_id, (cmetadata->>'content_hash'))""",

    """CREATE TABLE IF NOT EXISTS long_term_memory (
        id          SERIAL PRIMARY KEY,
        content     TEXT NOT NULL,               -- 一条独立的事实陈述
        embedding   vector(1024),                -- 维度必须与 embedding 模型输出一致
        category    TEXT DEFAULT 'fact',         -- fact / preference / project
        created_at  TIMESTAMP DEFAULT now()
    )""",

    """CREATE INDEX IF NOT EXISTS idx_ltm_embedding
       ON long_term_memory USING hnsw (embedding vector_cosine_ops)""",

    """CREATE TABLE IF NOT EXISTS sessions (
        id          SERIAL PRIMARY KEY,
        history     JSONB NOT NULL DEFAULT '[]',   -- 近期对话原文
        summary     TEXT NOT NULL DEFAULT '',       -- 滚动摘要
        created_at  TIMESTAMP DEFAULT now(),
        updated_at  TIMESTAMP DEFAULT now()
    )""",

    """CREATE INDEX IF NOT EXISTS idx_chunks_fts ON langchain_pg_embedding
       USING gin (to_tsvector('simple', coalesce(cmetadata->>'tokens', '')))""",
]

def run_migrations():
    url = os.environ["PG_CONNECTION"].replace("postgresql+psycopg://", "postgresql://")
    with psycopg.connect(url) as conn:
        conn.autocommit = True  # 每条语句独立提交，单条失败不污染后续
        cur = conn.cursor()
        for sql in MIGRATIONS:
            try:
                cur.execute(sql)
                print("[migrate] ✓", " ".join(sql.split()[0:3]))
            except UndefinedTable:
                print("[migrate] 表尚未创建，跳过（首次入库后自动建表）")
            except DuplicateTable:
                print("[migrate] 索引已被其他进程创建，跳过")

if __name__ == "__main__":
    run_migrations()
