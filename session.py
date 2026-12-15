""" session.py —— 会话持久化：每轮保存，启动时恢复最近会话 """

import os
import psycopg

current_session_id = None   # 当前会话的 DB id，None 表示尚未落库

def _connect():
    url = os.environ["PG_CONNECTION"].replace("postgresql+psycopg://", "postgresql://")
    return psycopg.connect(url)

def load_latest_session():
    """启动时调用：恢复最近一场会话。返回 (history, summary)，没有则返回空会话"""
    global current_session_id
    with _connect() as conn:
        row = conn.execute(
            "SELECT id, history, summary FROM sessions ORDER BY updated_at DESC LIMIT 1"
        ).fetchone()
    if row is None:
        print("[session] 没有历史会话，开启新会话")
        return [], ""
    current_session_id, history, summary = row
    print(f"[session] 已恢复会话 #{current_session_id}（{len(history)} 条消息，摘要 {len(summary)} 字）")
    return history, summary

def save_session(history, summary):
    """每轮对话结束后调用：整场覆盖写"""
    global current_session_id
    import json
    with _connect() as conn:
        if current_session_id is None:
            # 首次保存：插入新行
            row = conn.execute(
                "INSERT INTO sessions (history, summary) VALUES (%s, %s) RETURNING id",
                (json.dumps(history, ensure_ascii=False), summary),
            ).fetchone()
            current_session_id = row[0]
        else:
            conn.execute(
                "UPDATE sessions SET history = %s, summary = %s, updated_at = now() WHERE id = %s",
                (json.dumps(history, ensure_ascii=False), summary, current_session_id),
            )
        conn.commit()

def start_new_session():
    """用户输入 new 时调用：放弃当前会话上下文，之后另起一行"""
    global current_session_id
    if current_session_id is not None:
        print(f"[session] 会话 #{current_session_id} 已归档，开启新会话")
    current_session_id = None
    return [], ""
