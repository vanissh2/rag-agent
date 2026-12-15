"""calibrate.py —— 检索相关性阈值校准
对比"库里有的"和"库里没有的"两组查询的 cosine distance 分布，找出分界线。
注意：distance 越小越相关。
"""
from ingest_core import vectorstore

queries_in = [
    "人工智能有哪些应用领域",
    "机器学习是什么",
    "人工智能的历史",
    "神经网络和深度学习的关系",
    "自然语言处理能做什么",
]
queries_out = [
    "苏轼是哪个朝代的",
    "川菜怎么做",
    "火箭发射原理",
    "第二次世界大战",
    "如何学吉他",
]

def show(title, queries):
    print(f"=== {title} ===")
    for q in queries:
        pairs = vectorstore.similarity_search_with_score(q, k=3)
        scores = "  ".join(f"{s:.3f}" for _, s in pairs)
        print(f"{q}  ->  {scores}")

show("库里有的（期望 distance 小）", queries_in)
show("库里没有的（期望 distance 大）", queries_out)
