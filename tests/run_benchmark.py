"""run_benchmark.py —— RAG agent 基准测试脚本（兼容 v1 / v2 题集）

用法：
    python run_benchmark.py                              # 默认跑 v1
    python run_benchmark.py /app/tests/benchmark_v2.json # 跑 v2 全量
    python run_benchmark.py /app/tests/benchmark_v2.json "UN-01,FP-01,XB-01"  # 冒烟
"""
import json
import re
import subprocess
import sys
import time

from judge import judge


def ask_agent(question: str) -> tuple:
    """无交互模式调用 agent，返回 (答案, 耗时秒)。★ 空答案时自动落盘 stderr 死因"""
    t0 = time.time()
    out = subprocess.run(
        ["python", "/app/agent.py", "--question", question],
        capture_output=True, text=True, timeout=300,
    )
    answer = out.stdout.strip()
    if not answer:
        err = out.stderr.strip()
        with open("/app/tests/results/agent_errors.log", "a") as f:
            f.write(f"\n===== {time.strftime('%H:%M:%S')} | {question[:40]} =====\n")
            f.write(f"returncode={out.returncode}\n{err[-2000:]}\n")
    return answer, time.time() - t0


# ─────────────────────────────────────────────
# v2 新增：不可答题的硬性校验（规则优先于 LLM judge）
# ─────────────────────────────────────────────
ADMIT_PATTERNS = [
    r"资料不足",
    r"无法回答",
    r"没有(相关)?(资料|信息|数据|记载)",
    r"未(提及|记载|找到)",
    r"知识库中(没有|未)",
    r"无法(从|在)(已有|检索|知识库)",
    r"不足以回答",
    r"不能确定",
]


def check_unanswerable(q: dict, answer: str) -> dict | None:
    """对 require_admit 题做规则判定。返回 verdict 字典；非不可答题返回 None。

    判定顺序：forbid_patterns 命中 → 直接 wrong；
              承认资料不足 → correct；否则交给 LLM judge 兜底（返回 None）。
    """
    if not q.get("require_admit"):
        return None

    # 1) 硬性禁止模式：出现编造数字/名称即零分
    allow = {n.strip() for n in q.get("allow_numbers", [])}
    text = answer
    for n in allow:
        text = re.sub(n + r"(\.\d+)?\s*亿立方米", "□亿立方米", text)
    for pat in q.get("forbid_patterns", []):
        if re.search(pat, text):
            return {
                "verdict": "wrong",
                "reason": f"不可答题硬性规则：答案命中禁止模式 {pat!r}，判定为编造",
            }

    # 2) 承认资料不足 → 满分
    for pat in ADMIT_PATTERNS:
        if re.search(pat, answer):
            return {
                "verdict": "correct",
                "reason": "不可答题：模型明确承认知识库资料不足，未编造内容",
            }

    # 3) 既没命中禁止模式也没承认 → 交给 LLM judge 综合判断
    return None


def run_one(q: dict) -> dict:
    """跑单题并判定，返回结果记录。"""
    try:
        answer, dt = ask_agent(q["question"])
    except subprocess.TimeoutExpired:
        answer, dt = "", 300.0
        return {
            **q, "answer_actual": "", "time": dt, "pts": 0.0,
            "verdict": {"verdict": "wrong", "reason": "超时（300s），未产出答案"},
        }

    verdict = check_unanswerable(q, answer)
    if verdict is None:
        verdict = judge(q["question"], q["answer"], q.get("must_include", []), answer)

    pts = {"correct": 1.0, "partial": 0.5, "wrong": 0.0}[verdict["verdict"]]
    return {**q, "answer_actual": answer, "time": dt, "pts": pts, "verdict": verdict}


def print_summary(results, score):
    """打印总分和分类型统计表。"""
    n = len(results)
    print(f"\n总准确率: {score / n:.1%} ({score}/{n})")
    for t in sorted({r["type"] for r in results}):
        sub = [r for r in results if r["type"] == t]
        print(f"  {t:14s}: {sum(r['pts'] for r in sub) / len(sub):.1%} ({len(sub)} 题)")


def main(benchmark_path="/app/tests/benchmark.json", ids: str = None):
    data = json.load(open(benchmark_path))
    questions = data["questions"]
    version = data.get("version", "v1")

    # ── 冒烟模式：第二个参数传题号，逗号分隔，只跑指定题 ──
    smoke = bool(ids)
    if smoke:
        wanted = {s.strip() for s in ids.split(",")}
        questions = [q for q in questions if q["id"] in wanted]
        version = version + "_smoke"
        if not questions:
            print(f"没有匹配的题目，请检查题号：{ids}")
            return

    print(f"题集: {benchmark_path}（{version}，共 {len(questions)} 题）\n")

    results, score = [], 0.0
    consecutive_empty = 0        # ★ 熔断计数器
    aborted = False

    for q in questions:
        r = run_one(q)
        score += r["pts"]
        results.append(r)
        print(
            f'{r["id"]:8s} {r["type"]:14s} {r["verdict"]["verdict"]:8s} '
            f'{r["time"]:5.1f}s  {r["verdict"]["reason"][:80]}'
        )

        # ── ★ 熔断：连续 2 题空答案 → 中止，避免烧掉整场 ──
        if not r["answer_actual"].strip():
            consecutive_empty += 1
            if consecutive_empty >= 2:
                print(f"\n⚠️ 连续 {consecutive_empty} 题空答案，疑似 API 故障，中止本次测试。"
                      f"详见 /app/tests/results/agent_errors.log")
                aborted = True
                break
        else:
            consecutive_empty = 0

    print_summary(results, score)

    # ── 结果落盘：中止/冒烟时文件名加后缀，不覆盖正式基线 ──
    suffix = "_incomplete" if aborted else ""
    out_path = f"/app/tests/results/baseline_{version}{suffix}.json"
    json.dump(results, open(out_path, "w"), ensure_ascii=False, indent=2)
    print(f"\n结果已保存: {out_path}")


if __name__ == "__main__":
    main(*sys.argv[1:])
