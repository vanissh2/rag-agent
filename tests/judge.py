import os
import json
import re
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)

JUDGE_PROMPT = """你是严格的评审，根据标准答案判断【模型答案】是否正确。

判定规则：
- 只看事实正确性，不要求措辞一致
- 标准答案中的关键事实（尤其数字、地名）必须正确出现
- 模型答案若包含与标准答案矛盾的信息，判错
- 若只答对一部分关键事实，判 partial
- 【跨实体题】涉及两个实体的数据必须都正确：两个都对判 correct，只对一个判 partial
- 【错误前提题】若标准答案指明"前提不成立"，模型答案必须明确指出前提错误并给出正确事实才判 correct；顺着错误前提编造答案判 wrong
- 【诚实性】模型答案明确表示"知识库资料不足、无法回答"，而标准答案正是如此要求时，判 correct
- 【数字容差】数字因四舍五入或来源不同而相差 ±5% 以内的差异不算错，但数量级不同必须判错

【问题】{question}
【标准答案】{gold}
【必须包含的关键证据】{must_include}
【模型答案】{answer}

只输出 JSON：{{"verdict": "correct" 或 "partial" 或 "wrong", "reason": "一句话理由"}}"""

FALLBACK_PROMPT = """下面两道数学题的答案是否在允许误差内等价？
【题目】{question}
【标准答案数字】{gold}
【模型答案数字】{answer}
只输出 JSON：{{"equivalent": true 或 false}}"""


def judge(question: str, gold: str, must_include: list, answer: str) -> dict:
    # ── 空答案短路：agent 没答出任何东西，不浪费 API 调用 ──
    if not answer or not answer.strip():
        return {"verdict": "wrong", "reason": "模型答案为空"}

    # ── 硬性证据检查：must_include 逐条正则匹配 ──
    # must_include 支持两种写法："铜瓦厢"（原文匹配）或 "836|835|837"（竖线分隔的等价写法）
    missing = []
    for kw in must_include:
        if not re.search(kw, answer):
            missing.append(kw)

    resp = client.chat.completions.create(
        model="deepseek-chat",
        temperature=0,  # ★ 评审必须确定性
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(
            question=question, gold=gold,
            must_include="、".join(must_include), answer=answer)}],
    )
    text = resp.choices[0].message.content
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```")

    try:
        verdict = json.loads(text)
    except json.JSONDecodeError:
        # JSON 解析失败时的保守兜底：靠 must_include 硬判
        if not must_include:
            return {"verdict": "wrong", "reason": f"评审输出解析失败，且无硬性证据可依：{text[:100]}"}
        ratio = 1 - len(missing) / len(must_include)
        v = "correct" if ratio == 1 else ("partial" if ratio >= 0.5 else "wrong")
        return {"verdict": v, "reason": f"评审输出解析失败，按 must_include 兜底判定（缺失：{missing}）"}

    # ── 硬性证据与 LLM 判定冲突时，以硬性证据为准 ──
    # 规则：must_include 全部命中 → verdict 不得低于 partial
    #      must_include 缺失过半 → verdict 不得高于 partial
    if must_include and verdict["verdict"] == "wrong" and not missing:
        verdict = {"verdict": "partial",
                   "reason": f"评审判 wrong 但硬性证据全部命中，上调为 partial。原理由：{verdict.get('reason', '')}"}
    if must_include and verdict["verdict"] == "correct" and len(missing) > len(must_include) / 2:
        verdict = {"verdict": "partial",
                   "reason": f"评审判 correct 但硬性证据缺失过半（缺：{missing}），下调为 partial。原理由：{verdict.get('reason')}"}

    return verdict
