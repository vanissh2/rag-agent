"""agent.py —— 基于 LangChain 1.x create_agent 的智能体
含：任务规划提示词 + Redis 语义缓存 + 短期记忆压缩 + 长期记忆（提炼/召回）+ 会话持久化
★ 本版架构：工具通过 MCP 协议消费 mcp_server.py 暴露的知识库工具
★ LATS 引擎通过 --engine lats 启用。默认 --engine chain（原有单链模式，行为不变）。
★ 本版新增：Anthropic 式 Agent Skills —— citation 静态绑定（expand/answer/judge 共读同一份规范）
  + query-expansion 动态加载（expand 可输出 load_skill，技能沿该子树分支继承）。
  引用校验加入 zhconv 繁简归一化（知识库存在繁体资料）。
★ 本版修正 Skills 调度：待验证技能节点 UCT 最高优先（加载后必被展开）；
  同名技能全树只允许一个待验证实例（防重复加载浪费预算）；技能节点不消耗检索深度。
"""
import os
import re
import json
import math
import asyncio
import sys
from dataclasses import dataclass, field

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from zhconv import convert                        # ★ 繁简归一化
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langsmith import traceable
from cache import lookup_cache, write_cache
from memory import extract_facts, store_memories, recall_memories
from session import load_latest_session, save_session, start_new_session
from registry import REGISTRY, load_static        # ★ Skills 注册器

llm = ChatOpenAI(
    model="deepseek-v4-flash",
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com/v1",
    temperature=0,
)

# LATS 扩展（生成候选检索动作）需要多样性
llm_plan = ChatOpenAI(
    model="deepseek-v4-flash",
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com/v1",
    temperature=0.7,
)

MCP_SERVERS = {
    "rag-kb": {
        "url": "http://mcp-server:8001/mcp",
        "transport": "streamable_http",
    },
}

# ★ 静态绑定的技能：环境约束类，固定注入对应节点，不给模型"不遵守"的选项
SKILL_CITATION = load_static("citation")

SYSTEM_PROMPT = f"""你是知识库问答助手。回答问题前，先在心里完成以下步骤：

【1. 理解与拆解】
- 识别问题的核心意图。若问题包含多个子问题（比较、列举、多跳），
  先在内部列出每个子问题，不要急于检索。

【2. 规划检索】
- 为每个子问题分别制定检索词，必要时多次调用检索工具。
- 检索词应提炼为"知识库中可能出现的表述"，而不是照抄用户的口语化提问。
  （例如用户问"其中感知指什么"，检索词应提炼为"人工智能 感知 机器感知"）
- 多跳问题：先检索第一跳得到中间事实（如年份、名称），
  再以其为关键词进行第二次检索。
- 问题包含多个独立子部分时，优先使用批量检索工具 search_knowledge_batch，
  一次传入多个检索词。

【3. 评估证据】
- 检索结果中每条资料都带有相关度分数（rerank 分数，越高越相关）。
- 逐个检查子问题：检索结果是否足以回答它？
- 若结果相关度普遍很低或内容不对题，改写检索词重试（最多 3 次），
  仍不足则如实说明知识库中资料有限。

【4. 组织答案】
- 先给直接结论，再给依据；比较类问题用对比结构呈现。
- 只根据检索资料回答，不得使用你自身记忆中的知识。

（以上思考过程不必展示给用户，直接给出最终答案。）

原有规则继续有效：
- 回答前必须先检索，只根据资料回答
- 资料不足就如实说明
- 不要提及"前面几轮""这次"等对话过程

【技能规范（必须遵守）】
{SKILL_CITATION}"""


async def run_turn(messages):
    """一轮对话：从 MCP 服务端拉取工具 → 构建 agent → 异步调用。"""
    client = MultiServerMCPClient(MCP_SERVERS)
    tools = await client.get_tools()
    agent = create_agent(llm, tools=tools, system_prompt=SYSTEM_PROMPT)
    return await agent.ainvoke({"messages": messages})


# 工具调用可见性日志（观察 Agent 规划行为）
def _iter_s(result):
    """从 result 中提取全部工具调用。"""
    for msg in result["messages"]:
        for tc in getattr(msg, "s", None) or []:
            yield tc


def _print_tool_sequence(result):
    """把本轮 Agent 实际调用的工具序列打印出来——规划能力最直接的证据。
    ★ 固定输出到 stderr：评测模式下 stdout 只允许出现最终答案。"""
    seq = []
    for tc in _iter_s(result):
        args = tc.get("args", {}) or {}
        brief = args.get("query") or args.get("queries") or args.get("file_path") or ""
        seq.append(f"{tc['name']}({brief})")
    if seq:
        print(f"[agent] 本轮工具调用序列: {' → '.join(seq)}", file=sys.stderr)


# 缓存防护：指代类问题不查缓存
_PRONOUN_PATTERN = re.compile(r"(其中|那个|这个|上面|刚才|之后呢|它指|他们指)")


def should_bypass_cache(query: str) -> bool:
    return bool(_PRONOUN_PATTERN.search(query))


# 单轮问答核心（交互模式与评测模式共用）
async def answer_question(user_input, history, memory_summary=None, use_cache=True, use_memory=True):
    """返回：(最终回复文本, agent 完整 result)"""
    messages = []
    if use_memory:
        try:
            related = recall_memories(user_input)
            if related:
                messages.append({
                    "role": "user",
                    "content": "（以下是关于用户的长期记忆背景）\n" +
                               "\n".join(f"- {m}" for m in related),
                })
        except Exception as e:
            print(f"[memory] 记忆召回失败（跳过）: {e}", file=sys.stderr)

    if memory_summary:
        messages.append({
            "role": "user",
            "content": f"（以下是更早对话的摘要，供你参考背景）\n{memory_summary}",
        })

    messages += list(history)
    messages.append({"role": "user", "content": user_input})

    result = await run_turn(messages)
    _print_tool_sequence(result)
    reply = result["messages"][-1].content

    # 只缓存"知识问答类"回答
    if use_cache:
        used_tools = [tc["name"] for tc in _iter_s(result)]
        if any(t in used_tools for t in ("search_knowledge", "search_knowledge_batch")) \
                and "submit_ingest_task" not in used_tools:
            write_cache(user_input, reply)

    return reply, result


# ========== LATS 引擎：检索轨迹上的树搜索 ==========
# 每个树节点 = 一条"已执行的检索历史 + 已获取的资料"。
# 四个核心步骤：UCT 选择 → LLM 扩展候选动作 → 执行检索+LLM 评估 → 分数回传。
# 设计针对性：扩展提示词强制考虑"相关实体本身的词条"（解决跨词条检索缺口），
# 终答评估以"论断能否在资料中找到依据"为准（解决检索信心不足缺口）。
# ★ Skills：citation 静态注入；动态技能进索引，expand 可输出 load_skill，技能文本沿子树继承。

MAX_EXPANSIONS = 8   # 总扩展预算（从 12 降到 8：轨迹显示后 4 次在重复搜索）
BRANCH_FACTOR = 3    # 每个节点生成几个候选动作
MAX_DEPTH = 4        # 最大检索轮数
UCT_C = 1.4          # 探索系数
MAX_CONTEXT_CHARS = 6000  # 节点携带资料上限，防 token 爆炸
SKILL_NODE_VALUE = 0.5    # ★ load_skill 节点的中性分：不奖不罚，由分支后续节点证明价值


@dataclass
class Node:
    question: str
    depth: int = 0
    parent: "Node | None" = None
    children: list = field(default_factory=list)
    queries: list = field(default_factory=list)      # 到本节点为止的全部检索词
    context: str = ""                                # 累计资料（已去重）
    answer: str | None = None                        # 非-空 = 终答节点
    value: float = 0.0
    visits: int = 0
    # ★ Skills 相关字段
    skills_text: str = ""                            # 本分支累计加载的技能正文
    loaded_skills: set = field(default_factory=set)   # 本分支已加载的技能名（去重）
    is_skill_node: bool = False                      # 本节点是否为 load_skill 动作
    skill_name: str = ""                             # 加载的技能名（日志用）

    @property
    def terminal(self) -> bool:
        return self.answer is not None or self.depth >= MAX_DEPTH


def _uct_score(n: Node) -> float:
    # ★ 未访问节点，或"已加载技能但未展开"的节点 → 最高选择优先级。
    #   技能的价值只能由其子节点证明，悬空状态等于承诺未兑现；
    #   若不给优先权，技能节点会被 1.00 分支永远压制，加载了也从不被验证。
    if n.visits == 0 or (n.is_skill_node and not n.children):
        return float("inf")
    return n.value / n.visits + UCT_C * math.sqrt(
        math.log(n.parent.visits + 1) / n.visits)


def uct_select(node: Node) -> Node:
    """选择：沿树下行，每层挑 UCT 分最高的子节点，直到叶子"""
    while node.children and not node.terminal:
        node = max(node.children, key=_uct_score)
    return node


async def _get_search_tools() -> dict:
    """从 MCP 服务端拉取检索工具，返回 {工具名: 工具对象}"""
    client = MultiServerMCPClient(MCP_SERVERS)
    tools = await client.get_tools()
    return {t.name: t for t in tools}


def _walk(node: Node):
    yield node
    for c in node.children:
        yield from _walk(c)


def _root_of(node: Node) -> Node:
    """★ 沿父链上溯到根（护栏 3 的全树检查用）"""
    while node.parent:
        node = node.parent
    return node


def _extract_json(text: str) -> str:
    """剥离可能的 markdown 围栏，取出 JSON 数组"""
    m = re.search(r"\[.*\]", text or "", re.S)
    return m.group(0) if m else "[]"


# ★ 引用校验归一化：繁→简（zhconv）+ 空白剥离。知识库存在繁体资料，
#   judge 习惯性输出简体引用，"黃"≠"黄" 曾导致 8 个 answer 全部误判 0.70
def _norm(s: str) -> str:
    s = convert(s or "", "zh-cn")   # ★ 繁简归一化
    return re.sub(r"\s+", "", s)


async def expand(node: Node) -> list:
    """扩展：让 LLM 提出 BRANCH_FACTOR 个不同的下一步动作
    ★ 动作集新增 load_skill：动态加载技能，技能文本影响该子树后续分支
    """
    tried = "\n".join(f"- {q}" for q in node.queries) or "（尚未检索）"

    # ★ 本分支已加载的技能正文（继承自父节点）
    skills_section = f"已加载的技能（遵守其指引）：\n{node.skills_text}\n" if node.skills_text else ""

    # ★ 动态技能索引（第 1 层披露：只有元数据）
    skill_index = REGISTRY.render_index()
    skill_action_spec = (
        '若需要某项技能，可将其中一个动作设为 '
        '{"type": "load_skill", "skill": "技能名"}（加载后其内容在本分支后续生效）。\n'
        if skill_index else "")

    prompt = f"""{SKILL_CITATION}

你是检索规划器。问题：{node.question}

已执行的检索词：
{tried}

{skills_section}已获取的资料片段（节选）：
{node.context[:2000] or "（空）"}

{skill_index}
请提出 {BRANCH_FACTOR} 个互不相同的下一步动作，策略要多样化。
特别注意：
- 如果问题涉及"与某事物相关的其他实体"（比较、影响、邻接、排名），
  必须考虑直接检索【那个相关实体本身】的词条，而不是只在主体词条里找。
- 如果已有资料足以回答问题，其中一个动作可以是"直接作答"。
{skill_action_spec}严格输出 JSON 数组，每个元素三选一：
{{"type": "search", "queries": ["检索词1", "检索词2"]}}
{{"type": "answer", "answer": "基于已有资料的完整回答"}}
{{"type": "load_skill", "skill": "技能名"}}
不要输出其他内容。"""

    resp = await llm_plan.ainvoke(prompt, config={"tags": ["step:expand"]})
    try:
        actions = json.loads(_extract_json(resp.content))
    except Exception:
        actions = [{"type": "search", "queries": [node.question]}]  # 兜底

    children = []
    for a in actions[:BRANCH_FACTOR]:
        if a.get("type") == "load_skill":
            # ★ 动态技能加载节点
            name = (a.get("skill") or "").strip()
            # 护栏 1：技能必须真实存在；护栏 2：同分支不重复加载
            if name not in REGISTRY.skills or name in node.loaded_skills:
                continue
            # ★ 护栏 3：全树已有同名技能的"待验证"节点（已加载未展开）时，
            #   不重复创建——先把现有的验证完再说。
            #   配合 _uct_score 的 inf 优先级，保证每个技能最多一个待验证实例，
            #   杜绝上一版轨迹里 4 次重复加载的预算浪费。
            root = _root_of(node)
            if any(m.is_skill_node and m.skill_name == name and not m.children
                   for m in _walk(root)):
                continue
            # ★ depth 不 +1：加载技能不是检索推进，不应消耗 MAX_DEPTH 预算
            child = Node(question=node.question, depth=node.depth, parent=node)
            child.queries = list(node.queries)
            child.context = node.context
            child.skills_text = node.skills_text + "\n\n" + REGISTRY.load(name)
            child.loaded_skills = node.loaded_skills | {name}
            child.is_skill_node = True
            child.skill_name = name
            node.children.append(child)
            children.append(child)
            continue

        child = Node(question=node.question, depth=node.depth + 1, parent=node)
        # ★ 技能文本沿子树继承
        child.skills_text = node.skills_text
        child.loaded_skills = set(node.loaded_skills)
        if a.get("type") == "answer":
            child.answer = a.get("answer") or ""
            child.context = node.context
            child.queries = list(node.queries)
        else:
            child.queries = list(node.queries) + list(a.get("queries", []))
        node.children.append(child)
        children.append(child)
    return children


async def run_searches(node: Node, tools: dict) -> str:
    """执行本节点新增的检索词（多词优先走批量工具），返回检索结果文本"""
    new_queries = node.queries[len(node.parent.queries):]
    if not new_queries:
        return ""
    try:
        if len(new_queries) > 1 and "search_knowledge_batch" in tools:
            return str(await tools["search_knowledge_batch"].ainvoke(
                {"queries": new_queries}))
        parts = []
        for q in new_queries:
            if "search_knowledge" in tools:
                parts.append(str(await tools["search_knowledge"].ainvoke({"query": q})))
        return "\n\n".join(parts)
    except Exception as e:
        return f"（检索 {new_queries!r} 失败：{e}）"


def merge_context(old: str, new: str) -> str:
    """按段落去重合并，控制总长度"""
    seen, merged = set(), []
    for para in (old + "\n\n" + new).split("\n\n"):
        p = para.strip()
        if p and p not in seen:
            seen.add(p)
            merged.append(p)
    return "\n\n".join(merged)[:MAX_CONTEXT_CHARS]


# 评估器：搜索节点评估全量资料；终答节点引用验证式评估（judge 先逐字摘引用再判定，
# 引用经繁简+空白归一化后必须在资料中真实命中，否则满分压到 0.7）。
async def evaluate(node: Node, tools: dict) -> float:
    if node.answer is None:
        new_ctx = await run_searches(node, tools)
        node.context = merge_context(node.parent.context, new_ctx)
        prompt = f"""评估以下资料对回答问题的价值。问题：{node.question}
资料：
{node.context}
评分标准（0~1 的数字）：
1.0 = 资料完整包含答案所需信息
0.6 = 资料部分相关，但关键信息缺失
0.2 = 资料几乎不相关
0.0 = 没有有效资料
只输出数字。"""
        resp = await llm.ainvoke(prompt, config={"tags": ["step:evaluate"]})
        m = re.search(r"([01](?:\.\d+)?)", resp.content or "")
        return float(m.group(1)) if m else 0.0

    # —— 终答节点：答案 + 资料一起给评估器 ——
    # ★ 静态注入 citation 技能：judge 与 expand/answer 读同一份规范，两端规则不会漂移
    prompt = f"""{SKILL_CITATION}

评估候选答案的质量。问题：{node.question}
资料：
{node.context}
候选答案：
{node.answer}
第一步：从资料中逐字摘出支持该答案的关键句；找不到任何支持则写"无引用"。
第二步：判定答案：
- full = 正确回答了所问问题，且有资料支持
- partial = 回答了但需推断拼接，或只答对一部分
- wrong = 答非所问、与资料矛盾、或主要依赖资料外的知识
严格输出 JSON：{{"quote": "...", "verdict": "full|partial|wrong"}}"""
    resp = await llm.ainvoke(prompt, config={"tags": ["step:evaluate"]})
    try:
        m = re.search(r"\{.*\}", resp.content or "", re.S)
        data = json.loads(m.group(0))
    except Exception:
        return 0.5
    score = {"full": 1.0, "partial": 0.7, "wrong": 0.3}.get(
        data.get("verdict", ""), 0.5)
    # ★ 程序化校验：声称的引用必须真的在资料里（繁简+空白归一化后比对）
    quote = (data.get("quote") or "").strip()
    if score > 0.7 and (not quote or quote == "无引用"
                       or _norm(quote) not in _norm(node.context)):
        score = 0.7
    return score


def backpropagate(node: Node, value: float):
    """回传：分数沿树上溯，父节点取历史最大值（保留最优分支语义）"""
    while node is not None:
        node.visits += 1
        node.value = max(node.value, value)
        node = node.parent


@traceable(name="lats_answer", tags=["engine:lats"])
async def lats_answer(question: str, n_expansions: int = MAX_EXPANSIONS):
    """LATS 主循环。返回 (最终答案, 搜索轨迹日志)"""
    tools = await _get_search_tools()
    root = Node(question=question)
    log = []
    for i in range(n_expansions):
        leaf = uct_select(root)
        if leaf.terminal and leaf.answer is None:
            leaf.visits += 1  # 深度耗尽的死路，标记后跳过
            continue
        for child in await expand(leaf):
            # ★ load_skill 节点不烧评估调用：技能本身不产生资料，
            #   给中性分回传，价值由该分支后续节点证明
            if child.is_skill_node:
                backpropagate(child, SKILL_NODE_VALUE)
                log.append(f"{'  ' * child.depth}load_skill({child.skill_name}) "
                           f"→ {SKILL_NODE_VALUE:.2f}")
                continue
            v = await evaluate(child, tools)
            backpropagate(child, v)
            tag = (child.queries[-1] if child.queries and child.answer is None
                   else "answer")
            log.append(f"{'  ' * child.depth}{tag} → {v:.2f}")
        # ★ 心跳日志：每轮扩展后输出进度与当前最优分，长任务不再盲等
        print(f"[lats] 扩展 {i+1}/{n_expansions} 完成, "
              f"当前最优分: {max((n.value for n in _walk(root)), default=0):.2f}",
              file=sys.stderr)

    terminals = [n for n in _walk(root) if n.answer]
    if terminals:
        best = max(terminals, key=lambda n: n.value)
        return best.answer, "\n".join(log)

    # 预算内没有任何终答：取最佳叶子强制作答一次
    leaves = [n for n in _walk(root) if n.depth > 0]
    best = max(leaves, key=lambda n: n.value) if leaves else root
    resp = await llm.ainvoke(
        f"仅根据以下资料回答，资料不足就明确说明。\n\n"
        f"{best.skills_text}\n\n资料：\n{best.context}\n\n问题：{question}")
    return resp.content, "\n".join(log)


# 评测模式：一问一答，无状态
_QUOTA_KEYWORDS = ("402", "insufficient", "quota", "balance", "余额", "充值")
_MAX_RETRIES = 3
_RETRY_BASE_DELAY = 5  # 秒，指数退避基数


async def _retry_wrapper(attempt_fn, label: str):
    """通用重试壳：单事件循环内指数退避；额度类错误快速失败"""
    last_err = None
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            return await attempt_fn()
        except Exception as e:
            last_err = e
            err_text = f"{type(e).__name__}: {e}"
            if any(kw.lower() in err_text.lower() for kw in _QUOTA_KEYWORDS):
                print(f"[eval] ✗ API 额度不足，快速失败（不重试）: {err_text}",
                      file=sys.stderr)
                raise
            delay = _RETRY_BASE_DELAY * (2 ** (attempt - 1))
            print(f"[eval] [{label}] 第 {attempt}/{_MAX_RETRIES} 次尝试失败: "
                  f"{err_text}，{delay}s 后重试", file=sys.stderr)
            await asyncio.sleep(delay)
    print(f"[eval] ✗ [{label}] 重试 {_MAX_RETRIES} 次后仍失败: "
          f"{type(last_err).__name__}: {last_err}", file=sys.stderr)
    raise last_err


def run_single(question: str) -> str:
    """评测专用入口（单链引擎）：临时会话、不碰缓存、不碰记忆、不落盘。
    stdout 只输出最终答案，过程日志全部走 stderr。"""
    async def _attempt():
        reply, result = await answer_question(
            question, [], use_cache=False, use_memory=False)
        if not (reply and str(reply).strip()):
            last = result["messages"][-1]
            meta = getattr(last, "response_metadata", {}) or {}
            raise RuntimeError(
                f"LLM 返回空内容 | finish_reason={meta.get('finish_reason')} | "
                f"msg_type={type(last).__name__} | 消息数={len(result['messages'])} | "
                f"content_repr={repr(last.content)[:100]}")
        return reply
    return asyncio.run(_retry_wrapper(_attempt, "chain"))


def lats_single(question: str) -> str:
    """评测专用入口（LATS 引擎）：搜索轨迹打印到 stderr，stdout 只有答案"""
    async def _attempt():
        answer, log = await lats_answer(question)
        print("[lats] 搜索轨迹：\n" + log, file=sys.stderr)
        if not (answer and str(answer).strip()):
            raise RuntimeError("LATS 最终答案为空")
        return answer
    return asyncio.run(_retry_wrapper(_attempt, "lats"))


# ========== 短期记忆管理 ==========
MAX_HISTORY_CHARS = 6000
KEEP_LAST = 6
memory_summary = ""
history = []


def history_chars(messages):
    return sum(len(m["content"]) for m in messages)


def compress_memory():
    """把 history 中较老的消息压缩进 memory_summary，只保留最近 KEEP_LAST 条原文。"""
    global memory_summary, history
    if len(history) <= KEEP_LAST:
        return
    old_msgs = history[:-KEEP_LAST]
    history = history[-KEEP_LAST:]
    text = ""
    if memory_summary:
        text += f"【已有摘要】\n{memory_summary}\n\n"
    text += "【新增对话】\n"
    for m in old_msgs:
        text += f"{'用户' if m['role'] == 'user' else '助手'}: {m['content']}\n"
    try:
        resp = llm.invoke(
            "将以下对话记录压缩成简明摘要。保留：用户的核心意图、已解决的问题及结论、"
            "用户提到的关键信息（文件名、术语、偏好）。丢弃：寒暄、重复内容、过程性叙述。"
            "直接输出摘要，不要加任何前言。\n\n" + text)
        memory_summary = resp.content
        print(f"[memory] 压缩完成：{len(old_msgs)} 条消息 → 摘要 {len(memory_summary)} 字")
    except Exception as e:
        history = old_msgs + history
        print(f"[memory] 压缩失败，保留原文继续: {e}")
        return
    try:
        save_session(history, memory_summary)
    except Exception as e:
        print(f"[session] 保存失败（不影响对话）: {e}")
    try:
        facts = extract_facts(text)
        store_memories(facts)
    except Exception as e:
        print(f"[memory] 长期记忆提炼失败（不影响对话）: {e}")


# ========== 交互模式 ==========
def main():
    global history, memory_summary
    history, memory_summary = load_latest_session()
    print("智能体已启动（工具经 MCP 协议获取，输入 quit 退出，输入 new 开启新会话）")

    while True:
        user_input = input("\n你: ")
        if user_input.strip() in ("quit", "exit"):
            break
        if user_input.strip() == "new":
            history, memory_summary = start_new_session()
            print("\n已开启新会话（长期记忆仍然保留）")
            continue

        user_input = user_input.encode("utf-8", "replace").decode("utf-8")
        cached = None
        if should_bypass_cache(user_input) and history:
            print("[cache] 问题含指代词，依赖上下文，跳过缓存查询")
        else:
            cached = lookup_cache(user_input)

        if cached is not None:
            print(f"\n助手（缓存）: {cached}")
            history.append({"role": "user", "content": user_input})
            history.append({"role": "assistant", "content": cached})
            try:
                save_session(history, memory_summary)
            except Exception as e:
                print(f"[session] 保存失败（不影响对话）: {e}")
            continue

        history.append({"role": "user", "content": user_input})
        if history_chars(history) > MAX_HISTORY_CHARS:
            compress_memory()
        try:
            reply, _ = asyncio.run(answer_question(
                user_input, history[:-1], memory_summary))
        except Exception as e:
            print(f"\n[错误] 本轮调用失败: {e}")
            print("[提示] 请确认 MCP 服务端已启动：docker compose ps / docker logs mcp-server")
            history.pop()
            continue
        print(f"\n助手: {reply}")
        history.append({"role": "assistant", "content": reply})
        try:
            save_session(history, memory_summary)
        except Exception as e:
            print(f"[session] 保存失败（不影响对话）: {e}")


# ========== 入口 ==========
# 用法：
#   python agent.py --question "问题"                 # 单链引擎（默认，行为与原版一致）
#   python agent.py --engine lats --question "问题"   # LATS 树搜索引擎
if __name__ == "__main__":
    args = sys.argv[1:]
    engine = "chain"
    if "--engine" in args:
        i = args.index("--engine")
        engine = args[i + 1] if i + 1 < len(args) else "chain"
        args = args[:i] + args[i + 2:]

    if "--question" in args:
        q_idx = args.index("--question")
        question = " ".join(args[q_idx + 1:]).strip()
        entry = lats_single if engine == "lats" else run_single
        try:
            answer = entry(question)
            print(answer)  # stdout：只有最终答案
        except Exception as e:
            # ★ stdout 保持干净；死因完整写入 stderr 供评测脚本落盘
            print(f"[eval] 评测模式调用失败: {type(e).__name__}: {e}", file=sys.stderr)
            sys.exit(1)
    else:
        main()
