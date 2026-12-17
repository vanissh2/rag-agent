# RAG Agent

基于 LangChain 1.x 的知识库问答智能体：工具经 MCP 协议解耦、可选 LATS 树搜索检索、
Anthropic 式 Agent Skills、语义缓存与长期记忆。完整 Docker Compose 栈，一条命令起全环境。

## 架构

```
用户提问 ──► agent.py（LangChain create_agent）
              │  ① Redis 语义缓存查询（指代类问题自动绕过）
              │  ② 长期记忆召回 + 短期对话摘要注入
              ▼
         MCP 协议 ──► mcp_server.py ──► pgvector（知识库）
                                          ▲
文档摄入 ──► RabbitMQ ──► worker.py ──────┘（异步，不阻塞问答）
```

组件：`rag-app`（交互/评测入口）、`mcp-server`（检索工具服务）、`worker`（异步摄入）、
`pgvector`（向量库 + 记忆）、`redis-stack`（语义缓存）、`rabbitmq`（任务队列）。
全程 LangSmith 追踪（可选）。

## 核心设计

- **MCP 化工具**：检索工具独立进程暴露，agent 端 `MultiServerMCPClient` 拉取——
  换工具实现不用动 agent。
- **双引擎**：默认 `chain`（单链模式）；`--engine lats` 启用树搜索
  （UCT 选择 → LLM 扩展候选检索动作 → 执行 + LLM 评估 → 分数回传），
  针对跨词条多跳检索与检索信心不足两类失败模式设计。
- **Agent Skills**：`citation` 规范静态绑定（不给模型“不遵守”的选项）；
  技能支持沿 LATS 树分支动态加载与继承；同名技能全树仅允许一个待验证实例。
- **带边界的语义缓存**：只缓存知识问答类回答；指代类问题（"其中""刚才那个"）
  不查缓存——缓存的第一课是知道何时**不**用它。
- **三层记忆**：短期对话压缩摘要 / 长期事实提炼与召回 / 会话持久化。
- **工程细节**：繁简归一化（zhconv）对齐繁体知识库；评测模式下工具日志走 stderr
  保证 stdout 纯净。

## 快速开始

**要求**：Docker + Docker Compose，NVIDIA GPU（embedding 本地推理），首次构建需下载模型。

```bash
git clone https://github.com/vanissh2/rag-agent.git
cd rag-agent

# 1. 配置密钥（DeepSeek API key 必填）
cp .env.example .env
# 编辑 .env 填入 DEEPSEEK_API_KEY

# 2. 起全栈
docker compose up -d --build

# 3. 数据库迁移（建表）
docker compose exec rag-app python migrate.py

# 4. 摄入文档（异步，经 RabbitMQ 由 worker 处理）
（我是通过爬虫脚本从维基百科上爬取一些知识文档）

# 5. 交互问答
docker compose exec rag-app python agent.py
```

首次运行会下载 embedding 模型到 `models` volume（走 hf-mirror）；
栈内已设 `HF_HUB_OFFLINE=1`，模型就位后离线可用。

## 项目结构

```
agent.py         # 主入口：双引擎（chain / lats）、缓存、记忆、Skills 调度
mcp_server.py    # MCP 服务端：暴露知识库检索工具
retrieval.py     # 检索：向量召回 + rerank
memory.py        # 长期记忆提炼与召回
cache.py         # Redis 语义缓存
session.py       # 会话持久化
registry.py      # Skills 注册器（静态绑定 / 动态加载）
ingest_core.py   # 摄入核心
worker.py        # 异步摄入 worker（RabbitMQ 消费者）
tools.py / migrate.py / cache.py ...
skills/          # 技能规范（citation 等）
tests/           # 单元测试
scripts/         # 工具脚本
```

## 可观测性

配置 `LANGSMITH_API_KEY` 后，每轮对话的工具调用序列、LATS 树搜索轨迹
可在 LangSmith 中回放；本地终端也会打印每轮工具调用序列（规划行为的直接证据）。
