"""mcp_server.py —— 把 RAG 知识库能力暴露为 MCP（Model Context Protocol）服务

架构定位：
- 复用 tools.py 里已有的 5 个工具（docstring 自动转为 MCP 工具描述）
- 以 streamable HTTP 传输运行在 8001 端口，供 MCP 客户端连接
- 注意：本进程会独立加载 reranker（GPU），与 agent 进程各持一份显存"""

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from mcp.server.fastmcp import FastMCP
from tools import ALL_TOOLS

mcp = FastMCP(
    name="rag-knowledge-base",
    host="0.0.0.0",     # 允许容器网络内其他服务访问
    port=8001,
)

for t in ALL_TOOLS:
    mcp.add_tool(t.func, name=t.name, description=t.description)
    print(f"[mcp] 已注册工具: {t.name}")

if __name__ == "__main__":
    print("[mcp] 知识库 MCP 服务启动于 http://0.0.0.0:8001/mcp")
    mcp.run(transport="streamable-http")
