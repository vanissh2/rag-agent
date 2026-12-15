"""mcp_client_test.py —— MCP 客户端连通性测试（适配 langchain-mcp-adapters >= 0.1.0）"""
import asyncio

from langchain_mcp_adapters.client import MultiServerMCPClient


async def main():
    client = MultiServerMCPClient({
        "rag-kb": {
            "url": "http://localhost:8001/mcp",
            "transport": "streamable_http",
        }
    })

    tools = await client.get_tools()
    print(f"[test] MCP 服务端暴露的工具: {[t.name for t in tools]}")

    # 挑一个工具实际调用，验证端到端链路
    for t in tools:
        if t.name == "search_knowledge":
            result = await t.ainvoke({"query": "长江 全长 多少公里"})
            print(f"[test] search_knowledge 返回:\n{result[:300]}...")
            break


asyncio.run(main())
