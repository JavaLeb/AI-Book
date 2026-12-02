from langchain_core.tools import tool
from model_identifiers import llama3dot2_3b_identifier
from langchain.agents import create_agent
from langchain.agents.middleware import ToolErrorMiddleware, ToolRetryMiddleware, ToolCallRequest
import asyncio


# ---------- 1. 定义工具 ----------
@tool
def search_tool(query: str) -> str:
    """搜索工具：演示 ValueError 会被转成错误消息回传给模型。"""

    if not query.strip():
        raise ValueError("query不能为空")

    return f"搜索到{query}"


@tool
def database_tool(sql: str) -> str:
    """数据库工具：演示其他异常会向上抛出并中止本次运行。"""

    if "drop" in sql.lower():
        raise RuntimeError("禁止执行危险SQL")

    return f"查询结果：{sql}"


@tool
async def api_tool(endpoint: str) -> str:
    """API 工具（异步）：演示 ConnectionError 的处理。"""

    if endpoint.startswith("http://bad"):
        raise ConnectionError("无法连接到远端服务")

    return f"API响应：{endpoint}"


def on_error(exc: Exception, request: ToolCallRequest) -> str | None:
    # Surface ValueError to the model so it can correct the input
    if isinstance(exc, ValueError):
        return f"`{request.tool_call['name']}` failed: {type(exc).__name__}. 现在搜索字符串“a” and retry."
    # Let all other exceptions propagate (halts the run)
    return None


# Async-only usage
async def aon_error(exc: Exception, request: ToolCallRequest) -> str | None:
    if isinstance(exc, ConnectionError):
        return f"Tool `{request.tool_call['name']}` encountered a connection error."
    return None


agent = create_agent(
    model=llama3dot2_3b_identifier,
    tools=[search_tool, database_tool],
    middleware=[
        # Place retry inner so exceptions reach ToolErrorMiddleware after retries are exhausted
        ToolErrorMiddleware(on_error=on_error, tools=["search_tool"])
    ],
)

# Async-only: pass aon_error alone (do not pass on_error)
async_agent = create_agent(
    model=llama3dot2_3b_identifier,
    tools=[api_tool],
    middleware=[ToolErrorMiddleware(aon_error=aon_error)],
)


# ---------- 5. 运行演示 ----------
def run_sync_demo():
    print("=== 同步 Agent：ValueError 被转成消息回传给模型 ===")
    response = agent.invoke(
        {"messages": [{"role": "user", "content": "请用 search_tool 搜索一个空字符串"}]}
    )
    for msg in response["messages"]:
        msg.pretty_print()


async def run_async_demo():
    print("=== 异步 Agent：ConnectionError 被 aon_error 捕获 ===")
    response = await async_agent.ainvoke(
        {"messages": [{"role": "user", "content": "调用 api_tool 访问 http://bad.example"}]}
    )
    for msg in response["messages"]:
        msg.pretty_print()


if __name__ == "__main__":
    run_sync_demo()
    # asyncio.run(run_async_demo())
