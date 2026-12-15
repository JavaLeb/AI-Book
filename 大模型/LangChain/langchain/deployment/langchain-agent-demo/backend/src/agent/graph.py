"""Agent 图定义：LangGraph 的入口，供 `langgraph dev` / LangSmith 部署加载。"""

from __future__ import annotations

import os

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.chat_models import init_chat_model

from agent.prompts import SYSTEM_PROMPT
from agent.tools import TOOLS


def _build_model():
    """读取环境变量构造模型，默认走 OpenAI 协议。

    任何兼容 OpenAI 协议的服务都可以接入（DeepSeek、通义千问、vLLM 等），
    只要同时设置 OPENAI_BASE_URL 即可。
    """
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "缺少 OPENAI_API_KEY。请复制 backend/.env.example 为 backend/.env 并填入密钥。"
        )

    kwargs: dict = {"temperature": 0}
    if base_url := os.getenv("OPENAI_BASE_URL"):
        kwargs["base_url"] = base_url

    return init_chat_model(os.getenv("AGENT_MODEL", "openai:gpt-4.1"), **kwargs)


graph = create_agent(
    model=_build_model(),
    tools=TOOLS,
    system_prompt=SYSTEM_PROMPT,
    middleware=[
        # 订票是「有副作用」的动作：执行前暂停，等人在前端点确认。
        # 恢复时前端发送 {"decisions": [{"type": "approve"}]}。
        HumanInTheLoopMiddleware(interrupt_on={"book_flight": True}),
    ],
    name="travel_agent",
)
