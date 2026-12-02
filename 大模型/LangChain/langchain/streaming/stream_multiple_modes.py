from langchain.agents import create_agent
from langgraph.config import get_stream_writer
from model_identifiers import llama3dot2_3b_identifier


def get_weather(city: str) -> str:
    """Get weather for a given city."""
    print(f"正在调用工具get_weather........................")
    writer = get_stream_writer()
    writer(f"Looking up data for city: {city}")
    writer(f"Acquired data for city: {city}")
    return f"It's always sunny in {city}!"


agent = create_agent(
    model=llama3dot2_3b_identifier,
    tools=[get_weather],
)

for chunk in agent.stream(
        {"messages": [{"role": "user", "content": "What is the weather in SF?"}]},
        stream_mode=["updates", "custom"],
        version="v2",
):
    print(f"stream_mode: {chunk['type']}")
    print(f"content: {chunk['data']}")
    print("\n")
