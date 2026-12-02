from langchain.agents import create_agent
from langgraph.config import get_stream_writer
from model_identifiers import llama3dot2_3b_identifier
import rich


def get_weather(city: str) -> str:
    """Get weather for a given city."""

    writer = get_stream_writer()
    # stream any arbitrary data
    writer(f"Looking up data for city: {city}")
    writer(f"Acquired data for city: {city}")

    return f"It's always sunny in {city}!"


agent = create_agent(
    model=llama3dot2_3b_identifier,
    tools=[get_weather],
)
stream = agent.stream(
    input={"messages": [{"role": "user", "content": "What is the weather in SF?"}]},
    stream_mode="custom",
    version="v2",
)

print(f'type(stream): {type(stream)}')
flag = True
for chunk in stream:
    if flag:
        print(f'type(chunk): {type(chunk)}')
        print(f'type(chunk["data"]): {type(chunk["data"])}')
        flag = False
    print('+' * 60 + 'chunk' + '+' * 60)
    rich.print(chunk)
