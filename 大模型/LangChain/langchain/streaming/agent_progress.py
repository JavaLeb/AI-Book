import rich
from langchain.agents import create_agent
from langchain_core.utils.uuid import uuid7
from langgraph.checkpoint.memory import InMemorySaver
from model_identifiers import llama3dot2_3b_identifier


def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"


agent = create_agent(
    model=llama3dot2_3b_identifier,
    tools=[get_weather],
    checkpointer=InMemorySaver()
)
config = {"configurable": {"thread_id": str(uuid7())}}
stream = agent.stream(
    input={"messages": [{"role": "user", "content": "What is the weather in SF?"}]},
    config=config,
    stream_mode="updates",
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

