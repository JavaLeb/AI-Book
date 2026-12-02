import rich
from langchain.agents import create_agent
from model_identifiers import llama3dot2_3b_identifier


def get_weather(city: str) -> str:
    """Get weather for a given city."""

    return f"It's always sunny in {city}!"


agent = create_agent(
    model=llama3dot2_3b_identifier,
    tools=[get_weather],
)

stream = agent.stream(
    {"messages": [{"role": "user", "content": "What is the weather in SF?"}]},
    stream_mode="messages",
    version="v2",
)

print(f'type(stream): {type(stream)}')
flag = True
full_content = []
full_metadata = []
for chunk in stream:
    if flag:
        print(f'type(chunk): {type(chunk)}')
        flag = False
    print('+' * 60 + 'chunk' + '+' * 60)
    rich.print(chunk)

    token, meta_data = chunk["data"]
    full_content.append(token.content_blocks)
    full_metadata.append(meta_data)

for content in full_content:
    print(f'content: {content}')
for metadata in full_metadata:
    print(f'metadata: {metadata}')
