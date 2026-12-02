import rich
from langchain.agents import create_agent
from model_identifiers import llama3dot2_3b_identifier


def get_weather(city: str) -> str:
    """Get weather for a city."""
    return f"It's always sunny in {city}!"


agent = create_agent(
    model=llama3dot2_3b_identifier,
    tools=[get_weather],
)

stream = agent.stream_events(input={
    "messages": [{"role": "user", "content": "What is the weather in SF?"}],
}, version="v3")

# print(f'type(stream): {type(stream)}')
# print(f'type(stream.messages): {type(stream.messages)}')
# print(f'type(stream.tool_calls): {type(stream.tool_calls)}')
# print(f'type(stream.values): {type(stream.values)}')
# print(f'type(stream.output): {type(stream.output)}')
# print(f'type(stream.subgraphs): {type(stream.subgraphs)}')
# print(f'type(stream.subagents): {type(stream.subagents)}')
from langchain_core.language_models.chat_model_stream import ChatModelStream

print('+' * 60 + "messages" + '+' * 60)
for message in stream.messages:
    print('+' * 30 + "message" + '+' * 30)
    print(f"[type(message)]:{type(message)}")

    print(f'[type(message.text)]:{type(message.text)}')
    print(f'[message.text]:{message.text}')

    print(f'[type(meesage.output)]:{type(message.output)}')
    print(f'[message.output]:{message.output}')

    print(f'[type(message.reasoning)]:{type(message.reasoning)}')
    print(f'[message.reasoning]:{message.reasoning}')

    print(f'[type(message.tool_calls)]:{type(message.tool_calls)}')
    print(f'[message.tool_calls]:{message.tool_calls}')

    print(f"[message.node]:{message.node}")

    for delta in message.reasoning:
        print(f"[reasoning_delta] {delta}", end="", flush=True)

    for delta in message.text:
        print(f'[text_delta]:{delta}', end="|\n", flush=True)

    for chunk in message.tool_calls:
        print(f"[tool_calls_chunk]: {chunk}")

    print(f"[finalized tool calls]: {message.tool_calls.get()}")

print('+' * 60 + "tool_calls" + '+' * 60)
for call in stream.tool_calls:
    print(f"{call.tool_name}({call.input})")
    for delta in call.output_deltas:
        print(delta, end="", flush=True)
    print(call.output, call.error)


print('+' * 60 + "state snapshots" + '+' * 60)
for snapshot in stream.values:
    print(f'stream.values: {snapshot}')

print('+' * 60 + "final agent state" + '+' * 60)
rich.print(stream.output)


