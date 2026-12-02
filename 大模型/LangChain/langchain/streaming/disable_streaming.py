import rich
from model_identifiers import llama3dot2_3b_identifier
from langchain.chat_models import init_chat_model


def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"


def get_response(model,streaming) -> None:
    tool_model = model.bind_tools(tools=[get_weather])
    response = tool_model.stream(
        input="What is the weather in SF?",
    )

    print(f'type(response): {type(response)}')
    for chunk in response:
        print('+' * 60 + streaming + '+' * 60)
        rich.print(chunk)


model = init_chat_model(model=llama3dot2_3b_identifier)
get_response(model,'streaming')

model = init_chat_model(model=llama3dot2_3b_identifier,
                        # streaming=False,   # 无效
                        disable_streaming=True  # 有效
                        )
get_response(model,'disable_streaming')
