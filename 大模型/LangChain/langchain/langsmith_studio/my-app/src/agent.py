from langchain.agents import create_agent


def send_email(to: str, subject: str, body: str):
    """Send an email"""
    email = {
        "to": to,
        "subject": subject,
        "body": body
    }
    # ... email sending logic

    return f"Email sent to {to}"


llama3dot2_3b_identifier = "ollama:llama3.2:3b"
agent = create_agent(
    model=llama3dot2_3b_identifier,
    tools=[send_email],
    system_prompt="You are an email assistant. Always use the send_email tool.",
)
