"""The chat model, set up in one place."""

from langchain_openai import ChatOpenAI


def chat_model(name: str) -> ChatOpenAI:
    """Reads OPENAI_API_KEY from the environment."""
    return ChatOpenAI(model=name, max_tokens=16000, reasoning_effort="medium", use_responses_api=False)
