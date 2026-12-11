import os
from pathlib import Path
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient


def build_model_client() -> OpenAIChatCompletionClient:
    api_key = os.environ.get("AVALAI_API_KEY")
    if not api_key:
        raise ValueError("AVALAI_API_KEY environment variable is not set.")

    base_url = os.environ.get("AVALAI_BASE_URL", "https://api.avalai.ir/v1")
    model = os.environ.get("AVALAI_MODEL", "gpt-4o-mini")

    return OpenAIChatCompletionClient(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=0.7,
    )


def load_prompt(filename: str, prompts_dir: Path = Path("prompts")) -> str:
    return (prompts_dir / filename).read_text(encoding="utf-8").strip()


def build_agents(model_client: OpenAIChatCompletionClient) -> tuple[AssistantAgent, AssistantAgent, AssistantAgent]:
    author = AssistantAgent(
        name="Author",
        model_client=model_client,
        system_message=load_prompt("author.txt"),
    )
    editor = AssistantAgent(
        name="Editor",
        model_client=model_client,
        system_message=load_prompt("editor.txt"),
    )
    storyteller = AssistantAgent(
        name="Storyteller",
        model_client=model_client,
        system_message=load_prompt("storyteller.txt"),
    )
    return author, editor, storyteller
