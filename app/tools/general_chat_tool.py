from typing import Dict, List

from app.llm_client import LLMClient


class GeneralChatTool:
    def __init__(self, llm_client: LLMClient) -> None:
        self.llm_client = llm_client

    def chat(self, history: List[Dict[str, str]], user_input: str) -> str:
        """Alias for generalChat(context, userInput) — assignment naming."""
        return self.general_chat(history, user_input)

    def general_chat(self, history: List[Dict[str, str]], user_input: str) -> str:
        system = "אתה עוזר AI ידידותי. ענה בעברית טבעית וברורה. אל תחזיר JSON."
        return self.llm_client.conversational_chat(
            system_instruction=system,
            history=history,
            user_input=user_input,
            temperature=0.4,
        )
