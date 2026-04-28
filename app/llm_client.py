from typing import Dict, List, Optional

import google.generativeai as genai

from app.config import Config


class LLMClient:
    def __init__(self, config: Config) -> None:
        self.config = config
        genai.configure(api_key=config.gemini_api_key)
        self.model = genai.GenerativeModel(model_name=config.gemini_model)

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        response_json: Optional[bool] = None,
    ) -> str:
        """
        Low-level Gemini call with OpenAI-style message list.
        response_json: True = force application/json (router). False = plain text (general chat / final answer).
        None = infer from system prompt (router detection).
        """
        try:
            system_instruction, gemini_contents = self._convert_messages_for_gemini(messages)
            if response_json is True:
                wants_json = True
            elif response_json is False:
                wants_json = False
            else:
                wants_json = self._looks_like_router_request(messages)
            model_kwargs: Dict = {"model_name": self.config.gemini_model}
            if system_instruction:
                model_kwargs["system_instruction"] = system_instruction
            active_model = genai.GenerativeModel(**model_kwargs)
            response = active_model.generate_content(
                gemini_contents,
                generation_config={
                    "temperature": temperature,
                    **({"response_mime_type": "application/json"} if wants_json else {}),
                },
            )
            content = self._extract_text(response)
            if not content.strip():
                raise RuntimeError("התקבלה תשובה ריקה מ-Gemini.")
            return content
        except Exception as exc:
            err = str(exc).lower()
            if "429" in err or "rate" in err:
                raise RuntimeError("שגיאת מגבלת קצב מול Gemini. נסה שוב בעוד רגע.") from exc
            if "api key" in err or "permission" in err or "unauthorized" in err:
                raise RuntimeError("שגיאת אימות מול Gemini. בדוק את ה-API key.") from exc
            if "network" in err or "connection" in err or "timeout" in err:
                raise RuntimeError("שגיאת רשת בגישה ל-Gemini.") from exc
            raise RuntimeError(f"שגיאה בפנייה ל-Gemini: {exc}") from exc

    def conversational_chat(
        self,
        system_instruction: str,
        history: List[Dict[str, str]],
        user_input: str,
        temperature: float = 0.4,
    ) -> str:
        """
        Free general chat with Gemini.
        This method is used only for normal conversation, not for router JSON.

        It injects the conversation history as plain text context and asks Gemini
        to answer naturally in Hebrew.
        """
        system_text = (system_instruction or "").strip()
        current_input = (user_input or "").strip()

        if not current_input:
            raise RuntimeError("לא התקבל קלט משתמש לשיחה חופשית.")

        history_lines: List[str] = []
        recent_history = history[-10:] if history else []

        for msg in recent_history:
            if not isinstance(msg, dict):
                continue

            role = (msg.get("role") or "").strip().lower()
            content = (msg.get("content") or "").strip()

            if not content:
                continue

            if role == "user":
                history_lines.append(f"משתמש: {content}")
            elif role in ("assistant", "model"):
                history_lines.append(f"עוזר: {content}")

        history_text = "\n".join(history_lines).strip()

        prompt_parts: List[str] = []

        if system_text:
            prompt_parts.append(system_text)
        else:
            prompt_parts.append(
                "אתה עוזר AI ידידותי. ענה בעברית טבעית וברורה. אל תחזיר JSON."
            )

        if history_text:
            prompt_parts.append("היסטוריית השיחה עד עכשיו:")
            prompt_parts.append(history_text)

        prompt_parts.append("הודעת המשתמש הנוכחית:")
        prompt_parts.append(current_input)
        prompt_parts.append("ענה למשתמש בעברית טבעית וברורה.")

        prompt = "\n\n".join(prompt_parts)

        try:
            response = self.model.generate_content(
                prompt,
                generation_config={
                    "temperature": temperature,
                },
            )

            content = self._extract_text(response)

            if not content.strip():
                raise RuntimeError("התקבלה תשובה ריקה מ-Gemini בשיחה חופשית.")

            return content

        except Exception as exc:
            print(f"[GeneralChat Error] {type(exc).__name__}: {exc}")

            err = str(exc).lower()

            if "429" in err or "rate" in err or "quota" in err:
                raise RuntimeError("שגיאת מגבלת קצב או מכסה מול Gemini.") from exc

            if "api key" in err or "permission" in err or "unauthorized" in err:
                raise RuntimeError("שגיאת אימות מול Gemini. בדקי את ה-API key.") from exc

            if "network" in err or "connection" in err or "timeout" in err:
                raise RuntimeError("שגיאת רשת בגישה ל-Gemini.") from exc

            raise RuntimeError(f"שגיאה בשיחה חופשית מול Gemini: {exc}") from exc

    @staticmethod
    def _looks_like_router_request(messages: List[Dict[str, str]]) -> bool:
        for msg in messages:
            if (msg.get("role") or "").strip().lower() == "system":
                content = (msg.get("content") or "").lower()
                if "routing engine" in content and "return only valid json" in content:
                    return True
        return False

    @staticmethod
    def _extract_text(response) -> str:
        try:
            text = getattr(response, "text", None)
            if text:
                return text
        except Exception:
            pass

        candidates = getattr(response, "candidates", None) or []
        for candidate in candidates:
            content = getattr(candidate, "content", None)
            parts = getattr(content, "parts", None) if content else None
            if parts:
                collected = []
                for part in parts:
                    part_text = getattr(part, "text", None)
                    if part_text:
                        collected.append(part_text)
                if collected:
                    return "\n".join(collected)
        return ""

    @staticmethod
    def _convert_messages_for_gemini(messages: List[Dict[str, str]]):
        system_messages: List[str] = []
        converted: List[Dict[str, List[str]]] = []

        for msg in messages:
            role = (msg.get("role") or "").strip().lower()
            content = str(msg.get("content", ""))
            if not content:
                continue
            if role == "system":
                system_messages.append(content)
                continue
            if role == "assistant":
                converted.append({"role": "model", "parts": [content]})
            else:
                converted.append({"role": "user", "parts": [content]})

        system_instruction = "\n\n".join(system_messages).strip()

        if not converted:
            fallback_text = system_instruction or "ענה בעברית באופן תמציתי."
            converted = [{"role": "user", "parts": [fallback_text]}]
            system_instruction = ""

        has_user_message = any(item.get("role") == "user" for item in converted)
        if system_instruction and not has_user_message:
            converted.insert(0, {"role": "user", "parts": [system_instruction]})
            system_instruction = ""

        return system_instruction, converted
