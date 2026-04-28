from pathlib import Path
from typing import Dict, List

from app.config import Config
from app.llm_client import LLMClient
from app.memory_manager import MemoryManager
from app.models import RouterPlan
from app.router import Router
from app.tool_executor import ToolExecutor
from app.tools.general_chat_tool import GeneralChatTool


class ChatApp:
    def __init__(self) -> None:
        self.base_dir = Path(__file__).resolve().parent.parent
        self.config = Config.load()
        self.memory_manager = MemoryManager(self.base_dir / "history.json")
        self.history: List[Dict[str, str]] = []

        self.llm_client = None
        self.router = None
        self.tool_executor = ToolExecutor()
        self.general_chat_tool = None

    def run(self) -> None:
        try:
            self.config.validate()
        except ValueError as exc:
            print(str(exc))
            return

        self.llm_client = LLMClient(self.config)
        self.router = Router(self.llm_client)
        self.general_chat_tool = GeneralChatTool(self.llm_client)
        self.history = self.memory_manager.load_history()

        print("מערכת הצ'אט הופעלה. כתוב שאלה, או /reset, או /exit.")

        exited_normally = False
        try:
            while True:
                user_input = input("אתה: ").strip()
                if not user_input:
                    continue

                if user_input == "/reset":
                    self.history = []
                    self.memory_manager.reset_history()
                    print("היסטוריית השיחה נמחקה. מתחילים שיחה חדשה.")
                    continue

                if user_input == "/exit":
                    self.memory_manager.save_history(self.history)
                    print("להתראות! ההיסטוריה נשמרה והמערכת נסגרה.")
                    exited_normally = True
                    break

                assistant_answer = self._handle_turn(user_input)
                print(f"עוזר: {assistant_answer}")

                self.history.append({"role": "user", "content": user_input})
                self.history.append({"role": "assistant", "content": assistant_answer})
                self.memory_manager.save_history(self.history)
        finally:
            if not exited_normally:
                try:
                    self.memory_manager.save_history(self.history)
                except OSError:
                    pass

    @staticmethod
    def _fresh_general_chat_plan() -> RouterPlan:
        return RouterPlan(
            intent="general_chat",
            tool_calls=[],
            requires_calculation=False,
            calculation_description="",
            sub_tasks=[],
            final_answer_needed=True,
            router_error="",
        )

    @staticmethod
    def _history_safe_for_general_chat(history: List[Dict[str, str]]) -> List[Dict[str, str]]:
        return MemoryManager._scrub_internal_router_leaks(list(history))

    @staticmethod
    def _plan_needs_general_chat_coercion(plan: RouterPlan) -> bool:
        return bool((plan.router_error or "").strip())

    def _handle_turn(self, user_input: str) -> str:
        try:
            plan = self.router.route_user_input(self.history, user_input)
            if self._plan_needs_general_chat_coercion(plan):
                print(f"[Router] Internal (coercing to general_chat): {plan.router_error!r}")
                plan = self._fresh_general_chat_plan()

            if plan.intent == "general_chat":
                print("[GeneralChat] No tools required")
                print("[GeneralChat] Calling Gemini with conversation history")
                safe_history = self._history_safe_for_general_chat(self.history)
                try:
                    return self.general_chat_tool.chat(safe_history, user_input)
                except RuntimeError as exc:
                    print(f"[GeneralChat Error] {type(exc).__name__}: {exc}")
                    return str(exc)
                except Exception as exc:
                    print(f"[GeneralChat Error] {type(exc).__name__}: {exc}")
                    return "מצטער, אירעה שגיאה בשירות ה-LLM."

            if not plan.tool_calls:
                print("[GeneralChat] No tools required (empty tool_calls; treating as general_chat)")
                print("[GeneralChat] Calling Gemini with conversation history")
                safe_history = self._history_safe_for_general_chat(self.history)
                try:
                    return self.general_chat_tool.chat(safe_history, user_input)
                except RuntimeError as exc:
                    print(f"[GeneralChat Error] {type(exc).__name__}: {exc}")
                    return str(exc)
                except Exception as exc:
                    print(f"[GeneralChat Error] {type(exc).__name__}: {exc}")
                    return "מצטער, אירעה שגיאה בשירות ה-LLM."

            tool_results, deterministic_result = self.tool_executor.execute_tool_calls(user_input, plan)
            return self._build_final_answer(user_input, plan, tool_results, deterministic_result)
        except Exception as exc:
            return f"אירעה שגיאה בטיפול בבקשה: {exc}"

    def _build_final_answer(self, user_input, plan, tool_results, deterministic_result) -> str:
        try:
            tool_results_payload = [
                {
                    "ok": result.ok,
                    "tool": result.tool,
                    "data": result.data,
                    "error": result.error,
                }
                for result in tool_results
            ]
            messages = [
                {
                    "role": "system",
                    "content": (
                        "ענה בעברית בלבד. השתמש רק בתוצאות הכלים שסופקו. "
                        "אל תמציא נתוני מזג אוויר או שערי חליפין. "
                        "אם קיים deterministic_result, השתמש בו כמו שהוא ואל תחשב מחדש. "
                        "אם כלי נכשל, הסבר זאת בבירור בעברית."
                    ),
                },
                *self.history,
                {
                    "role": "user",
                    "content": (
                        f"שאלת משתמש: {user_input}\n\n"
                        f"תכנית ראוטר: {plan.to_dict()}\n\n"
                        f"תתי משימות: {plan.sub_tasks}\n\n"
                        f"תוצאות כלים: {tool_results_payload}\n\n"
                        f"תוצאה דטרמיניסטית: {deterministic_result}\n\n"
                        "אם זו שאלת המשך, השתמש בהיסטוריה כדי לענות טבעית. כתוב תשובה סופית בעברית."
                    ),
                },
            ]
            return self.llm_client.chat(messages=messages, temperature=0.2, response_json=False)
        except Exception:
            return self._fallback_answer(tool_results, deterministic_result)

    @staticmethod
    def _fallback_answer(tool_results, deterministic_result) -> str:
        errors = [result.error for result in tool_results if not result.ok and result.error]
        if deterministic_result and deterministic_result.get("ok"):
            if deterministic_result.get("type") == "usd_cross_via_ils":
                tgt = deterministic_result["target_currency"]
                label = "יורו" if tgt == "EUR" else ("פאונד" if tgt == "GBP" else tgt)
                return (
                    f"שער USD הוא {deterministic_result['usd_ils_rate']:.4f}, "
                    f"שער {tgt} הוא {deterministic_result['target_ils_rate']:.4f}. "
                    f"עבור {deterministic_result['amount_usd']:.2f} דולר אפשר לקנות כ-"
                    f"{deterministic_result['amount_in_target']:.4f} {label}."
                )
            if deterministic_result.get("type") == "weather_ratio":
                return (
                    f"הטמפרטורה ב-{deterministic_result['city_a']} היא {deterministic_result['temperature_a']}, "
                    f"וב-{deterministic_result['city_b']} היא {deterministic_result['temperature_b']}. "
                    f"היחס הוא פי {deterministic_result['ratio']:.4f}."
                )
        if deterministic_result and deterministic_result.get("error"):
            return deterministic_result["error"]
        if errors:
            return " | ".join(errors)
        success_messages = [result.data.get("message", "") for result in tool_results if result.ok]
        if success_messages:
            return " ".join(msg for msg in success_messages if msg)
        return "לא הצלחתי לבנות תשובה סופית כרגע."
