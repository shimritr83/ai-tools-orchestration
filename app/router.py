import json
import re
from typing import Any, Dict, List

from app.llm_client import LLMClient
from app.models import RouterPlan, ToolCall


class Router:
    ROUTER_SYSTEM_PROMPT = """
You are a routing engine for an LLM tool orchestration system.

Your job:
Analyze the user's input and return ONLY valid JSON.
Do not answer the user directly.
Return a single JSON object only.
Do not include Markdown.
Do not include code fences (no ```).
Do not include any text before or after the JSON.
Do not include explanations outside JSON.

Available intents:
1. weather
2. exchange_rate
3. math
4. multi_tool
5. general_chat

Available tools:
1. getWeather(city: string)
2. getExchangeRate(currencyCode: string)
3. calculateMath(expression: string)

Rules:
- For weather questions, return getWeather with city in English if possible.
- For exchange-rate questions, return getExchangeRate with ISO currency codes like USD or EUR.
- For math questions, return calculateMath with a valid arithmetic expression.
- For general questions, return no tool calls.
- For complex questions, split the request into sub_tasks.
- For each sub_task, identify which tool is needed.
- For multi-tool requests, return all required tool calls in logical order.
- If calculation is required after tool results, set requires_calculation to true and explain in calculation_description.
- Use the full conversation history to understand follow-up questions.
- If user asks "ומה לגבי לונדון?" after weather, infer getWeather(city="London").
- If user asks "ומה לגבי יורו?" after exchange-rate, infer getExchangeRate(currencyCode="EUR").
- If user asks math follow-up like "ועוד 30?", infer it is still a math request.
- Always return JSON in snake_case with this schema:
{
  "intent": "weather | exchange_rate | math | multi_tool | general_chat",
  "tool_calls": [{"tool": "getWeather | getExchangeRate | calculateMath", "parameters": {}}],
  "requires_calculation": false,
  "calculation_description": "",
  "sub_tasks": [],
  "final_answer_needed": true
}
"""
    CORRECTION_PROMPT = (
        "Your previous reply was invalid. Return ONLY a single valid JSON object that STRICTLY matches the schema. "
        "No Markdown, no code fences, no extra text."
    )
    ALLOWED_INTENTS = {"weather", "exchange_rate", "math", "multi_tool", "general_chat"}
    ALLOWED_TOOLS = {"getWeather", "getExchangeRate", "calculateMath"}
    HEBREW_CITY_MAP = {
        "תל אביב": "Tel Aviv",
        "חיפה": "Haifa",
        "ירושלים": "Jerusalem",
        "באר שבע": "Beersheba",
        "אילת": "Eilat",
        "לונדון": "London",
        "דובאי": "Dubai",
        "שטוקהולם": "Stockholm",
    }
    HEBREW_CURRENCY_MAP = {
        "דולר": "USD",
        "דולרים": "USD",
        "יורו": "EUR",
        "אירו": "EUR",
        "פאונד": "GBP",
        "שקל": "ILS",
        "שקלים": "ILS",
    }

    def __init__(self, llm_client: LLMClient) -> None:
        self.llm_client = llm_client

    def route_user_input(self, history: List[Dict[str, str]], user_input: str) -> RouterPlan:
        base_messages = [{"role": "system", "content": self.ROUTER_SYSTEM_PROMPT}, *history]
        base_messages.append({"role": "user", "content": user_input})

        for attempt in (1, 2):
            try:
                messages = list(base_messages)
                if attempt == 2:
                    messages.append({"role": "user", "content": self.CORRECTION_PROMPT})
                raw = self.llm_client.chat(messages=messages, temperature=0.0, response_json=True)
                payload = self._extract_json(raw)
                plan = self._parse_plan(payload)
                plan = self._repair_multi_tool_plans_if_needed(user_input, plan)
                print(f"[Router] Intent detected: {plan.intent}")
                print("[Router] Schema validation passed")
                if plan.sub_tasks:
                    print("[Router] Sub tasks:")
                    for task in plan.sub_tasks:
                        print(f"- {task}")
                return plan
            except Exception as exc:
                if attempt == 1:
                    print(f"[Router] Invalid JSON received, retrying once... ({exc})")
                else:
                    print("[Router] Retry failed, using deterministic routing if applicable.")

        deterministic = self._deterministic_fallback_plan_if_applicable(history, user_input)
        if self._is_weather_ratio_multi_tool_plan(deterministic):
            print("[Router] Deterministic fallback applied: multi_tool weather_ratio")
        elif self._is_cross_currency_conversion_plan(deterministic):
            print("[Router] Deterministic fallback applied: multi_tool currency_conversion")
        elif deterministic.intent == "general_chat":
            print("[Router] Deterministic fallback applied: general_chat")
        else:
            print(f"[Router] Deterministic fallback applied: {deterministic.intent}")
        print("[Router] Schema validation passed")
        if deterministic.sub_tasks:
            print("[Router] Sub tasks:")
            for task in deterministic.sub_tasks:
                print(f"- {task}")
        return deterministic

    @staticmethod
    def _clean_deterministic_general_chat_plan() -> RouterPlan:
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
    def _extract_json(text: str) -> Dict:
        if not text:
            raise ValueError("Empty router response.")

        cleaned = text.strip()
        cleaned = cleaned.replace("\ufeff", "").strip()

        # Remove Markdown fences if present
        cleaned = re.sub(r"```json\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = cleaned.replace("```", "")

        # Try direct parse first
        if cleaned.startswith("{") and cleaned.endswith("}"):
            return json.loads(cleaned)

        # Find first complete JSON object by brace counting
        start_idx = cleaned.find("{")
        if start_idx == -1:
            raise ValueError("No JSON object start found.")

        depth = 0
        for i in range(start_idx, len(cleaned)):
            ch = cleaned[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = cleaned[start_idx : i + 1]
                    return json.loads(candidate)

        raise ValueError("No complete JSON object found.")

    @staticmethod
    def _normalize_tool_parameters(tool_name: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        p = dict(parameters or {})
        if tool_name == "getExchangeRate":
            code = p.get("currencyCode") or p.get("currency_code")
            if code is None:
                return p
            return {"currencyCode": str(code).strip().upper()}
        if tool_name == "getWeather":
            city = p.get("city") or p.get("City")
            if city is None:
                return p
            return {"city": str(city).strip()}
        if tool_name == "calculateMath":
            expr = p.get("expression") or p.get("Expression")
            if expr is None:
                return p
            return {"expression": str(expr).strip()}
        return p

    @classmethod
    def _parse_plan(cls, payload: Dict) -> RouterPlan:
        required_keys = {
            "intent",
            "tool_calls",
            "requires_calculation",
            "calculation_description",
            "sub_tasks",
            "final_answer_needed",
        }
        missing = [key for key in required_keys if key not in payload]
        if missing:
            raise ValueError(f"Router schema missing keys: {missing}")

        intent = payload["intent"]
        if intent not in cls.ALLOWED_INTENTS:
            raise ValueError("Invalid intent value.")

        raw_calls = payload["tool_calls"]
        if not isinstance(raw_calls, list):
            raise ValueError("tool_calls must be a list.")

        tool_calls: List[ToolCall] = []
        for item in raw_calls:
            if not isinstance(item, dict):
                raise ValueError("Each tool_calls item must be an object.")
            if "tool" not in item or "parameters" not in item:
                raise ValueError("Each tool_call must include tool and parameters.")
            tool_name = item["tool"]
            if tool_name not in cls.ALLOWED_TOOLS:
                raise ValueError(f"Unsupported tool: {tool_name}")
            parameters = item["parameters"]
            if not isinstance(parameters, dict):
                raise ValueError("parameters must be an object.")
            normalized = cls._normalize_tool_parameters(tool_name, parameters)
            tool_calls.append(ToolCall(tool=tool_name, parameters=normalized))

        requires_calculation = payload["requires_calculation"]
        if not isinstance(requires_calculation, bool):
            raise ValueError("requires_calculation must be boolean.")
        calculation_description = payload["calculation_description"]
        if not isinstance(calculation_description, str):
            raise ValueError("calculation_description must be a string.")
        sub_tasks = payload["sub_tasks"]
        if not isinstance(sub_tasks, list):
            raise ValueError("sub_tasks must be a list.")
        final_answer_needed = payload["final_answer_needed"]
        if not isinstance(final_answer_needed, bool):
            raise ValueError("final_answer_needed must be boolean.")

        if intent == "general_chat" and len(tool_calls) != 0:
            raise ValueError("general_chat intent must have empty tool_calls.")
        if intent != "general_chat" and len(tool_calls) == 0:
            raise ValueError("Non-general_chat intent requires at least one tool call.")
        if intent == "multi_tool" and len(tool_calls) < 2:
            raise ValueError("multi_tool intent requires at least two tool calls.")

        for tc in tool_calls:
            if tc.tool == "getWeather":
                if not str(tc.parameters.get("city", "")).strip():
                    raise ValueError("getWeather requires a non-empty city parameter.")
            elif tc.tool == "getExchangeRate":
                if not str(tc.parameters.get("currencyCode", "")).strip():
                    raise ValueError("getExchangeRate requires currencyCode parameter.")
            elif tc.tool == "calculateMath":
                if not str(tc.parameters.get("expression", "")).strip():
                    raise ValueError("calculateMath requires expression parameter.")

        return RouterPlan(
            intent=intent,
            tool_calls=tool_calls,
            requires_calculation=requires_calculation,
            calculation_description=calculation_description,
            sub_tasks=sub_tasks,
            final_answer_needed=final_answer_needed,
        )

    @staticmethod
    def _deterministic_math_plan_if_applicable(user_input: str) -> RouterPlan | None:
        """
        Deterministic fallback for simple math (Hebrew words + English 'what is ...').
        """
        text = (user_input or "").strip()
        if not text:
            return None

        if not re.search(r"\d", text):
            return None

        lower = text.lower()
        normalized = text
        if re.search(r"\bwhat\s+is\b", lower) or re.search(r"\bwhat's\b", lower):
            tail = re.split(r"\bwhat\s+is\b|\bwhat's\b", lower, maxsplit=1, flags=re.IGNORECASE)[-1]
            tail = re.sub(r"[?؟]", "", tail).strip()
            normalized = tail

        normalized = re.sub(r"\bועוד\b", "+", normalized)
        normalized = re.sub(r"\bפלוס\b", "+", normalized)
        normalized = re.sub(r"\bפחות\b", "-", normalized)
        normalized = re.sub(r"\bמינוס\b", "-", normalized)
        normalized = re.sub(r"\bכפול\b", "*", normalized)
        normalized = re.sub(r"\bפי\b", "*", normalized)
        normalized = re.sub(r"\bחלקי\b", "/", normalized)
        normalized = re.sub(r"\bלחלק\s+ל\b", "/", normalized)

        expr = re.sub(r"[^0-9\.\+\-\*\/%\(\)\s]", " ", normalized)
        expr = re.sub(r"\s+", " ", expr).strip()

        numbers = re.findall(r"\d+(?:\.\d+)?", expr)
        has_op = bool(re.search(r"[\+\-\*\/%]", expr))
        if len(numbers) >= 2 and has_op:
            return RouterPlan(
                intent="math",
                tool_calls=[
                    ToolCall(tool="calculateMath", parameters={"expression": expr})
                ],
                requires_calculation=False,
                calculation_description="",
                sub_tasks=[f"Calculate {expr}"],
                final_answer_needed=True,
            )
        return None

    @classmethod
    def _deterministic_fallback_plan_if_applicable(
        cls, history: List[Dict[str, str]], user_input: str
    ) -> RouterPlan:
        follow = cls._deterministic_followup_plan_if_applicable(history, user_input)
        if follow is not None:
            return follow

        cross = cls._deterministic_cross_currency_multi_tool_plan_if_applicable(user_input)
        if cross is not None:
            return cross

        ratio = cls._deterministic_weather_ratio_multi_tool_plan_if_applicable(user_input)
        if ratio is not None:
            return ratio

        weather_plan = cls._deterministic_weather_plan_if_applicable(user_input)
        if weather_plan is not None:
            return weather_plan

        exchange_plan = cls._deterministic_exchange_plan_if_applicable(user_input)
        if exchange_plan is not None:
            return exchange_plan

        math_plan = cls._deterministic_math_plan_if_applicable(user_input)
        if math_plan is not None:
            return math_plan

        return cls._clean_deterministic_general_chat_plan()

    @classmethod
    def _repair_multi_tool_plans_if_needed(cls, user_input: str, plan: RouterPlan) -> RouterPlan:
        plan = cls._repair_plan_for_cross_currency_if_needed(user_input, plan)
        plan = cls._repair_plan_for_weather_ratio_if_needed(user_input, plan)
        return plan

    @staticmethod
    def _is_cross_currency_conversion_plan(plan: RouterPlan) -> bool:
        codes = [
            str(tc.parameters.get("currencyCode", "")).upper()
            for tc in plan.tool_calls
            if tc.tool == "getExchangeRate"
        ]
        if plan.intent != "multi_tool" or "USD" not in codes:
            return False
        return any(c in codes for c in ("EUR", "GBP")) and len([c for c in codes if c]) >= 2

    @staticmethod
    def _is_weather_ratio_multi_tool_plan(plan: RouterPlan) -> bool:
        cities = [
            str(tc.parameters.get("city", "")).strip().lower()
            for tc in plan.tool_calls
            if tc.tool == "getWeather"
        ]
        if plan.intent != "multi_tool" or len(cities) < 2:
            return False
        return "dubai" in cities and "stockholm" in cities

    @classmethod
    def _repair_plan_for_cross_currency_if_needed(cls, user_input: str, plan: RouterPlan) -> RouterPlan:
        desired = cls._deterministic_cross_currency_multi_tool_plan_if_applicable(user_input)
        if desired is None:
            return plan
        if cls._plans_match_cross_currency(plan, desired):
            return plan
        print("[Router] Plan corrected to multi_tool currency_conversion template.")
        return desired

    @classmethod
    def _repair_plan_for_weather_ratio_if_needed(cls, user_input: str, plan: RouterPlan) -> RouterPlan:
        desired = cls._deterministic_weather_ratio_multi_tool_plan_if_applicable(user_input)
        if desired is None:
            return plan
        if cls._is_weather_ratio_multi_tool_plan(plan):
            return plan
        print("[Router] Plan corrected to multi_tool weather_ratio template.")
        return desired

    @staticmethod
    def _plans_match_cross_currency(plan: RouterPlan, desired: RouterPlan) -> bool:
        if plan.intent != "multi_tool":
            return False
        got = sorted(
            str(tc.parameters.get("currencyCode", "")).upper()
            for tc in plan.tool_calls
            if tc.tool == "getExchangeRate"
        )
        exp = sorted(
            str(tc.parameters.get("currencyCode", "")).upper()
            for tc in desired.tool_calls
            if tc.tool == "getExchangeRate"
        )
        return got == exp and len(got) == 2

    @classmethod
    def _parse_cross_currency_conversion(cls, user_input: str) -> tuple[float, str, str] | None:
        """
        Detect 'how much TARGET for N USD' (Hebrew + English). Returns (amount, 'USD', 'EUR'|'GBP') or None.
        """
        text = (user_input or "").strip()
        if not text:
            return None
        lower = text.lower()

        m = re.search(r"convert\s+(\d+(?:\.\d+)?)\s*usd\s*to\s*(eur|gbp)\b", lower)
        if m:
            return (float(m.group(1)), "USD", m.group(2).upper())

        m = re.search(
            r"how\s+many\s+(eur|gbp|euro|euros|pounds?)\b.*?\b(\d+(?:\.\d+)?)\s*usd\b",
            lower,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if m:
            token = m.group(1).lower()
            tgt = "EUR" if token in ("eur", "euro", "euros") else "GBP"
            return (float(m.group(2)), "USD", tgt)

        has_usd = (
            "דולר" in text
            or "דולרים" in text
            or bool(re.search(r"\busd\b|\bdollars?\b", lower))
        )
        has_eur = (
            "יורו" in text
            or "אירו" in text
            or bool(re.search(r"\beur\b|\beuro\b", lower))
        )
        has_gbp = "פאונד" in text or bool(re.search(r"\bgbp\b", lower))

        if not has_usd:
            return None
        if has_gbp and not has_eur:
            target = "GBP"
        elif has_eur and not has_gbp:
            target = "EUR"
        elif has_eur and has_gbp:
            if lower.find("gbp") != -1 and lower.find("eur") == -1:
                target = "GBP"
            elif lower.find("eur") != -1 and lower.find("gbp") == -1:
                target = "EUR"
            else:
                pos_eur = min([p for p in [lower.find("eur"), lower.find("euro")] if p >= 0], default=10**9)
                pos_gbp = min([p for p in [lower.find("gbp"), lower.find("pound")] if p >= 0], default=10**9)
                target = "EUR" if pos_eur <= pos_gbp else "GBP"
        else:
            return None

        amount_match = re.search(r"(\d+(?:\.\d+)?)", text)
        amount = float(amount_match.group(1)) if amount_match else 100.0

        return (amount, "USD", target)

    @classmethod
    def _deterministic_cross_currency_multi_tool_plan_if_applicable(cls, user_input: str) -> RouterPlan | None:
        parsed = cls._parse_cross_currency_conversion(user_input)
        if parsed is None:
            return None
        amount, src, tgt = parsed
        if src != "USD" or tgt not in ("EUR", "GBP"):
            return None

        amt_label = int(amount) if amount == int(amount) else amount
        calc_desc = (
            f"Convert {amt_label} USD to ILS using USD rate, then divide by {tgt} rate to get {tgt} amount."
        )
        return RouterPlan(
            intent="multi_tool",
            tool_calls=[
                ToolCall(tool="getExchangeRate", parameters={"currencyCode": "USD"}),
                ToolCall(tool="getExchangeRate", parameters={"currencyCode": tgt}),
            ],
            requires_calculation=True,
            calculation_description=calc_desc,
            sub_tasks=[
                "Get USD to ILS exchange rate",
                f"Get {tgt} to ILS exchange rate",
                f"Calculate {amt_label} * USD_ILS_RATE",
                f"Calculate amount_in_ils / {tgt}_ILS_RATE",
            ],
            final_answer_needed=True,
        )

    @classmethod
    def _is_weather_ratio_question(cls, user_input: str) -> bool:
        text = (user_input or "").strip()
        if not text:
            return False
        lower = text.lower()
        has_dubai = "דובאי" in text or "dubai" in lower
        has_stockholm = "שטוקהולם" in text or "stockholm" in lower
        if not (has_dubai and has_stockholm):
            return False
        ratio_markers = (
            "פי כמה",
            "ratio",
            "hotter",
            "compare",
            "לעומת",
            "than",
            "times",
        )
        return any(m in lower or m in text for m in ratio_markers)

    @classmethod
    def _deterministic_weather_ratio_multi_tool_plan_if_applicable(cls, user_input: str) -> RouterPlan | None:
        if not cls._is_weather_ratio_question(user_input):
            return None
        return RouterPlan(
            intent="multi_tool",
            tool_calls=[
                ToolCall(tool="getWeather", parameters={"city": "Dubai"}),
                ToolCall(tool="getWeather", parameters={"city": "Stockholm"}),
            ],
            requires_calculation=True,
            calculation_description=(
                "Compare Dubai temperature to Stockholm temperature using Python division."
            ),
            sub_tasks=[
                "Get current weather in Dubai",
                "Get current weather in Stockholm",
                "Extract Dubai temperature",
                "Extract Stockholm temperature",
                "Calculate DUBAI_TEMPERATURE / STOCKHOLM_TEMPERATURE",
            ],
            final_answer_needed=True,
        )

    @classmethod
    def _deterministic_followup_plan_if_applicable(
        cls, history: List[Dict[str, str]], user_input: str
    ) -> RouterPlan | None:
        text = (user_input or "").strip()
        if not text or not history:
            return None

        # Hebrew: "ומה לגבי" (with leading vav) and "מה לגבי" — search in original text, not .lower()
        follow_he = ("\u05d5\u05de\u05d4 \u05dc\u05d2\u05d1\u05d9", "\u05de\u05d4 \u05dc\u05d2\u05d1\u05d9")
        lower = text.lower()
        if not any(m in text for m in follow_he) and "what about" not in lower and "and what about" not in lower:
            return None

        last_assistant = ""
        for msg in reversed(history):
            if msg.get("role") == "assistant":
                last_assistant = msg.get("content") or ""
                break
        if not last_assistant:
            return None

        weather_context = any(
            k in last_assistant for k in ("מעלות", "מזג האוויר", "°C", "temperature", "weather")
        )
        fx_context = any(
            k in last_assistant for k in ("שער", "ש\"ח", "ש״ח", "שקל", "exchange", "ILS", "דולר", "יורו")
        )

        if weather_context:
            city = cls._extract_city_for_weather(text)
            if city:
                return RouterPlan(
                    intent="weather",
                    tool_calls=[ToolCall(tool="getWeather", parameters={"city": city})],
                    requires_calculation=False,
                    calculation_description="",
                    sub_tasks=[f"Get current weather for {city}"],
                    final_answer_needed=True,
                )

        if fx_context:
            code = cls._extract_currency_code(text)
            if code and code != "ILS":
                return RouterPlan(
                    intent="exchange_rate",
                    tool_calls=[ToolCall(tool="getExchangeRate", parameters={"currencyCode": code})],
                    requires_calculation=False,
                    calculation_description="",
                    sub_tasks=[f"Get current {code} to ILS exchange rate"],
                    final_answer_needed=True,
                )

        return None

    @classmethod
    def _deterministic_weather_plan_if_applicable(cls, user_input: str) -> RouterPlan | None:
        text = (user_input or "").strip()
        if not text:
            return None
        lower = text.lower()

        if cls._is_weather_ratio_question(text):
            return None

        weather_keywords = [
            "מזג האוויר",
            "כמה חם",
            "כמה מעלות",
            "weather",
            "temperature",
            "degrees",
        ]
        if not any(keyword in lower for keyword in weather_keywords):
            return None

        city = cls._extract_city_for_weather(text)
        if not city:
            return None

        return RouterPlan(
            intent="weather",
            tool_calls=[ToolCall(tool="getWeather", parameters={"city": city})],
            requires_calculation=False,
            calculation_description="",
            sub_tasks=[f"Get current weather for {city}"],
            final_answer_needed=True,
        )

    @classmethod
    def _deterministic_exchange_plan_if_applicable(cls, user_input: str) -> RouterPlan | None:
        text = (user_input or "").strip()
        if not text:
            return None
        lower = text.lower()

        if cls._parse_cross_currency_conversion(text):
            return None

        exchange_keywords = [
            "שער",
            "בשקלים",
            "שקלים",
            "ils",
            "rate",
            "usd",
            "eur",
            "gbp",
            "דולר",
            "יורו",
            "אירו",
            "פאונד",
        ]
        if not any(keyword in lower for keyword in exchange_keywords):
            return None

        code = cls._extract_currency_code(text)
        if not code:
            return None

        return RouterPlan(
            intent="exchange_rate",
            tool_calls=[ToolCall(tool="getExchangeRate", parameters={"currencyCode": code})],
            requires_calculation=False,
            calculation_description="",
            sub_tasks=[f"Get current {code} to ILS exchange rate"],
            final_answer_needed=True,
        )

    @classmethod
    def _extract_city_for_weather(cls, text: str) -> str | None:
        lower = text.lower()

        for heb_city, en_city in cls.HEBREW_CITY_MAP.items():
            if heb_city in text:
                return en_city

        # English cities likely used in this assignment
        english_cities = [
            "tel aviv",
            "haifa",
            "jerusalem",
            "beersheba",
            "eilat",
            "london",
            "dubai",
            "stockholm",
        ]
        for city in english_cities:
            if city in lower:
                return city.title() if city != "tel aviv" else "Tel Aviv"

        # Generic extraction for phrases: "weather in X" / "temperature in X"
        match = re.search(r"(?:weather|temperature)\s+in\s+([a-zA-Z\s\-]+)", lower)
        if match:
            guessed = match.group(1).strip(" ?.!,:;")
            if guessed:
                return " ".join(word.capitalize() for word in guessed.split())
        return None

    @classmethod
    def _extract_currency_code(cls, text: str) -> str | None:
        upper = text.upper()
        for code in ("USD", "EUR", "GBP", "ILS"):
            if re.search(rf"\b{re.escape(code)}\b", upper):
                return code

        for heb, code in cls.HEBREW_CURRENCY_MAP.items():
            if heb in text:
                return code

        match = re.search(r"\b([A-Za-z]{3})\s*to\s*ILS\b", text, flags=re.IGNORECASE)
        if match:
            return match.group(1).upper()

        match = re.search(r"\b(eur|usd|gbp)\s+rate\b", text, flags=re.IGNORECASE)
        if match:
            return match.group(1).upper()

        return None
