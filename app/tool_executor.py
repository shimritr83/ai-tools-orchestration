import re
from typing import Dict, List, Tuple

from app.models import RouterPlan, ToolResult
from app.tools.exchange_rate_tool import ExchangeRateTool
from app.tools.math_tool import MathTool
from app.tools.weather_tool import WeatherTool


class ToolExecutor:
    def __init__(self) -> None:
        self.weather_tool = WeatherTool()
        self.exchange_tool = ExchangeRateTool()
        self.math_tool = MathTool()

    def execute_tool_calls(self, user_input: str, plan: RouterPlan) -> Tuple[List[ToolResult], Dict]:
        tool_results: List[ToolResult] = []
        deterministic_result: Dict = {}

        for call in plan.tool_calls:
            if call.tool == "getWeather":
                city = str(call.parameters.get("city", "")).strip()
                print(f"[Tool] Calling getWeather(city='{city}')")
                result = self.weather_tool.get_weather(city)
                if result.get("ok"):
                    print(
                        f"[Tool Result] {result.get('city')}: {result.get('temperature')}°C ({result.get('weather_description')})"
                    )
                else:
                    print(f"[Tool Result] Error: {result.get('error', '')}")
                tool_results.append(ToolResult(ok=result.get("ok", False), tool="getWeather", data=result, error=result.get("error", "")))
            elif call.tool == "getExchangeRate":
                code = str(call.parameters.get("currencyCode", "")).strip()
                print(f"[Tool] Calling getExchangeRate(currency_code='{code}')")
                result = self.exchange_tool.get_exchange_rate(code)
                if result.get("ok"):
                    print(f"[Tool Result] {result.get('currency_code')} to ILS: {result.get('ils_rate')}")
                else:
                    print(f"[Tool Result] Error: {result.get('error', '')}")
                tool_results.append(ToolResult(ok=result.get("ok", False), tool="getExchangeRate", data=result, error=result.get("error", "")))
            elif call.tool == "calculateMath":
                expression_raw = str(call.parameters.get("expression", "")).strip()
                expression = self._normalize_hebrew_math_expression(expression_raw)
                print(f"[Tool] Calling calculateMath(expression='{expression}')")
                result = self.math_tool.calculate(expression)
                if result.get("ok"):
                    print(f"[Tool Result] {result.get('result')}")
                else:
                    print(f"[Tool Result] Error: {result.get('error', '')}")
                tool_results.append(ToolResult(ok=result.get("ok", False), tool="calculateMath", data=result, error=result.get("error", "")))
            else:
                tool_results.append(ToolResult(ok=False, tool=call.tool, data={}, error=f"כלי לא נתמך: {call.tool}"))

        if plan.intent == "multi_tool":
            print("[Complex Query] Decomposing question into sub-tasks")
            deterministic_result = self._handle_complex_query(user_input, tool_results)

        return tool_results, deterministic_result

    def _handle_complex_query(self, user_input: str, tool_results: List[ToolResult]) -> Dict:
        fx_ok = [r for r in tool_results if r.ok and r.tool == "getExchangeRate"]
        if len(fx_ok) >= 2:
            codes = {str(r.data.get("currency_code", "")).upper() for r in fx_ok}
            if "USD" in codes:
                target = next((c for c in codes if c and c != "USD"), None)
                if target in ("EUR", "GBP"):
                    return self._compute_usd_to_foreign_via_ils(user_input, tool_results, target)

        weather_ok = [r for r in tool_results if r.ok and r.tool == "getWeather"]
        if len(weather_ok) >= 2:
            return self._compute_weather_ratio(user_input, tool_results)

        return {"ok": False, "error": "לא זוהה חישוב מורכב נתמך עבור הבקשה."}

    @staticmethod
    def _normalize_hebrew_math_expression(text: str) -> str:
        expr = (text or "").strip()
        if not expr:
            return expr
        # Normalize common Hebrew math words to operators
        expr = re.sub(r"\bועוד\b", "+", expr)
        expr = re.sub(r"\bפלוס\b", "+", expr)
        expr = re.sub(r"\bפחות\b", "-", expr)
        expr = re.sub(r"\bמינוס\b", "-", expr)
        expr = re.sub(r"\bכפול\b", "*", expr)
        expr = re.sub(r"\bפי\b", "*", expr)
        expr = re.sub(r"\bחלקי\b", "/", expr)
        expr = re.sub(r"\bלחלק\s+ל\b", "/", expr)
        # Keep only safe characters for MathTool
        expr = re.sub(r"[^0-9\.\+\-\*\/%\(\)\s]", " ", expr)
        expr = re.sub(r"\s+", " ", expr).strip()
        return expr

    @staticmethod
    def _get_tool_data(tool_results: List[ToolResult], tool: str, key: str, value: str):
        for item in tool_results:
            if item.ok and item.tool == tool and item.data.get(key) == value:
                return item.data
        return None

    def _compute_usd_to_foreign_via_ils(
        self, user_input: str, tool_results: List[ToolResult], target: str
    ) -> Dict:
        amount_match = re.search(r"(\d+(?:\.\d+)?)", user_input)
        amount = float(amount_match.group(1)) if amount_match else 100.0
        usd_data = self._get_tool_data(tool_results, "getExchangeRate", "currency_code", "USD")
        tgt_data = self._get_tool_data(tool_results, "getExchangeRate", "currency_code", target)
        if not usd_data or not tgt_data:
            return {"ok": False, "error": f"חסרים שערים נדרשים (USD/{target}) לחישוב מורכב."}
        usd_rate = usd_data["ils_rate"]
        tgt_rate = tgt_data["ils_rate"]
        if abs(tgt_rate) < 1e-12:
            return {"ok": False, "error": f"לא ניתן לחלק בשער {target} שהוא אפס או קרוב לאפס."}
        print(f"[Complex Query] Calculation: {amount} * USD_ILS_RATE / {target}_ILS_RATE")
        print("[Complex Query] Calculation: amount_in_ils = amount * USD_ILS_RATE")
        amount_in_ils = amount * usd_rate
        print(f"[Complex Query] Calculation: amount_in_{target.lower()} = amount_in_ils / {target}_ILS_RATE")
        amount_target = amount_in_ils / tgt_rate
        print(f"[Complex Query] Result: {amount_target:.4f} {target}")
        return {
            "ok": True,
            "type": "usd_cross_via_ils",
            "target_currency": target,
            "amount_usd": amount,
            "usd_ils_rate": usd_rate,
            "target_ils_rate": tgt_rate,
            "amount_in_ils": amount_in_ils,
            "amount_in_target": amount_target,
        }

    @staticmethod
    def _pick_weather_by_city_fragment(weather_rows: List[Dict], fragment: str) -> Dict | None:
        frag = fragment.lower()
        for row in weather_rows:
            name = str(row.get("city", "")).lower()
            if frag in name:
                return row
        return None

    def _compute_weather_ratio(self, user_input: str, tool_results: List[ToolResult]) -> Dict:
        weather_data = [item.data for item in tool_results if item.ok and item.tool == "getWeather"]
        if len(weather_data) < 2:
            return {"ok": False, "error": "חסרים נתוני מזג אוויר לחישוב יחס."}

        dubai = self._pick_weather_by_city_fragment(weather_data, "dubai")
        stockholm = self._pick_weather_by_city_fragment(weather_data, "stockholm")

        if dubai and stockholm:
            td = float(dubai["temperature"])
            ts = float(stockholm["temperature"])
            print("[Complex Query] Calculation: DUBAI_TEMPERATURE / STOCKHOLM_TEMPERATURE")
            if abs(ts) < 0.1:
                return {
                    "ok": False,
                    "error": (
                        "הטמפרטורה בשטוקהולם קרובה לאפס, ולכן לא ניתן לחשב בבטחה את היחס בין החום בדובאי לשטוקהולם."
                    ),
                }
            ratio = td / ts
            print(f"[Complex Query] Result: {ratio:.4f}")
            return {
                "ok": True,
                "type": "weather_ratio",
                "city_a": dubai["city"],
                "city_b": stockholm["city"],
                "temperature_a": td,
                "temperature_b": ts,
                "ratio": ratio,
            }

        first, second = weather_data[0], weather_data[1]
        t1 = float(first["temperature"])
        t2 = float(second["temperature"])
        c1 = str(first.get("city", "a")).replace(" ", "_")
        c2 = str(second.get("city", "b")).replace(" ", "_")
        print(f"[Complex Query] Calculation: {c1}_temperature / {c2}_temperature")
        if abs(t2) < 0.1:
            return {
                "ok": False,
                "error": "אחת הערים מדווחת עם טמפרטורה קרובה לאפס, ולכן לא ניתן לחשב יחס בטוח.",
            }
        ratio = t1 / t2
        print(f"[Complex Query] Result: {ratio:.4f}")
        return {
            "ok": True,
            "type": "weather_ratio",
            "city_a": first["city"],
            "city_b": second["city"],
            "temperature_a": t1,
            "temperature_b": t2,
            "ratio": ratio,
        }
