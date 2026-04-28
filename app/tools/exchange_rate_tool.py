from typing import Dict

import requests


class ExchangeRateTool:
    def get_exchange_rate(self, currency_code: str) -> Dict:
        code = (currency_code or "").strip().upper()
        if len(code) != 3 or not code.isalpha():
            return {"ok": False, "error": "קוד מטבע לא תקין. יש להזין 3 אותיות כמו USD."}
        try:
            response = requests.get(
                "https://api.frankfurter.app/latest",
                params={"from": code, "to": "ILS"},
                timeout=20,
            )
            if response.status_code != 200:
                return {"ok": False, "error": "שירות שערי החליפין אינו זמין כרגע."}

            data = response.json()
            ils_rate = (data.get("rates") or {}).get("ILS")
            if ils_rate is None:
                return {"ok": False, "error": f"לא ניתן להמיר את המטבע {code} ל-ILS."}

            label = {
                "USD": "הדולר",
                "EUR": "היורו",
                "GBP": "הפאונד",
            }.get(code, code)
            message = f"שער {label} היציג הוא {float(ils_rate):.4f} ש״ח."
            return {
                "ok": True,
                "currency_code": code,
                "ils_rate": float(ils_rate),
                "message": message,
            }
        except requests.RequestException:
            return {"ok": False, "error": "אירעה שגיאה בגישה ל-API של שערי חליפין."}
