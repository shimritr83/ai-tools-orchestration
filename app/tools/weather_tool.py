from typing import Dict

import requests


class WeatherTool:
    WEATHER_CODE_MAP = {
        0: "בהיר",
        1: "בעיקר בהיר",
        2: "מעונן חלקית",
        3: "מעונן",
        45: "ערפל",
        48: "ערפל קפוא",
        51: "טפטוף קל",
        53: "טפטוף",
        55: "טפטוף כבד",
        61: "גשם קל",
        63: "גשם",
        65: "גשם חזק",
        71: "שלג קל",
        73: "שלג",
        75: "שלג כבד",
        80: "ממטרים קלים",
        81: "ממטרים",
        82: "ממטרים חזקים",
        95: "סופת רעמים",
    }

    def get_weather(self, city: str) -> Dict:
        if not city:
            return {"ok": False, "error": "שם עיר לא תקין."}

        try:
            geo_response = requests.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": city, "count": 1, "language": "en", "format": "json"},
                timeout=20,
            )
            if geo_response.status_code != 200:
                return {"ok": False, "error": "שירות מיקום מזג האוויר אינו זמין כרגע."}

            geo_data = geo_response.json()
            place = (geo_data.get("results") or [None])[0]
            if not place:
                return {"ok": False, "error": f'לא נמצאה עיר בשם "{city}".'}

            weather_response = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": place["latitude"],
                    "longitude": place["longitude"],
                    "current": "temperature_2m,weather_code",
                    "timezone": "auto",
                },
                timeout=20,
            )
            if weather_response.status_code != 200:
                return {"ok": False, "error": "שירות מזג האוויר אינו זמין כרגע."}

            weather_data = weather_response.json().get("current", {})
            temperature = weather_data.get("temperature_2m")
            weather_code = weather_data.get("weather_code")
            if temperature is None or weather_code is None:
                return {"ok": False, "error": "נתוני מזג האוויר חסרים או לא תקינים."}

            city_name = place.get("name", city)
            description = self.WEATHER_CODE_MAP.get(weather_code, "מצב מזג אוויר לא ידוע")
            message = f"ב{city_name} כרגע {temperature} מעלות, {description}."
            return {
                "ok": True,
                "city": city_name,
                "temperature": temperature,
                "weather_description": description,
                "message": message,
            }
        except requests.RequestException:
            return {"ok": False, "error": "אירעה שגיאה בגישה ל-API של מזג האוויר."}
