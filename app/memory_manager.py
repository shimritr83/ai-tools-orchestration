import json
from pathlib import Path
from typing import Dict, List


class MemoryManager:
    _INTERNAL_LEAK_MARKERS = ("Fallback Router", "Router returned invalid JSON")

    def __init__(self, history_file: Path) -> None:
        self.history_file = history_file

    @classmethod
    def _scrub_internal_router_leaks(cls, history: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """Remove legacy assistant lines that echoed router failures (they poison Gemini context)."""
        out: List[Dict[str, str]] = []
        for msg in history:
            if not isinstance(msg, dict):
                continue
            row = dict(msg)
            if row.get("role") == "assistant":
                content = row.get("content") or ""
                if any(m in content for m in cls._INTERNAL_LEAK_MARKERS):
                    row["content"] = "הודעת עוזר קודמת הושמטה (הכילה שגיאת מערכת ישנה)."
            out.append(row)
        return out

    def load_history(self) -> List[Dict[str, str]]:
        if not self.history_file.exists():
            return []
        try:
            content = self.history_file.read_text(encoding="utf-8")
            parsed = json.loads(content)
            if not isinstance(parsed, list):
                print("אזהרה: קובץ history.json בפורמט לא תקין. מתחילים עם היסטוריה ריקה.")
                return []
            print("[Memory] history.json loaded")
            print("ברוך שובך! נטענה היסטוריית השיחה הקודמת.")
            return self._scrub_internal_router_leaks(parsed)
        except json.JSONDecodeError:
            print("אזהרה: קובץ history.json פגום או לא ניתן לפרסור. מתחילים עם היסטוריה ריקה.")
            return []
        except OSError:
            print("אזהרה: לא ניתן לקרוא את history.json. מתחילים עם היסטוריה ריקה.")
            return []

    def save_history(self, history: List[Dict[str, str]]) -> None:
        self.history_file.write_text(
            json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("[Memory] history.json saved")

    def reset_history(self) -> None:
        if self.history_file.exists():
            self.history_file.unlink()
        print("[Memory] history.json reset")
