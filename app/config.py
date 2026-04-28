import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass
class Config:
    gemini_api_key: str
    gemini_model: str

    @classmethod
    def load(cls) -> "Config":
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        model = os.getenv("GEMINI_MODEL", "gemini-1.5-flash").strip()
        return cls(gemini_api_key=api_key, gemini_model=model)

    def validate(self) -> None:
        if not self.gemini_api_key:
            raise ValueError("חסר GEMINI_API_KEY בקובץ .env")
