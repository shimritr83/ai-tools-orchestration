from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class ToolCall:
    tool: str
    parameters: Dict[str, Any]


@dataclass
class RouterPlan:
    intent: str
    tool_calls: List[ToolCall] = field(default_factory=list)
    requires_calculation: bool = False
    calculation_description: str = ""
    sub_tasks: List[str] = field(default_factory=list)
    final_answer_needed: bool = True
    router_error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "intent": self.intent,
            "tool_calls": [
                {"tool": call.tool, "parameters": call.parameters} for call in self.tool_calls
            ],
            "requires_calculation": self.requires_calculation,
            "calculation_description": self.calculation_description,
            "sub_tasks": self.sub_tasks,
            "final_answer_needed": self.final_answer_needed,
            "router_error": self.router_error,
        }


@dataclass
class ToolResult:
    ok: bool
    tool: str
    data: Dict[str, Any] = field(default_factory=dict)
    error: str = ""

