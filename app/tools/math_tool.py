import ast
from typing import Union


Number = Union[int, float]


class MathTool:
    def calculate(self, expression: str):
        cleaned = (expression or "").strip()
        if not cleaned:
            return {"ok": False, "error": "ביטוי מתמטי ריק."}
        if not self._is_supported_characters(cleaned):
            return {"ok": False, "error": "הביטוי מכיל תווים לא נתמכים."}

        try:
            tree = ast.parse(cleaned, mode="eval")
            result = self._eval_node(tree.body)
            pretty = int(result) if float(result).is_integer() else round(float(result), 8)
            return {
                "ok": True,
                "expression": expression,
                "result": pretty,
                "message": f"תוצאת החישוב ({expression}) היא {pretty}.",
            }
        except ZeroDivisionError:
            return {"ok": False, "error": "לא ניתן לחלק באפס."}
        except Exception:
            return {"ok": False, "error": "ביטוי מתמטי לא תקין."}

    @staticmethod
    def _is_supported_characters(text: str) -> bool:
        allowed = set("0123456789.+-*/%() ")
        return all(ch in allowed for ch in text)

    def _eval_node(self, node) -> Number:
        if isinstance(node, ast.BinOp):
            left = self._eval_node(node.left)
            right = self._eval_node(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if abs(right) < 1e-12:
                    raise ZeroDivisionError
                return left / right
            if isinstance(node.op, ast.Mod):
                if abs(right) < 1e-12:
                    raise ZeroDivisionError
                return left % right
            raise ValueError("operator not allowed")

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            val = self._eval_node(node.operand)
            return val if isinstance(node.op, ast.UAdd) else -val

        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value

        raise ValueError("node not allowed")
