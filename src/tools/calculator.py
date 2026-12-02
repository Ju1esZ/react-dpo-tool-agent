import ast
import math
import operator
import re

from .registry import ToolRuntimeError


BINARY = {ast.Add: operator.add, ast.Sub: operator.sub,
          ast.Mult: operator.mul, ast.Div: operator.truediv}
UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def calculate(expression: str) -> int | float:
    if len(expression) > 512:
        raise ToolRuntimeError("Expression exceeds 512 characters.")
    if re.search(r"[^0-9.()+*/\- \t\r\n]", expression):
        raise ToolRuntimeError("Use only numbers, parentheses, and + - * /.")
    try:
        root = ast.parse(expression.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError) as error:
        raise ToolRuntimeError("Invalid arithmetic syntax.") from error

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = node.value
        elif isinstance(node, ast.BinOp) and type(node.op) in BINARY:
            value = BINARY[type(node.op)](visit(node.left), visit(node.right))
        elif isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
            value = UNARY[type(node.op)](visit(node.operand))
        else:
            raise ToolRuntimeError("Use only numbers, parentheses, and + - * /.")
        if isinstance(value, int) and value.bit_length() > 1024:
            raise ToolRuntimeError("Integer result is too large.")
        if isinstance(value, float) and not math.isfinite(value):
            raise ToolRuntimeError("Result must be finite.")
        return value

    try:
        return visit(root.body)
    except ZeroDivisionError as error:
        raise ToolRuntimeError("Division by zero.") from error
    except (OverflowError, RecursionError) as error:
        raise ToolRuntimeError("Arithmetic result is too large or deeply nested.") from error
