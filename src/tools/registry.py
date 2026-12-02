from collections.abc import Callable
from dataclasses import dataclass
import inspect


class UnknownTool(ValueError):
    pass


class ArgumentError(ValueError):
    pass


class ToolRuntimeError(ValueError):
    pass


@dataclass(frozen=True)
class Tool:
    handler: Callable
    argument_names: tuple[str, ...]


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, name: str, handler: Callable, *arguments: str) -> None:
        if not name or name == "finish" or name in self._tools:
            raise ValueError(f"Invalid or duplicate tool name: {name!r}")
        inspect.signature(handler).bind(**dict.fromkeys(arguments, ""))
        self._tools[name] = Tool(handler, arguments)

    def validate(self, name: str, arguments: object) -> None:
        if name not in self._tools:
            raise UnknownTool(f"Unknown tool {name!r}. Available: {', '.join(self._tools)}.")
        expected = self._tools[name].argument_names
        if not isinstance(arguments, dict) or set(arguments) != set(expected):
            raise ArgumentError(f"{name} requires exactly these arguments: {', '.join(expected)}.")
        if any(not isinstance(value, str) or not value.strip() for value in arguments.values()):
            raise ArgumentError(f"All {name} arguments must be nonempty strings.")

    def execute(self, name: str, arguments: object):
        self.validate(name, arguments)
        try:
            return self._tools[name].handler(**arguments)
        except ToolRuntimeError:
            raise
        except Exception as error:
            raise ToolRuntimeError(f"{name} failed: {type(error).__name__}: {error}") from error
