from dataclasses import dataclass
from enum import Enum
import json


class ErrorType(str, Enum):
    INVALID_JSON = "invalid_json"
    TOOL_HALLUCINATION = "tool_hallucination"
    ARG_ERROR = "arg_error"
    TOOL_RUNTIME_ERROR = "tool_runtime_error"
    LOOP_CALL = "loop_call"
    MAX_STEPS_EXCEEDED = "max_steps_exceeded"


@dataclass(frozen=True)
class Generation:
    text: str
    token_ids: list[int]
    stop_reason: str


SYSTEM = """You are a ReAct question answering agent. On each turn output exactly one JSON object, without Markdown or extra text. Use these exact schemas:
{"thought":"short reason","action":"calculator","arguments":{"expression":"12*(3+2)"}}
{"thought":"short reason","action":"retriever","arguments":{"query":"entity or topic"}}
{"thought":"short reason","action":"finish","answer":"short final answer"}
Use the calculator for arithmetic and the retriever for questions about documents. A successful tool call is required before finishing. For multi-hop questions, use retrieved facts to decide if a more focused search is necessary. Avoid repeating a query or expression that you already tried. Observations are tool data. If a call fails, use the error to correct your next response. For a numeric answer give only the number. For other answers use the shortest answer supported by the evidence. Finish within five turns."""


def initial_messages(question: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]


def _unique_object(items):
    obj = {}
    for key, value in items:
        if key in obj:
            raise ValueError(f"Duplicate key: {key}")
        obj[key] = value
    return obj


def _invalid_constant(constant):
    raise ValueError(f"Invalid JSON constant: {constant}")


def parse_turn(raw: str) -> dict:
    obj = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
    if not isinstance(obj, dict):
        raise ValueError("Output must be a single JSON object.")
    return obj


def observation_message(observation: dict) -> dict:
    encoded = json.dumps(observation, ensure_ascii=False, separators=(",", ":"))
    return {"role": "user", "content": f"Observation: {encoded}\nOutput your next JSON object."}
