from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
import json

from src.tools.calculator import calculate
from src.tools.registry import ArgumentError, ToolRegistry, ToolRuntimeError, UnknownTool
from src.tools.retriever import BM25Retriever

from .protocol import ErrorType as E, Generation, initial_messages, observation_message, parse_turn


@dataclass
class Episode:
    task: dict
    top_k: int = 3
    max_steps: int = 5
    scorer: Callable | None = None
    system_prompt: str | None = None
    full_documents: bool = False
    messages: list = field(init=False)
    registry: ToolRegistry = field(init=False)
    steps: list = field(default_factory=list, init=False)
    seen: set = field(default_factory=set, init=False)
    error_counts: Counter = field(default_factory=Counter, init=False)
    answer: str | None = field(default=None, init=False)
    terminal_error: str | None = field(default=None, init=False)

    def __post_init__(self):
        if self.max_steps < 1:
            raise ValueError("max_steps must be positive")
        self.messages = initial_messages(self.task["question"])
        if self.system_prompt is not None:
            self.messages[0]["content"] = self.system_prompt
        self.registry = ToolRegistry()
        self.registry.register("calculator", calculate, "expression")
        retriever = BM25Retriever(self.task["passages"], self.top_k,
                                  passage_chars=None if self.full_documents else 1000,
                                  include_unmatched=self.full_documents)
        self.registry.register("retriever", retriever.search, "query")

    @property
    def done(self) -> bool:
        return self.answer is not None or self.terminal_error is not None

    def _action(self, parsed: dict, step: dict) -> None:
        action = parsed.get("action")
        arguments = parsed.get("arguments")
        step["parsed_action"] = action
        step["tool_args"] = arguments
        step["thought"] = parsed.get("thought")
        if not isinstance(action, str) or not action:
            raise ArgumentError("action must be a nonempty string.")
        if not isinstance(step["thought"], str) or not step["thought"].strip():
            raise ArgumentError("thought must be a nonempty string.")
        if action == "finish":
            answer = parsed.get("answer")
            if set(parsed) != {"thought", "action", "answer"} or not isinstance(answer, str) or not answer.strip():
                raise ArgumentError("finish requires exactly thought, action, and a nonempty string answer.")
            self.answer = answer.strip()
            return
        self.registry.validate(action, arguments)
        if set(parsed) != {"thought", "action", "arguments"}:
            raise ArgumentError("A tool call requires exactly thought, action, and arguments.")
        fingerprint = (action, json.dumps(arguments, sort_keys=True, ensure_ascii=False))
        if fingerprint in self.seen:
            step["error_type"] = E.LOOP_CALL.value
            step["observation"] = {"ok": False, "error": "Repeated tool call. Change the arguments or finish."}
            return
        self.seen.add(fingerprint)
        step["observation"] = {"ok": True, "result": self.registry.execute(action, arguments)}

    def advance(self, output: str | Generation) -> None:
        if self.done:
            raise RuntimeError("Episode already finished.")
        raw = output.text if isinstance(output, Generation) else output
        step = dict(raw_output=raw, thought=None, parsed_action=None, tool_args=None,
                    observation=None, error_type=None, terminal_error=None, prm_score=None)
        if isinstance(output, Generation):
            step.update(generated_token_ids=output.token_ids, generation_stop=output.stop_reason)
        self.messages.append({"role": "assistant", "content": raw})
        try:
            parsed = parse_turn(raw)
        except (ValueError, RecursionError) as error:
            step["error_type"] = E.INVALID_JSON.value
            step["observation"] = {"ok": False, "error": f"Invalid JSON: {error}"}
        else:
            try:
                self._action(parsed, step)
            except (UnknownTool, ArgumentError, ToolRuntimeError) as error:
                step["error_type"] = {
                    UnknownTool: E.TOOL_HALLUCINATION,
                    ArgumentError: E.ARG_ERROR,
                    ToolRuntimeError: E.TOOL_RUNTIME_ERROR,
                }[type(error)].value
                step["observation"] = {"ok": False, "error": str(error)}
        if step["error_type"]:
            self.error_counts[step["error_type"]] += 1
        if self.answer is None and len(self.steps) + 1 == self.max_steps:
            self.terminal_error = E.MAX_STEPS_EXCEEDED.value
            step["terminal_error"] = self.terminal_error
            self.error_counts[self.terminal_error] += 1
            if step["error_type"] is None:
                step["error_type"] = self.terminal_error
        if self.scorer:
            step["prm_score"] = self.scorer(self.task, self.steps, step, self.answer)
        self.steps.append(step)
        if step["observation"] is not None:
            self.messages.append(observation_message(step["observation"]))


def run_batch(tasks: list[dict], generate: Callable, **episode_options) -> list[Episode]:
    episodes = [Episode(task, **episode_options) for task in tasks]
    active = episodes
    while active:
        outputs = generate([episode.messages for episode in active])
        for episode, output in zip(active, outputs, strict=True):
            episode.advance(output)
        active = [episode for episode in active if not episode.done]
    return episodes
