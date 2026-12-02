import unittest

from src.agent.react import Episode, run_batch
from src.agent.protocol import Generation
from src.eval.metrics import answer_scores
from src.tools.calculator import calculate
from src.tools.registry import ToolRuntimeError
from src.tools.retriever import BM25Retriever


TASK = {
    "question": "How many loaves are baked?",
    "passages": [
        {"title": "Bakery", "text": "The baker makes bread in the oven."},
        {"title": "Space", "text": "The sun is a star."},
    ],
}


class ToolsTest(unittest.TestCase):
    def test_calculator(self):
        for expression, expected in [("2+3*4", 14), ("-(4 + 1.5) / 2", -2.75), ("+0.5", 0.5)]:
            with self.subTest(expression=expression):
                self.assertEqual(calculate(expression), expected)
        for expression, message in [
            ("1/0", "Division by zero"), ("(1+", "syntax"), ("3**4", "only numbers"),
            ("9 // 2", "only numbers"), ("abs(-1)", "only numbers"), ("True", "only numbers"),
            ("0x20", "only numbers"), ("2e3", "only numbers"),
        ]:
            with self.subTest(expression=expression), self.assertRaisesRegex(ToolRuntimeError, message):
                calculate(expression)

    def test_retriever(self):
        retriever = BM25Retriever(TASK["passages"], top_k=1)
        self.assertEqual([row["title"] for row in retriever.search("bread bakery")], ["Bakery"])
        self.assertEqual(retriever.search("hops"), [])
        self.assertEqual(BM25Retriever([], 1).search("bread"), [])
        self.assertEqual(len(BM25Retriever(TASK["passages"], 2).search("sun bread")), 2)


class ProtocolTest(unittest.TestCase):
    def test_retry_and_finish(self):
        responses = iter([
            '```json\n{"action":"finish"}\n```',
            '{"thought":"test","action":"unknown","arguments":{}}',
            '{"thought":"test","action":"calculator","arguments":{"expression":2}}',
            '{"thought":"calculate","action":"calculator","arguments":{"expression":"1+1"}}',
            '{"thought":"have number","action":"finish","answer":"2"}',
        ])
        episode, = run_batch([TASK], lambda batch: [next(responses) for _ in batch])
        self.assertEqual(episode.answer, "2")
        self.assertEqual(list(episode.error_counts), ["invalid_json", "tool_hallucination", "arg_error"])
        self.assertEqual(episode.steps[3]["observation"]["result"], 2)
        self.assertIn("Observation:", episode.messages[3]["content"])

    def test_loop_and_terminal_error_can_coexist(self):
        episode = Episode(TASK, max_steps=2)
        raw = '{"thought":"test","action":"calculator","arguments":{"expression":"1/0"}}'
        episode.advance(raw)
        episode.advance(raw)
        self.assertEqual(episode.terminal_error, "max_steps_exceeded")
        self.assertEqual(episode.error_counts,
                         {"tool_runtime_error": 1, "loop_call": 1, "max_steps_exceeded": 1})
        self.assertEqual(episode.steps[1]["error_type"], "loop_call")
        self.assertIn("Repeated", episode.steps[1]["observation"]["error"])

    def test_strict_json(self):
        for raw in ('{"action":"finish","action":"retriever"}', '{"a": NaN}', '{} {}'):
            episode = Episode(TASK)
            episode.advance(raw)
            self.assertEqual(episode.steps[0]["error_type"], "invalid_json")

    def test_generation_metadata_preserved(self):
        raw = '{"thought":"done","action":"finish","answer":"2"}'
        episode = Episode(TASK)
        episode.advance(Generation(raw, [22, 151645], "eos"))
        self.assertEqual(episode.steps[0]["generated_token_ids"], [22, 151645])
        self.assertEqual(episode.messages[-1]["content"], raw)

    def test_smoke_answer_scoring(self):
        self.assertEqual(answer_scores("1,000.0001", "1000", "numeric"), (1.0, 1.0))
        self.assertEqual(answer_scores("1.00010001", "1", "numeric"), (0.0, 0.0))
        self.assertEqual(answer_scores("The Red River.", "Red River", "qa"), (1.0, 1.0))


if __name__ == "__main__":
    unittest.main()
