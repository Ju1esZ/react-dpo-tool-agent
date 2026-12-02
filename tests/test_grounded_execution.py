import unittest

from scripts.mine_step_preferences import grounded_case, outcome
from src.agent.answer_examples import select_examples
from src.agent.answer_spans import project_answer
from src.agent.grounded import DIRECT, _reading_prompt, _record_reading, solve_grounded
from src.agent.protocol import Generation
from src.eval.metrics import episode_record
from src.tools.retriever import BM25Retriever


def reply(answer):
    return Generation(f'{{"thought":"Evidence.","action":"finish","answer":"{answer}"}}', [1], "eos")


class GroundedExecutionTest(unittest.TestCase):
    def test_full_document_search_keeps_unmatched_and_unsplit_evidence(self):
        docs = [{"title": "Anchor", "text": "anchor " + "x" * 1100 + " end"},
                {"title": "Bridge", "text": "Different words"}]
        full = BM25Retriever(docs, 2, None, include_unmatched=True).search("anchor")
        self.assertEqual([p["title"] for p in full], ["Anchor", "Bridge"])
        self.assertTrue(full[0]["text"].endswith(" end"))
        self.assertEqual(full[1]["score"], 0.0)

    def test_adjudication_never_requires_reference_labels(self):
        task = {"id": "qa", "kind": "qa", "source": "unit", "question": "Who wrote the book?",
                "gold_answer": "private-reference", "supporting_facts": {"title": ["private-title"]},
                "passages": [{"title": "Book", "text": "Pat wrote the book."}]}
        answers = iter(["Pat", "Other", "Pat"])
        seen = []
        def generate(chats):
            for chat in chats:
                seen.extend(msg["content"] for msg in chat)
            return [reply(next(answers)) for _ in chats]

        episode, = solve_grounded([task], generate, mode="adjudicate")
        self.assertEqual(episode.answer, "Pat")
        self.assertEqual(len(episode.steps), 4)
        self.assertEqual(episode.steps[-1]["phase"], "evidence_adjudication")
        self.assertEqual(episode_record(episode)["num_successful_tool_calls"], 1)
        self.assertNotIn("private-reference", " ".join(seen))
        self.assertNotIn("private-title", " ".join(seen))

    def test_numeric_uses_calculated_precision(self):
        task = {"id": "numeric", "kind": "numeric", "source": "unit", "question": "Divide 2 by 3.",
                "gold_answer": "0.666666666", "passages": []}
        output = Generation('{"thought":"Divide.","action":"calculator","arguments":{"expression":"2/3"}}',
                            [1], "eos")
        episode, = solve_grounded([task], lambda chats: [output for _ in chats], mode="direct")
        self.assertEqual(episode.answer, str(2 / 3))
        self.assertEqual(episode.steps[-1]["source"], "controller")
        self.assertTrue(episode_record(episode)["is_pipeline_success"])

    def test_two_hop_executes_the_model_query_and_passes_all_full_documents_to_finish(self):
        task = {"id": "qa", "kind": "qa", "source": "unit", "question": "Who created Anchor?",
                "gold_answer": "unused label", "supporting_facts": {"title": ["unused support label"]},
                "passages": [{"title": "Anchor", "text": "Anchor starts with a clue."},
                             {"title": "Bridge", "text": "x" * 1100 + " Pat was the creator."}]}
        requested = Generation('{"thought":"Search the bridge.","action":"retriever","arguments":{"query":"Bridge"}}',
                               [1], "eos")
        observed = []

        def generate(chats):
            observed.append(chats[0][-1]["content"])
            return [requested if len(observed) == 1 else reply("Pat")]

        episode, = solve_grounded([task], generate, mode="two-hop")
        self.assertEqual(episode.answer, "Pat")
        self.assertEqual(len(episode.steps), 3)
        self.assertEqual(episode.steps[1]["phase"], "second_hop_retrieval")
        self.assertEqual(episode.steps[1]["tool_args"], {"query": "Bridge"})
        self.assertLess(observed[0].index("[Anchor]"), observed[0].index("[Bridge]"))
        self.assertLess(observed[1].index("[Bridge]"), observed[1].index("[Anchor]"))
        self.assertIn("x" * 1100 + " Pat was the creator.", observed[1])
        self.assertNotIn("unused", " ".join(observed))

    def test_span_projection_uses_observed_full_name_and_checks_ambiguity(self):
        docs = [{"title": "Alex Rivera", "text": "Alex Mateo Rivera (born 1960) is an actor."}]
        self.assertEqual(project_answer("Who is older, Alex Rivera or Pat Blake?", "Alex Rivera", docs),
                         ("Alex Mateo Rivera", "observed_full_person_name"))
        dates = [{"title": "First", "text": "Its release was February 5, 2001."},
                 {"title": "Second", "text": "A later release was February 5, 2002."}]
        self.assertEqual(project_answer("On what day was it released?", "February 5", dates),
                         ("February 5", None))

    def test_scoring_a_reused_candidate_keeps_its_raw_finish(self):
        task = {"id": "qa", "kind": "qa", "source": "unit",
                "question": "Who is older, Alex Rivera or Pat Blake?", "gold_answer": "Alex Mateo Rivera",
                "passages": [{"title": "Alex Rivera", "text": "Alex Mateo Rivera (born 1960) is an actor."}]}
        episode, docs = grounded_case(task)
        generation = reply("Alex Rivera")
        prompt = _reading_prompt(task["question"], docs, DIRECT)
        episode.answer = _record_reading(episode, prompt, generation, "answer_candidate")
        first = outcome(episode, docs, generation, 0)
        second = outcome(episode, docs, generation, 0)
        self.assertEqual(first, second)
        self.assertEqual(first["raw_answer"], "Alex Rivera")
        self.assertEqual(first["raw_em"], 0)
        self.assertEqual(first["em"], 1)

    def test_answer_demonstrations_skip_shared_evidence(self):
        task = {"question": "Who directed the documentary?", "passages": [{"title": "Shared"}]}
        contested = {"id": "train1", "question": "Who was the creator of a film?",
                     "answer": "Sam Stone", "form": "person", "titles": ["Shared"]}
        selected = {"id": "train2", "question": "Who booked the football venue?",
                    "answer": "Dana Hill", "form": "person", "titles": ["Other"]}
        self.assertEqual(select_examples(task, [contested, selected]), [selected])


if __name__ == "__main__":
    unittest.main()
