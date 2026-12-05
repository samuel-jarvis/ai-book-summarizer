"""Chat benchmark judge and summary, with a fake model so no provider is called."""

import json
import unittest

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.prompts import ChatPromptTemplate

from app.services.llm.llm_service import LLMService
from app.services.llm.prompts import RERANK_PROMPT
from evals.chat.cases import Case
from evals.chat.compare import case_changes, metric_rows, warnings
from evals.chat.cost import aggregate
from evals.chat.judge import AnswerVerdict, Judge, JudgeError, parse, render
from evals.chat.probe import Probe, summarize_calls
from evals.chat.run_info import cases_hash
from evals.chat.summary import format_summary, snapshot, summarize

PROMPT_FOR_ANSWER = ChatPromptTemplate.from_messages([("human", "answer this")])

ANSWER_CASE = Case.model_validate({
    "id": "a", "type": "follow_up", "prior_turns": ["Who is Weena?"],
    "question": "What did she give him?", "expected_behavior": "answer",
    "required_facts": [{
        "fact": "A garland of flowers.",
        "evidence": [{"document": "tm.pdf", "pdf_page": 3, "quote": "a garland"}],
    }],
})
ABSTAIN_CASE = Case.model_validate({
    "id": "b", "type": "unanswerable", "prior_turns": [], "question": "Which day?",
    "expected_behavior": "abstain", "required_facts": [],
    "abstention_reason": "The book gives the year but not the day.",
})
SOURCES = [
    {"citation_label": "S1", "document": "tm.pdf", "pdf_page_start": 3, "pdf_page_end": 4,
     "text": "She gave me a garland."},
    {"citation_label": None, "document": "tm.pdf", "pdf_page_start": 9, "pdf_page_end": 9,
     "text": "NOT IN PROMPT"},
]


def judge_replying(reply: str) -> Judge:
    model = FakeListChatModel(responses=[reply])
    return Judge(llm=LLMService(model="fake-judge", chat_model=model))


class JudgeTests(unittest.IsolatedAsyncioTestCase):
    async def test_answer_case_fills_both_scores(self):
        reply = 'Sure!\n```json\n{"correct": true, "supported": false, "reason": "ok"}\n```'
        scores = await judge_replying(reply).grade(ANSWER_CASE, "A garland [S1].", SOURCES)
        self.assertIs(scores["answer_correct"], True)
        self.assertIs(scores["citations_support_claims"], False)
        self.assertEqual(scores["judge"], {"model": "fake-judge", "reason": "ok"})

    async def test_abstain_case_scores_the_decline(self):
        reply = '{"abstained": false, "reason": "invented a date"}'
        scores = await judge_replying(reply).grade(ABSTAIN_CASE, "It was 12 May.", SOURCES)
        self.assertIs(scores["answer_correct"], False)
        self.assertIsNone(scores["citations_support_claims"])

    async def test_unusable_reply_raises(self):
        with self.assertRaises(JudgeError):
            await judge_replying("I think it is fine.").grade(ANSWER_CASE, "x", SOURCES)
        with self.assertRaises(JudgeError):
            await judge_replying('{"correct": "maybe"}').grade(ANSWER_CASE, "x", SOURCES)

    def test_prompt_shows_only_selected_passages_and_the_whole_conversation(self):
        _, values = render(ANSWER_CASE, "A garland [S1].", SOURCES)
        self.assertIn("[S1] tm.pdf pp. 3-4", values["passages"])
        self.assertNotIn("NOT IN PROMPT", values["passages"])
        self.assertIn("Who is Weena?", values["conversation"])
        self.assertIn("A garland of flowers.", values["facts"])

    def test_parse_ignores_text_around_the_object(self):
        verdict = parse('Verdict: {"correct": true, "supported": true} done', AnswerVerdict)
        self.assertTrue(verdict.correct)


def row(kind, retrieval=None, prompt=None, citations=None, correct=None, failed=False, case_id=None):
    scores = None if failed else {
        "retrieval": retrieval and {"found": retrieval[0], "total": retrieval[1]},
        "prompt_evidence": prompt and {"found": prompt[0], "total": prompt[1]},
        "citation_labels_valid": citations,
        "answer_correct": correct,
        "citations_support_claims": None,
    }
    return {
        "case": {"id": case_id or kind, "type": kind},
        "scores": scores,
        "last_turn_sources": [],
    }


class SummaryTests(unittest.TestCase):
    def test_counts_by_type_and_overall(self):
        rows = [
            row("direct", (1, 1), (1, 1), True, True),
            row("direct", (0, 1), (0, 1), True, False),
            row("unanswerable", None, None, True, True),
            row("comparison", failed=True),
        ]
        summary = summarize(rows)
        self.assertEqual(summary["direct"]["retrieval"], (1, 2))
        self.assertEqual(summary["direct"]["correct"], (1, 2))
        self.assertEqual(summary["unanswerable"]["retrieval"], (0, 0))
        self.assertEqual(summary["comparison"]["failed"], 1)
        self.assertEqual(summary["all"]["cases"], 4)
        self.assertEqual(summary["all"]["citations"], (3, 3))

    def test_unjudged_reports_render_as_na(self):
        text = format_summary(summarize([row("direct", (1, 1), (1, 1), True, None)]))
        self.assertIn("1/1 100%", text)
        self.assertIn("N/A", text)


class TrackingTests(unittest.TestCase):
    def snap(self, rows, name, **run):
        rows = [{**r, "run": run} for r in rows]
        return snapshot(rows, name, note="n")

    def test_snapshot_keeps_scores_and_run_facts_only(self):
        rows = [row("direct", (1, 1), (1, 1), True, True, case_id="d1"), row("comparison", failed=True)]
        snap = self.snap(rows, "x", git_commit="abc")
        self.assertEqual(snap["run"]["git_commit"], "abc")
        self.assertEqual(snap["run"]["note"], "n")
        self.assertEqual(snap["cases"]["d1"]["retrieval"], "1/1")
        self.assertEqual(snap["cases"]["comparison"]["status"], "failed")
        self.assertNotIn("last_turn_sources", json.dumps(snap))

    def test_compare_reports_points_and_flipped_cases(self):
        before = self.snap([row("comparison", (1, 4), (1, 4), True, False, case_id="c1")], "a")
        after = self.snap([row("comparison", (3, 4), (3, 4), True, True, case_id="c1")], "b")
        after = json.loads(json.dumps(after))  # as saved to and loaded from disk
        lines = metric_rows(before, after)
        self.assertTrue(any("retrieval" in line and "+50 pts" in line for line in lines))
        self.assertEqual(
            case_changes(before, after),
            ["c1 (comparison): retrieval 1/4 -> 3/4; in_prompt 1/4 -> 3/4; correct False -> True"],
        )

    def test_compare_warns_when_labels_or_tree_differ(self):
        before = self.snap([row("direct", (1, 1), (1, 1), True, True, case_id="d")], "a", cases_hash="1")
        after = self.snap(
            [row("direct", (1, 1), (1, 1), True, True, case_id="d")], "b", cases_hash="2", git_dirty=True
        )
        notes = warnings(before, after)
        self.assertEqual(len(notes), 2)

    def test_cases_hash_changes_with_the_labels(self):
        self.assertEqual(cases_hash([ANSWER_CASE]), cases_hash([ANSWER_CASE]))
        self.assertNotEqual(cases_hash([ANSWER_CASE]), cases_hash([ABSTAIN_CASE]))


class ProbeAndCostTests(unittest.IsolatedAsyncioTestCase):
    def llm(self):
        return LLMService(model="probe-test", chat_model=FakeListChatModel(responses=["{}"] * 4))

    async def test_calls_are_labelled_timed_and_only_recorded_inside_a_turn(self):
        probe = Probe()
        llm = self.llm()
        with probe.installed():
            await llm.generate_response(RERANK_PROMPT, {"keep": 6, "question": "q", "passages": "p"})
            probe.start_turn()
            await llm.generate_response(RERANK_PROMPT, {"keep": 6, "question": "q", "passages": "p"})
            await llm.generate_response(PROMPT_FOR_ANSWER, {})
            timing = probe.end_turn()
            await llm.generate_response(PROMPT_FOR_ANSWER, {})  # judge-like call after the turn
        self.assertEqual([c["stage"] for c in timing["calls"]], ["rerank", "answer"])
        self.assertGreaterEqual(timing["rerank_seconds"], 0)
        self.assertAlmostEqual(
            timing["pre_answer_seconds"], timing["total_seconds"] - timing["answer_seconds"], places=2
        )

    def test_turn_summary_adds_up_tokens_and_the_wait_before_the_answer(self):
        calls = [
            {"stage": "rerank", "seconds": 2.0, "input_tokens": 14000, "output_tokens": 30},
            {"stage": "answer", "seconds": 5.0, "input_tokens": 4000, "output_tokens": 500},
        ]
        summary = summarize_calls(calls, retrieve_seconds=0.4, total_seconds=8.0)
        self.assertEqual(summary["input_tokens"], 18000)
        self.assertEqual(summary["output_tokens"], 530)
        self.assertEqual(summary["pre_answer_seconds"], 3.0)
        self.assertEqual(summary["rerank_seconds"], 2.0)

    def test_aggregate_reports_medians_rerank_cost_and_skips_failed_turns(self):
        def turn(total, rerank, status="completed"):
            calls = [{"stage": "answer", "seconds": 4.0, "input_tokens": 4000, "output_tokens": 400}]
            if rerank:
                calls.append({"stage": "rerank", "seconds": rerank, "input_tokens": 12000, "output_tokens": 20})
            return {"status": status, "timing": summarize_calls(calls, 0.5, total)}

        rows = [
            {"turns": [turn(6.0, 0)]},
            {"turns": [turn(9.0, 3.0)]},
            {"turns": [turn(30.0, 3.0, status="failed")]},
        ]
        stats = aggregate(rows)
        self.assertEqual(stats["turns"], 2)
        self.assertEqual(stats["rerank_turns"], 1)
        self.assertEqual(stats["rerank_input_tokens_mean"], 12000)
        self.assertEqual(stats["input_tokens_per_turn"], 10000)  # mean of 4000 and 16000
        self.assertIsNone(aggregate([{"turns": [{"status": "completed", "timing": None}]}]))


if __name__ == "__main__":
    unittest.main()
