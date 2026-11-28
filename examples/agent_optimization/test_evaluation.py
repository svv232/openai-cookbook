import threading
import time

import pandas as pd
import pytest
from openai import OpenAIError

import evaluation


TRACE_COUNT = 12
DELAY_SECONDS = 0.08
WORKER_BOUND = 4


def make_inputs():
    tickets = [
        {"ticket_id": f"ticket-{index}", "intent": "shipping_delay"}
        for index in range(TRACE_COUNT)
    ]
    traces = []
    for index, ticket in enumerate(tickets):
        passing = index % 2 == 0
        traces.append(
            {
                "variant": "candidate" if index % 3 else "baseline",
                "variant_label": "Candidate" if index % 3 else "Baseline",
                "ticket_id": ticket["ticket_id"],
                "customer_response": f"answer-{index}",
                "tool_results": [{"index": index}],
                "missing_required_tools": not passing,
                "extra_tool_calls": 0,
                "response_complete": True,
                "forbidden_claims_absent": True,
                "policy_compliant": passing,
                "escalation_correct": True,
                "concise": True,
                "escalated": False,
            }
        )
    return tickets, traces


class DelayedJudge:
    def __init__(self):
        self._lock = threading.Lock()
        self.in_flight = 0
        self.max_in_flight = 0

    def __call__(self, ticket, answer, tool_results, *, client):
        del answer, tool_results
        with self._lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            time.sleep(DELAY_SECONDS)
            index = int(ticket["ticket_id"].removeprefix("ticket-"))
            if index in {2, 9}:
                raise OpenAIError("synthetic judge failure")
            return {
                "judge_model": evaluation.JUDGE_MODEL,
                "judge_status": "graded",
                "passed": index % 2 == 0,
                "reason": f"grade-{index}",
                "judge_cost_usd": index / 1_000_000,
                "judge_usage": {"total_tokens": index},
            }
        finally:
            with self._lock:
                self.in_flight -= 1


def run_evaluation(monkeypatch, max_concurrency):
    tickets, traces = make_inputs()
    judge = DelayedJudge()
    monkeypatch.setattr(evaluation, "live_judge_response", judge)
    started = time.perf_counter()
    results = evaluation.evaluate_answer_traces(
        tickets,
        traces,
        client=object(),
        max_concurrency=max_concurrency,
    )
    return results, judge.max_in_flight, time.perf_counter() - started


def test_bounded_grading_preserves_results_and_reduces_elapsed_time(monkeypatch):
    sequential, sequential_in_flight, sequential_elapsed = run_evaluation(
        monkeypatch, 1
    )
    bounded, bounded_in_flight, bounded_elapsed = run_evaluation(
        monkeypatch, WORKER_BOUND
    )

    pd.testing.assert_frame_equal(bounded, sequential)
    assert bounded["ticket_id"].tolist() == [
        f"ticket-{index}" for index in range(TRACE_COUNT)
    ]
    assert bounded.columns.tolist() == sequential.columns.tolist()
    assert bounded["deterministic_passed"].tolist() == [
        index % 2 == 0 for index in range(TRACE_COUNT)
    ]
    assert bounded.loc[2, "judge_status"] == "error"
    assert bounded.loc[9, "judge_status"] == "error"
    assert sequential_in_flight == 1
    assert bounded_in_flight == WORKER_BOUND
    assert bounded_elapsed < sequential_elapsed * 0.6


def test_no_client_preserves_not_run_behavior_without_starting_judge(monkeypatch):
    tickets, traces = make_inputs()

    def unexpected_judge(*args, **kwargs):
        raise AssertionError("judge must not run without a client")

    monkeypatch.setattr(evaluation, "live_judge_response", unexpected_judge)
    sequential = evaluation.evaluate_answer_traces(tickets, traces)
    bounded = evaluation.evaluate_answer_traces(
        tickets, traces, max_concurrency=WORKER_BOUND
    )

    pd.testing.assert_frame_equal(bounded, sequential)
    assert set(bounded["judge_status"]) == {"not_run"}


@pytest.mark.parametrize("max_concurrency", [0, -1])
def test_rejects_invalid_worker_bound(max_concurrency):
    with pytest.raises(ValueError, match="max_concurrency must be at least 1"):
        evaluation.evaluate_answer_traces([], [], max_concurrency=max_concurrency)
