"""Offline AI Evaluation Gate executed inside pytest."""

from agent_system.evals.runner import run_offline_eval_suite


async def test_offline_rag_evaluation_gate() -> None:
    report = await run_offline_eval_suite()
    assert report.total_cases >= 6
    assert report.passed_cases == report.total_cases
    assert report.pass_rate == 1.0
    assert report.avg_keyword_recall >= 0.70
