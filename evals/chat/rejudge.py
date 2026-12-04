"""Re-grade a saved report's answers with a different judge; nothing else changes.

Run the same answers past another model to see whether the judge, not the answers,
explains a score:

    uv run python -m evals.chat.rejudge REPORT.jsonl --output NEW.jsonl \
        --judge-model gpt-5.5 --judge-provider openai --reasoning-effort low

Only the judge-owned fields are replaced (answer_correct, citations_support_claims,
judge); retrieval scores, answers and sources are copied as they were.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from app.services.llm.llm_service import LLMService

from .cases import Case
from .judge import Judge
from .summary import format_summary, summarize


async def rejudge_rows(rows: list[dict], judge: Judge, concurrency: int = 4) -> list[dict]:
    """Return copies of `rows` with a fresh verdict on every completed case."""
    gate = asyncio.Semaphore(concurrency)

    async def one(row: dict) -> dict:
        row = json.loads(json.dumps(row))
        row["run"] = {**(row.get("run") or {}), "judge_model": judge.llm.model,
                      "judge_provider": judge.llm.provider}
        if not row["scores"]:
            return row
        case = Case.model_validate(row["case"])
        answer = row["turns"][-1]["answer"] or ""
        async with gate:
            try:
                row["scores"].update(await judge.grade(case, answer, row["last_turn_sources"]))
            except Exception as exc:  # noqa: BLE001 - only the error type is recorded.
                row["scores"].update(
                    answer_correct=None,
                    citations_support_claims=None,
                    judge={"model": judge.llm.model, "error": type(exc).__name__},
                )
        return row

    return list(await asyncio.gather(*(one(row) for row in rows)))


def main() -> int:
    """Read a report, re-judge it, write a new report and print its summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New JSONL report to write")
    parser.add_argument("--judge-model", required=True)
    parser.add_argument("--judge-provider", default="deepseek", choices=["deepseek", "openai"])
    parser.add_argument("--reasoning-effort", help="For OpenAI reasoning models, e.g. low")
    args = parser.parse_args()
    if args.output.exists():
        print(f"Report already exists: {args.output}", file=sys.stderr)
        return 2
    rows = [json.loads(line) for line in args.report.read_text(encoding="utf-8").splitlines() if line.strip()]
    judge = Judge(
        llm=LLMService(
            model=args.judge_model,
            provider=args.judge_provider,
            reasoning_effort=args.reasoning_effort,
            temperature=0.0,
        )
    )
    new_rows = asyncio.run(rejudge_rows(rows, judge))
    args.output.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in new_rows) + "\n", encoding="utf-8"
    )
    errors = sum(1 for row in new_rows if row["scores"] and "error" in row["scores"].get("judge", {}))
    print(format_summary(summarize(new_rows)))
    print(f"Wrote {args.output}" + (f" ({errors} judge errors)" if errors else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
