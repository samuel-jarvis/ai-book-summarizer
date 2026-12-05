"""Compare what runs cost in time and tokens, from the timing each report recorded.

    uv run python -m evals.chat.cost BASELINE.jsonl OTHER.jsonl [...]

The first report is the baseline for the ratio columns. Only completed turns count.
Timings are in-process wall clock (see probe.py), so compare settings with each
other rather than reading them as the latency a user sees.
"""

import json
import statistics
import sys
from pathlib import Path


def percentile(values: list[float], fraction: float) -> float:
    """Nearest-rank percentile; 0.5 is the median, 0.95 the tail."""
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(fraction * (len(ordered) - 1)))]


def timed_turns(rows: list[dict]) -> list[dict]:
    """The completed turns that carry timing."""
    return [
        turn["timing"]
        for row in rows
        for turn in row.get("turns", [])
        if turn.get("timing") and turn.get("status") == "completed"
    ]


def aggregate(rows: list[dict]) -> dict | None:
    """Average and tail figures over a report's timed turns, or None for old reports."""
    timings = timed_turns(rows)
    if not timings:
        return None
    reranks = [t for t in timings if t["rerank_seconds"] > 0]
    rerank_calls = [c for t in reranks for c in t["calls"] if c["stage"] == "rerank"]
    answer_calls = [c for t in timings for c in t["calls"] if c["stage"] == "answer"]

    def mean(values: list[float]) -> float:
        return round(statistics.fmean(values), 3) if values else 0.0

    return {
        "turns": len(timings),
        "total_seconds_median": round(percentile([t["total_seconds"] for t in timings], 0.5), 2),
        "total_seconds_p95": round(percentile([t["total_seconds"] for t in timings], 0.95), 2),
        "pre_answer_seconds_median": round(
            percentile([t["pre_answer_seconds"] for t in timings], 0.5), 2
        ),
        "pre_answer_seconds_p95": round(
            percentile([t["pre_answer_seconds"] for t in timings], 0.95), 2
        ),
        "retrieve_seconds_mean": mean([t["retrieve_seconds"] for t in timings]),
        "rerank_turns": len(reranks),
        "rerank_seconds_mean": mean([t["rerank_seconds"] for t in reranks]),
        "rerank_input_tokens_mean": round(mean([c["input_tokens"] or 0 for c in rerank_calls])),
        "rerank_output_tokens_mean": round(mean([c["output_tokens"] or 0 for c in rerank_calls])),
        "answer_input_tokens_mean": round(mean([c["input_tokens"] or 0 for c in answer_calls])),
        "answer_output_tokens_mean": round(mean([c["output_tokens"] or 0 for c in answer_calls])),
        "input_tokens_per_turn": round(mean([t["input_tokens"] for t in timings])),
        "output_tokens_per_turn": round(mean([t["output_tokens"] for t in timings])),
    }


def label(rows: list[dict], path: Path) -> str:
    """A short name for a report: its rerank setting when stamped, else the file name."""
    run = rows[0].get("run") or {}
    if "rerank_candidates" in run:
        n = run["rerank_candidates"]
        return f"rerank {n}" if n else "no rerank"
    return path.stem


def format_table(entries: list[tuple[str, dict]]) -> str:
    """Render the aggregates as a table with ratio columns against the first entry."""
    base = entries[0][1]
    header = (
        f"{'setting':<14}{'turns':>6}{'wait before text (s)':>24}{'total (s)':>16}"
        f"{'rerank (s)':>12}{'rerank in tok':>15}{'input tok/turn':>16}{'vs base':>9}"
    )
    lines = [header, f"{'':<14}{'':>6}{'median / p95':>24}{'median / p95':>16}"]
    for name, a in entries:
        ratio = a["input_tokens_per_turn"] / base["input_tokens_per_turn"]
        rerank = f"{a['rerank_seconds_mean']:.1f}" if a["rerank_turns"] else "-"
        rerank_tokens = f"{a['rerank_input_tokens_mean']}" if a["rerank_turns"] else "-"
        lines.append(
            f"{name:<14}{a['turns']:>6}"
            f"{a['pre_answer_seconds_median']:>12.1f} / {a['pre_answer_seconds_p95']:<8.1f}"
            f"{a['total_seconds_median']:>8.1f} / {a['total_seconds_p95']:<5.1f}"
            f"{rerank:>12}{rerank_tokens:>15}{a['input_tokens_per_turn']:>16}{ratio:>8.1f}x"
        )
    return "\n".join(lines)


def main() -> int:
    """Print the comparison for the reports named on the command line."""
    paths = [Path(arg) for arg in sys.argv[1:]]
    if not paths:
        print("Usage: python -m evals.chat.cost BASELINE.jsonl [OTHER.jsonl ...]", file=sys.stderr)
        return 2
    entries = []
    for path in paths:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        stats = aggregate(rows)
        if stats is None:
            print(f"{path}: no timing recorded (run it with a build that has the probe).", file=sys.stderr)
            return 2
        entries.append((label(rows, path), stats))
    print(format_table(entries))
    return 0


if __name__ == "__main__":
    sys.exit(main())
