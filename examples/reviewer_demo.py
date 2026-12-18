"""Offline AgentBlackBox sample: record, inspect, export, then replay fake inputs."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

# Run directly from a checkout: python examples/reviewer_demo.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentblackbox import BlackBox


class SimulatedToolError(Exception):
    """The demo intentionally produces one failed tool call."""


def main() -> None:
    with TemporaryDirectory(prefix="agentblackbox-demo-") as tmp:
        db = Path(tmp) / "demo.sqlite"
        try:
            with BlackBox.session("offline-portfolio-demo", db_path=db) as trace:
                trace.record_llm_call(
                    model="gpt-4o-mini",
                    input_text="Summarize the synthetic order count.",
                    output_text="Fetch the count before summarizing.",
                    input_tokens=12,
                    output_tokens=8,
                    duration_ms=20.0,
                )
                trace.record_tool_call(
                    tool_name="get_order_count",
                    arguments={"day": "sample-day"},
                    result=None,
                    duration_ms=30.0,
                    error="Simulated tool timeout",
                )
                raise SimulatedToolError("Synthetic tool did not finish")
        except SimulatedToolError:
            pass

        session, = BlackBox.list_sessions(db_path=db)
        print("AgentBlackBox | offline replay")
        print("Inputs and timing are synthetic; storage and replay are real.")
        print(f"Session status: {session.status}")
        for _, kind, event in trace.iter_events():
            if kind == "llm":
                print(f"  LLM: {event.output_text}")
            elif kind == "tool":
                print(f"  TOOL {event.tool_name}: {event.error}")
            else:
                print(f"  ERROR {event.error_type}: {event.message}")

        exported = json.loads(BlackBox.export_json(trace.session_id, db_path=db))
        print(
            "JSON export: "
            f"{len(exported['llm_calls'])} LLM call, "
            f"{len(exported['tool_calls'])} tool call, "
            f"{len(exported['errors'])} error"
        )

        replay = BlackBox.load_recording(trace.session_id, db_path=db)
        recorded_llm = replay.pop_llm_response()
        recorded_tool = replay.pop_tool_result()
        if (
            recorded_llm is None
            or recorded_llm.output_text != "Fetch the count before summarizing."
            or recorded_tool is None
            or recorded_tool.error != "Simulated tool timeout"
            or replay.pop_llm_response() is not None
            or replay.pop_tool_result() is not None
        ):
            raise RuntimeError("Recorded responses did not replay as expected")
        print("MockBlackBox: recorded LLM output and tool failure reproduced.")


if __name__ == "__main__":
    main()
