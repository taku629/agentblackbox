"""The recruiter sample can run from a checkout without external credentials."""
from pathlib import Path
import subprocess
import sys


def test_reviewer_demo_prints_a_recorded_failure_and_replay():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-B", str(root / "examples" / "reviewer_demo.py")],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Session status: error" in result.stdout
    assert "TOOL get_order_count: Simulated tool timeout" in result.stdout
    assert "JSON export: 1 LLM call, 1 tool call, 1 error" in result.stdout
    assert "MockBlackBox: recorded LLM output and tool failure reproduced." in result.stdout
