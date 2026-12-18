"""Unit checks and machine-readable evidence for the development report."""
import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    started = time.perf_counter()
    result = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                            cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (logs / "unit-tests.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    import re
    count = re.search(r"Ran (\d+) tests", result.stderr)
    report = {"kind": "unit_and_api_tests", "tests": int(count[1]) if count else 0,
              "errors": int(result.returncode != 0), "seconds": round(time.perf_counter()-started, 3)}
    output = root / "data/verification/unit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Tests: {report['tests']} | errors: {report['errors']} | {report['seconds']} s | logs/unit-tests.log")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
