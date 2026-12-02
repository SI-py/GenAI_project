"""Reproduce the L11 measurements; uses the course API and consumes tokens.

Requires Python 3.12+. Run from the project root with its .env configured.
Output is refused if v0/v1
artifacts already exist, to prevent overwriting submitted measurements.
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile


WRAPPER = """
import company.agent as agent
from desk.llm import LLM
from company.runner import main
original_pause = LLM.pause_or_raise
def wait_for_rate_limit(self, attempt, status, exc, resp):
    if status == 429 and attempt < self.max_retries:
        return 61.0
    return original_pause(self, attempt, status, exc, resp)
LLM.pause_or_raise = wait_for_rate_limit
original_day = agent.run_day_agent
def traced(*args, **kwargs):
    outcome = original_day(*args, **kwargs)
    print('PROGRESS day=%s status=%s calls=%s' % (outcome.day, outcome.status, outcome.usage.calls), flush=True)
    return outcome
agent.run_day_agent = traced
raise SystemExit(main())
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team", required=True)
    parser.add_argument("--v0-ref", default="37fd3f3")
    parser.add_argument("--out", type=Path, default=Path("artifacts/l11"))
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    output = args.out.resolve()
    suite = output / f"v3_{args.team}_dev"
    if any((suite / tag).exists() for tag in ("v0", "v1")):
        parser.error("v0/v1 already exist; choose a different --out directory")
    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="genai-l11-v0-") as temp:
        snapshot = Path(temp)
        data = subprocess.check_output(["git", "archive", args.v0_ref], cwd=root)
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            archive.extractall(snapshot, filter="data")
        if (root / ".env").exists():
            shutil.copyfile(root / ".env", snapshot / ".env")
            (snapshot / ".env").chmod(0o600)
        for tag, cwd, extra in [("v0", snapshot, []), ("v1", root, ["--runs", "3"])]:
            command = [sys.executable, "-u", "-c", WRAPPER,
                       "--variant", "3", "--team", args.team,
                       "--agent", "both", "--split", "dev", "--tag", tag,
                       "--no-cache", "--out", str(output)] + extra
            print(f"Starting {tag}; progress: {logs / (tag + '.log')}", flush=True)
            with (logs / (tag + ".log")).open("w", encoding="utf-8") as log:
                result = subprocess.run(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                print(f"{tag} failed; see its log", file=sys.stderr)
                return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
