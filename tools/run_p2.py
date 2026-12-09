"""Reproduce P2 measurements on frozen Git revisions (Python 3.12+).

Uses the configured course API. Existing version directories are never replaced.
Progress goes to log files; run this long task in the background.
"""
import argparse
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

from run_l11 import WRAPPER


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team", required=True)
    parser.add_argument("--phase", choices=["dev", "custom", "all"], default="all")
    parser.add_argument("--v0-ref", default="37fd3f3")
    parser.add_argument("--v1-ref", default="1e13d88")
    parser.add_argument("--out", type=Path, default=Path("artifacts/p2"))
    parser.add_argument("--custom", type=Path, default=Path("examples/counterexamples.json"))
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    output = args.out.resolve()
    phases = []
    if args.phase in ("dev", "all"):
        phases.append(("dev", "v1", args.v1_ref, ["--split", "dev", "--runs", "3"]))
    if args.phase in ("custom", "all"):
        phases.extend(("custom", tag, ref, []) for tag, ref in [("v0", args.v0_ref), ("v1", args.v1_ref)])
    for phase, tag, _, _ in phases:
        if (output / phase / f"v3_{args.team}_{phase}" / tag).exists():
            parser.error(f"{phase}/{tag} already exists; choose a different --out")
    output.mkdir(parents=True, exist_ok=True)
    custom_copy = output / "counterexamples.json"
    if args.phase in ("custom", "all"):
        shutil.copyfile(args.custom.resolve(), custom_copy)
    with tempfile.TemporaryDirectory(prefix="genai-p2-") as temp:
        for phase, tag, ref, extra in phases:
            snapshot = Path(temp) / f"{phase}_{tag}"
            snapshot.mkdir()
            data = subprocess.check_output(["git", "archive", ref], cwd=root)
            with tarfile.open(fileobj=io.BytesIO(data)) as archive:
                archive.extractall(snapshot, filter="data")
            if (root / ".env").exists():
                shutil.copyfile(root / ".env", snapshot / ".env")
                (snapshot / ".env").chmod(0o600)
            if phase == "custom":
                extra = ["--custom", str(custom_copy)]
            logs = output / "logs"
            logs.mkdir(exist_ok=True)
            status = output / "measurement_status.json"
            status.write_text(json.dumps({"phase": phase, "version": tag, "status": "running"}))
            command = [sys.executable, "-u", "-c", WRAPPER, "--variant", "3", "--team", args.team,
                       "--agent", "both", "--tag", tag, "--no-cache", "--out", str(output / phase), *extra]
            print(f"Starting {phase}/{tag} from {ref}", flush=True)
            with (logs / f"{phase}_{tag}.log").open("w") as log:
                result = subprocess.run(command, cwd=snapshot, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                status.write_text(json.dumps({"phase": phase, "version": tag, "status": "failed"}))
                return result.returncode
        status.write_text(json.dumps({"status": "complete", "phase": args.phase}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
