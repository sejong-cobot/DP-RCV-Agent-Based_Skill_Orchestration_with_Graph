"""Supervise a warehouse process and preserve its actual shutdown status."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--timeout-seconds", type=float, default=7200,
                    help="External process deadline, including renderer shutdown")
args, options = parser.parse_known_args()
if args.timeout_seconds <= 0:
    parser.error("--timeout-seconds must be positive")
output = args.output.resolve()
output.mkdir(parents=True, exist_ok=True)
(output / "process_status.json").unlink(missing_ok=True)
command = [
    str(ROOT / ".venv-isaac/bin/python"),
    str(HERE / "run.py"),
    "--output",
    str(output),
    *options,
]
started = time.monotonic()
termination_reason = None
with (output / "run.log").open("w") as log:
    process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True)
    with (output / "run.log").open() as reader:
        while process.poll() is None:
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
            recent = reader.read()
            fatal = next((message for message in (
                "VkResult: ERROR_OUT_OF_DEVICE_MEMORY", "[crash] A crash has occurred.",
            ) if message in recent), None)
            if fatal:
                termination_reason = f"Native fatal error: {fatal}"
            elif time.monotonic() - started > args.timeout_seconds:
                termination_reason = "External process deadline exceeded"
            if termination_reason and process.poll() is None:
                # Only this launch's isolated process group, including its worker.
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                break
status = {
    "command": command,
    "returncode": process.returncode,
    "clean_exit": process.returncode == 0 and termination_reason is None,
    "termination_reason": termination_reason,
    "timeout_seconds": args.timeout_seconds,
    "wall_seconds": time.monotonic() - started,
    "log": "run.log",
    "scope": "Observed by an external parent after Isaac exits; separate from policy/physics success",
}
(output / "process_status.json").write_text(json.dumps(status, indent=2) + "\n")
print(json.dumps(status), flush=True)
sys.exit(0 if status["clean_exit"] else 1)
