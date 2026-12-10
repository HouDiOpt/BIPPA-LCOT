"""Run the independent original-coordinate evaluator in a clean process."""

import os
from pathlib import Path
import sys


bundled = Path(__file__).resolve().parents[2] / "reproduce/benchmark/audit_point.py"
script = Path(os.environ.get("BIPPA_AUDIT_SCRIPT", bundled))
if not script.is_file():
    sys.exit(f"Benchmark audit script unavailable at {script}. Set BIPPA_AUDIT_SCRIPT to the bundled audit_point.py.")
os.execv(sys.executable, [sys.executable, str(script), *sys.argv[1:]])
