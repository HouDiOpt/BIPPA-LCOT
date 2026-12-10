"""Regenerate numerical table data from the paper's archived results."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="destination for generated TeX files")
    parser.add_argument("--record-log", type=Path, help="append the archived record IDs used by the renderers")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output.resolve()
    root = Path(__file__).resolve().parent
    records = root / "records"
    tables = root / "tables"
    bd = records / "comparators_classes_BD.json"
    ot = records / "comparators_class_A.json"
    ours_bd = records / "bippa_classes_BD.json"
    ours_ot = records / "bippa_class_A.json"
    env = dict(os.environ)
    if args.record_log is not None:
        env["BIPPA_RENDER_RECORD_LOG"] = str(args.record_log.resolve())
    commands = [
        ("make_lcot_tables.py", bd, ours_bd, output, ot, ours_ot),
        ("make_lcot_ot_tables.py", ot, ours_ot, output, records / "grid_methods.json"),
        ("make_lcot_behaviour.py", records / "behaviour_classes_BD.json",
         output / "tab_behaviour.tex", output / "eta_steps.pdf",
         records / "behaviour_class_A.json", records / "residual_traces_class_A.json"),
    ]
    for script, *arguments in commands:
        subprocess.run([sys.executable, str(tables / script), *map(str, arguments)],
                       check=True, env=env)


if __name__ == "__main__":
    main()
