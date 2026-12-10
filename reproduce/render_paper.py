"""Build the paper tables (1-6), the detailed-results tables (S1-S7) and 5 figures."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
RECORDS = ROOT / "records"
TABLES = [
    ("tab_cpu.tex", "cpu"), ("tab_gpu.tex", "gpu"),
    ("tab_ot_badmm.tex", "ot-badmm"), ("tab_behaviour.tex", "behaviour"),
    ("tab_all.tex", "all-cpu"), ("tab_all.tex", "all-gpu"),
    ("tab_ot_all.tex", "ot-all-cpu"), ("tab_ot_all.tex", "ot-all-gpu"),
    ("tab_ot_grid.tex", "ot-grid"), ("tab_ot_grid.tex", "ot-screen"),
    ("tab_screen.tex", "screen"),
]


def extract_table(path: Path, label: str) -> str:
    content = path.read_text(encoding="utf-8")
    preamble = "".join(
        line + "\n" for line in content.splitlines()[:2]
        if line.startswith(("%", r"\providecommand"))
    )
    blocks = re.findall(
        r"\\begingroup.*?\\endgroup|\\begin\{table\}.*?\\end\{table\}", content, re.S
    )
    matches = [block for block in blocks if rf"\label{{tab:{label}}}" in block]
    if len(matches) != 1:
        raise ValueError(f"Expected one table labeled tab:{label} in {path}")
    return preamble + matches[0] + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("out/paper"))
    parser.add_argument("--record-log", type=Path, help="append the archived record IDs used by the renderers")
    args = parser.parse_args()
    if shutil.which("pdflatex") is None:
        parser.error("install pdflatex with TikZ, standalone and the standard LaTeX packages")

    output = args.output.resolve()
    numbered_tables, figures = output / "tables", output / "figures"
    numbered_tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix="bippa-paper-") as workdir:
        work = Path(workdir)
        env = dict(os.environ)
        if args.record_log is not None:
            env["BIPPA_RENDER_RECORD_LOG"] = str(args.record_log.resolve())
        env.setdefault("MPLCONFIGDIR", str(work / "matplotlib"))

        def run_python(file: Path, *arguments: Path) -> None:
            subprocess.run([sys.executable, str(file), *map(str, arguments)], env=env, check=True)

        raw = work / "tables"
        run_python(ROOT / "render_tables.py", raw)
        for name in ("table-01.tex", "table-02.tex"):
            shutil.copyfile(ROOT / "paper" / name, numbered_tables / name)
        names = [f"{n:02}" for n in range(3, 7)] + [f"S{n}" for n in range(1, 8)]
        for name, (file, label) in zip(names, TABLES):
            (numbered_tables / f"table-{name}.tex").write_text(
                extract_table(raw / file, label), encoding="utf-8"
            )

        run_python(ROOT / "tables/make_fig_identification.py", RECORDS / "identification",
                   figures / "figure-02.pdf")
        for name in ("flowchart.tex", "algorithm_flow.tex"):
            shutil.copyfile(ROOT / "paper" / name, work / name)
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "flowchart.tex"],
            cwd=work, check=True, stdout=subprocess.DEVNULL,
        )
        shutil.copyfile(work / "flowchart.pdf", figures / "figure-01.pdf")
        run_python(
            ROOT / "tables/plot_lcot_profile.py",
            RECORDS / "comparators_classes_BD.json",
            RECORDS / "bippa_classes_BD.json",
            RECORDS / "comparators_class_A.json",
            RECORDS / "bippa_class_A.json",
            figures / "figure-03.pdf",
        )
        run_python(
            ROOT / "tables/plot_lcot_phases.py",
            RECORDS / "phases_classes_BD.json",
            figures / "figure-04.pdf",
            RECORDS / "phases_class_A.json",
        )
        shutil.copyfile(raw / "eta_steps.pdf", figures / "figure-05.pdf")

    print(f"Paper assets written to {output}")


if __name__ == "__main__":
    main()
