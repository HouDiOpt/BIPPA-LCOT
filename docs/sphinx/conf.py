from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

project = "BIPPA"
extensions = ["sphinx.ext.autodoc", "myst_parser"]
html_theme = "furo"
