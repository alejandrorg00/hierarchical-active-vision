from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parents[1]


def test_check_notebooks_are_valid():
    for name in ["nb_check_online.ipynb", "nb_check_td.ipynb"]:
        notebook = nbformat.read(ROOT / name, as_version=4)
        nbformat.validate(notebook)
