"""The notebooks' code where it was fixed: run here cell by cell, on no data.

03 runs past section 5 without prediction.ipynb beside it (A7-04).
"""

import contextlib
import io
import json
from pathlib import Path

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"


def code(name):
    """The source of each code cell of ``notebooks/<name>.ipynb``, in order."""
    book = json.loads((NOTEBOOKS / f"{name}.ipynb").read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"]


def test_cohort_runs_past_section_5_without_prediction_beside_it(tmp_path, monkeypatch):
    """Run in a folder of its own, section 5 raised FileNotFoundError and 6 and 7 never ran."""
    texts = code("03_cohort")
    line = next(x for x in texts[0].splitlines() if x.startswith("PREDICTION ="))
    section = next(text for text in texts if "open(PREDICTION)" in text)
    monkeypatch.chdir(tmp_path)  # a folder holding no prediction.ipynb
    namespace = {"Path": Path, "json": json}
    exec(line, namespace)
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(section, namespace)
    assert "set PREDICTION in the first cell" in printed.getvalue()
    # where it is, the section prints its saved results, as the notebook saved them
    namespace["PREDICTION"] = NOTEBOOKS / "prediction.ipynb"
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(section, namespace)
    book = json.loads((NOTEBOOKS / "03_cohort.ipynb").read_text(encoding="utf-8"))
    cell = next(c for c in book["cells"] if "open(PREDICTION)" in "".join(c["source"]))
    saved = "".join("".join(o.get("text", "")) for o in cell["outputs"] if "text" in o)
    assert printed.getvalue().splitlines()[1:] == saved.splitlines()[1:] != []
