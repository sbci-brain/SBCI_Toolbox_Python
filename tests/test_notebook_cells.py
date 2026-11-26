"""The notebooks' code where it was fixed: run here cell by cell, on no data.

03 runs past section 5 without prediction.ipynb beside it (A7-04), and its fresh fit counts
cores where os.sched_getaffinity is missing (A7-12).
"""

import contextlib
import io
import json
import types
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


def test_the_fresh_fit_counts_cores_without_sched_getaffinity():
    """The fresh fit's count of cores stopped on macOS, which has no os.sched_getaffinity."""
    section = next(text for text in code("03_cohort") if "threadpool_limits" in text)
    line = next(x.strip() for x in section.splitlines()
                if "sched_getaffinity" in x and not x.strip().startswith("#"))  # fmt: skip
    assert line.startswith("cores =")
    macos = types.SimpleNamespace(cpu_count=lambda: 6)  # an os without sched_getaffinity
    namespace = {"os": macos}
    exec(line, namespace)
    assert namespace["cores"] == 6
    linux = types.SimpleNamespace(cpu_count=lambda: 6, sched_getaffinity=lambda pid: {0, 1, 2})
    namespace = {"os": linux}  # where it is, the cores the job may use, as before
    exec(line, namespace)
    assert namespace["cores"] == 3
