"""The notebooks' code where it was fixed, run here cell by cell on no data, and their outputs.

No notebook accepts the HCP's terms, and 01's and 02's download line stops with the
package's refusal where no person has accepted them (F1). 03 runs past section 5 without
prediction.ipynb beside it (A7-04), its fresh fit counts cores where os.sched_getaffinity
is missing (A7-12), and its section 7 runs when no intracranial volume is implausible. No
saved output holds a home folder (A7-06), and every notebook ends with a run-information
cell, saved empty, that prints sbci's version and commit, Python and the date, and no path
(A7-13).
"""

import base64
import contextlib
import io
import json
import re
import types
from pathlib import Path

import pytest

import sbci

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"


NAMES = ("01_explore", "02_coupling", "03_cohort", "reliability", "prediction")


def code(name):
    """The source of each code cell of ``notebooks/<name>.ipynb``, in order."""
    book = json.loads((NOTEBOOKS / f"{name}.ipynb").read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"]


#: What accepts the HCP's terms in code: the switch, in Python or on a command line, or a call.
ACCEPTS_TERMS = re.compile(r"accept_terms\s*=\s*True|--accept-terms|\baccept_terms\(")


@pytest.mark.parametrize("name", NAMES)
def test_no_notebook_accepts_the_hcp_terms(name):
    """01 and 02 passed accept_terms=True, accepting the terms for whoever ran them (F1)."""
    lines = [line.strip() for text in code(name) for line in text.splitlines()]
    assert [line for line in lines if ACCEPTS_TERMS.search(line)] == []


@pytest.mark.parametrize("name", ["01_explore", "02_coupling"])
def test_the_download_line_stops_where_no_person_has_accepted_the_terms(
    name, tmp_path, monkeypatch
):
    """Run as the notebook runs it, the line stops with the package's refusal (F1).

    It runs in a folder of its own, with a configuration that holds no acceptance, and only
    once it is seen to accept nothing; the fetcher it is given fails the test if a single
    file is asked for, and with a fetcher nothing reaches the network.
    """
    from sbci import download

    line = next(
        x for text in code(name) for x in text.splitlines() if x.startswith("paths = fetch_cohort(")
    )
    assert "accept_terms" not in line
    monkeypatch.setenv("SBCI_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.chdir(tmp_path)
    assert not download.terms_accepted("hcp-ya")

    def forbidden(*_args, **_kwargs):
        pytest.fail("a file was asked for")

    def fetch_cohort(*args, **kwargs):
        return download.fetch_cohort(*args, fetcher=forbidden, **kwargs)

    with pytest.raises(download.TermsNotAccepted, match="A person must accept them"):
        exec(line, {"fetch_cohort": fetch_cohort})
    assert not (tmp_path / "hcp-ya").exists() and not (tmp_path / "config").exists()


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


def test_cohort_section_7_runs_when_no_volume_is_implausible():
    """The head-size screen raised when no volume was implausible; it prints as saved otherwise.

    It printed the range of the implausible volumes with min() and max(), which raise on
    an empty selection.
    """
    import re

    import numpy as np

    section = next(text for text in code("03_cohort") if "implausible = " in text)
    block = section.split("\nindependent = ")[0]  # the head-size screen
    namespace = {"np": np, "HEAD_SIZE_IN": True, "volume": np.array([1.40, 1.45, 1.70, 1.75]),
                 "values": {"sex": np.array([1.0, 1.0, 0.0, 0.0])}}  # fmt: skip
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(block, namespace)
    assert printed.getvalue() == (
        "0 intracranial volumes lie beyond three standard deviations of their sex's mean, "
        "0 below it\n"
    )
    # twenty of each sex around 1.47 and 1.71 L, and one woman far below
    rng = np.random.default_rng(0)
    women, men = 1.47 + 0.01 * rng.standard_normal(20), 1.71 + 0.01 * rng.standard_normal(20)
    namespace.update(volume=np.concatenate([women, [0.83], men]),
                     values={"sex": np.repeat([1.0, 0.0], [21, 20])})  # fmt: skip
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(block, namespace)
    pattern = (
        r"(\d+) intracranial volumes lie beyond three standard deviations of their sex's mean, "
        r"(\d+) below it, from (\d\.\d\d) to (\d\.\d\d) L\n"
    )
    assert re.fullmatch(pattern, printed.getvalue()).groups() == ("1", "1", "0.83", "0.83")
    book = json.loads((NOTEBOOKS / "03_cohort.ipynb").read_text(encoding="utf-8"))
    cell = next(c for c in book["cells"] if "implausible = " in "".join(c["source"]))
    saved = "".join("".join(o.get("text", "")) for o in cell["outputs"] if "text" in o)
    assert re.fullmatch(pattern, saved.splitlines()[0] + "\n")  # the saved run's line, same form


# A home folder on a Mac, a Linux machine or the cluster, or the cluster's own storage.
HOME = re.compile(r"/Users/[^/\s]+|/home/[^/\s]+|/nas/|/work/users/|/overflow/|/hickory/|/proj/")


def output_texts(cell):
    """Every text a cell's saved outputs hold: streams, text and JSON data, PNG text chunks."""
    for output in cell.get("outputs", []):
        yield "".join(output.get("text", []))
        for kind, value in output.get("data", {}).items():
            if kind.startswith("text") or kind.endswith("json"):
                yield "".join(value) if isinstance(value, list) else str(value)
            elif kind == "image/png":
                chunks = re.findall(rb"tEXt([^\x00]+)\x00([^\x00]{0,400})", base64.b64decode(value))
                yield " ".join(b.decode("latin-1") for _, b in chunks)
        yield "\n".join(output.get("traceback", []))


@pytest.mark.parametrize("name", NAMES)
def test_no_saved_output_holds_a_home_folder(name):
    book = json.loads((NOTEBOOKS / f"{name}.ipynb").read_text(encoding="utf-8"))
    found = [line.strip() for cell in book["cells"] for text in output_texts(cell)
             for line in text.splitlines() if HOME.search(line)]  # fmt: skip
    assert found == []


def run_information(name):
    """The notebook's last cell, which must be the run-information cell, saved empty."""
    book = json.loads((NOTEBOOKS / f"{name}.ipynb").read_text(encoding="utf-8"))
    cell = book["cells"][-1]
    assert cell["cell_type"] == "code" and "def run_information" in "".join(cell["source"])
    assert cell["outputs"] == [] and cell["execution_count"] is None
    return "".join(cell["source"])


@pytest.mark.parametrize("name", NAMES)
def test_every_notebook_ends_with_its_run_information(name):
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(compile(run_information(name), f"<{name} run information>", "exec"), {})
    line = printed.getvalue().strip()
    # the version, a commit or "unknown", Python and the date: nothing else, so no path or name
    assert re.fullmatch(
        rf"sbci {re.escape(sbci.__version__)}, "
        r"commit (?:[0-9a-f]{12}(?:, with changes not committed)?|unknown); "
        r"Python [\w.+]+; \d{4}-\d{2}-\d{2}",
        line,
    )


def test_the_run_information_takes_pips_commit_only_for_the_copy_imported(monkeypatch):
    """A git install's record names the commit; another copy imported over it does not."""
    import importlib.metadata

    namespace = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(run_information("01_explore"), namespace)
    commit = "0123456789abcdef0123456789abcdef01234567"
    record = {"url": "https://example.org/someone/SBCI_Toolbox_Python.git",
              "vcs_info": {"vcs": "git", "commit_id": commit}}  # fmt: skip

    class Installed:
        def __init__(self, where):
            self.where = Path(where)

        def locate_file(self, path):
            return self.where / path

        def read_text(self, filename):
            return json.dumps(record) if filename == "direct_url.json" else None

    here = Path(sbci.__file__).resolve().parents[1]  # the folder sbci is imported from
    monkeypatch.setattr(importlib.metadata, "distribution", lambda name: Installed(here))
    line = namespace["run_information"]()
    assert f"commit {commit[:12]};" in line and "example.org" not in line and "someone" not in line
    elsewhere = here.parent / "another-site-packages"
    monkeypatch.setattr(importlib.metadata, "distribution", lambda name: Installed(elsewhere))
    assert commit[:12] not in namespace["run_information"]()
