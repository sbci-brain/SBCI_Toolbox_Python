"""What the package says about installing itself, and how it and CI are checked.

The install advice of every message names the repository, since the package is not on
PyPI; every command's help says what it does; the audit never accepts the HCP's terms;
the sdist's config says what the build does; CI's minimum-versions job pins exactly the
minimums pyproject.toml declares, and its download, which accepts the HCP's terms as a
script does, runs in the repository alone, never for a fork.
"""

import ast
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


# --- the install advice ------------------------------------------------------------------


def _advice(extra):
    return (
        f'pip install "sbci[{extra}] @ git+https://github.com/sbci-brain/SBCI_Toolbox_Python.git"',
        f'pip install -e ".[{extra}]"',
    )


def test_each_missing_extra_names_the_repository_not_pypi(monkeypatch):
    """The advice named the package alone, which pip looks for on PyPI, where it is not."""
    from sbci import _device, plotting, render

    monkeypatch.setitem(sys.modules, "nilearn", None)  # each import then fails, as when missing
    monkeypatch.setitem(sys.modules, "pyvista", None)
    monkeypatch.setitem(sys.modules, "cupy", None)
    monkeypatch.setattr(_device, "_USABLE", None)
    for extra, attempt in (
        ("plotting", plotting._import_nilearn),
        ("render", render._import_pyvista),
        ("gpu", lambda: _device.check("gpu")),
    ):
        with pytest.raises(ImportError) as raised:
            attempt()
        for command in _advice(extra):
            assert command in str(raised.value)
        assert f"'sbci[{extra}]'" not in str(raised.value)


#: ``pip install`` naming the package by its name alone, as PyPI would take it: quoted or
#: not, with or without extras, and not followed by `` @ git+``.
PYPI_FORM = re.compile(
    r"pip\s+install\s+(?:-\S+\s+)*['\"]?"
    + "sb"
    + r"ci(?:\[[^\]]*\])?(?!\[)(?!\s*@\s*git\+)(?![\w-])(?!\.\w)"
)


@pytest.mark.parametrize("folder", ["src", "tests"])
def test_no_install_advice_points_at_pypi(folder):
    """Docstrings, messages and tests: every ``pip install`` of the package names its source."""
    if not (ROOT / folder).is_dir():
        pytest.skip(f"no {folder}/ beside the tests")
    found = []
    for path in sorted((ROOT / folder).rglob("*.py")):
        if path.resolve() == Path(__file__).resolve():
            continue
        # a command broken over two lines of a docstring is one command
        text = " ".join(path.read_text(encoding="utf-8").split())
        found += [f"{path.relative_to(ROOT)}: {m.group(0)}" for m in PYPI_FORM.finditer(text)]
    assert not found


# --- the command line's help (A6-17) ------------------------------------------------------


@pytest.mark.parametrize(
    ("command", "words"),
    [
        ("download", ("tutorial's eleven subjects", "~/.config/sbci", "SHA-256")),
        ("basis", ("rdk and matern", "SHA-256", "smooth() does not need it")),
        ("validate", ("file format", "[PASS] or [FAIL]", "0 when all pass")),
        ("info", ("modality", "total mass", "1 for a file that cannot be read")),
        ("example", ("synthetic", "never use it for a claim about brains")),
        ("cohort", ("who is left out", "1 when it is refused")),
        ("atlases", ("region counts", "1 when no atlas matches")),
    ],
)
def test_each_command_says_what_it_does(command, words, capsys):
    """`sbci basis --help` and `sbci validate --help` printed usage and options only."""
    from sbci.cli import main

    with pytest.raises(SystemExit):
        main([command, "--help"])
    shown = " ".join(capsys.readouterr().out.split())
    for word in words:
        assert word in shown


# --- the audit never accepts the HCP terms (C1-04) -------------------------------------------


def test_the_audit_downloads_only_where_a_person_accepted_the_terms():
    """scripts/audit_api.py passed --accept-terms, recording an acceptance in ~/.config/sbci."""
    script = ROOT / "scripts" / "audit_api.py"
    if not script.is_file():
        pytest.skip("no scripts/ beside the tests")
    module = ast.parse(script.read_text(encoding="utf-8"))
    constants = {n.value for n in ast.walk(module) if isinstance(n, ast.Constant)}
    assert "--accept-terms" not in constants
    assert not any(isinstance(n, ast.keyword) and n.arg == "accept_terms" for n in ast.walk(module))
    guarded = [
        n for n in module.body if isinstance(n, ast.If) and "terms_accepted" in ast.unparse(n.test)
    ]
    assert len(guarded) == 1
    assert "check('sbci download hcp-ya', download)" in ast.unparse(guarded[0].body[0])
    assert "a person accepts them with `sbci download hcp-ya`" in ast.unparse(guarded[0].orelse[0])
    runs = [n for n in ast.walk(module) if isinstance(n, ast.Call) and "run" in ast.unparse(n.func)]
    assert any(
        "stdin=subprocess.DEVNULL" in ast.unparse(n) and "download" in ast.unparse(n) for n in runs
    )  # the command gets no terminal, so it can never ask
    assert "never accepts the HCP's terms" in " ".join((ast.get_docstring(module) or "").split())


# --- what the sdist leaves out (A6-20) --------------------------------------------------------


def test_the_sdist_excludes_only_what_hatchling_can_leave_out():
    """`exclude` listed .gitignore, which hatchling always puts in an sdist."""
    path = ROOT / "pyproject.toml"
    if not path.is_file():
        pytest.skip("no pyproject.toml beside the tests")
    text = path.read_text(encoding="utf-8")
    block = text.split("[tool.hatch.build.targets.sdist]\n", 1)[1]
    exclude = ast.literal_eval(re.match(r"exclude = (\[[^\]]*\])", block).group(1))
    assert ".gitignore" not in exclude
    assert {"docs/figures/*.png", "notebooks/*.ipynb", ".github"} <= set(exclude)
    assert ".gitignore itself is in the sdist" in " ".join(text.split())


# --- CI (A6-18) -----------------------------------------------------------------------------


def _requirements(*keys):
    """The requirement strings pyproject.toml lists under ``keys``.

    Read as the Python literals the arrays are, comments set aside, so the test runs on
    Python 3.10 too, which has no tomllib and which CI runs.
    """
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    found = []
    for key in keys:
        array = re.search(rf"^{key} = (\[[^\]]*\])", text, re.MULTILINE)
        found += ast.literal_eval(re.sub(r"#[^\n]*", "", array.group(1)))
    return found


def test_the_minimum_versions_ci_installs_are_the_declared_minimums():
    """The declared minimums were never installed; CI's pins must be exactly them."""
    if not (ROOT / ".github").is_dir():
        pytest.skip("no .github/ beside the tests (an sdist)")
    pins_file = ROOT / ".github" / "minimum-versions.txt"
    declared = {}
    for requirement in _requirements("dependencies", "plotting", "test"):
        name, minimum = re.fullmatch(r"([A-Za-z0-9_.-]+)>=([0-9.]+)", requirement).groups()
        declared[name.lower()] = minimum
    pins = {}
    for line in pins_file.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            name, version = line.split("==")
            pins[name.strip().lower()] = version.strip()
    assert pins == declared and len(pins) == 9
    workflow = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    assert "-c .github/minimum-versions.txt" in workflow


def test_ci_downloads_with_the_terms_accepted_in_this_repository_alone():
    """A fork's pull request, and a fork's own workflows, ran the download with --accept-terms.

    One job downloads and has the terms recorded as accepted, by the switch or by a call of
    accept_terms() (F1: its own step, since the test accepts nothing), and only here.
    """
    if not (ROOT / ".github").is_dir():
        pytest.skip("no .github/ beside the tests (an sdist)")
    path = ROOT / ".github" / "workflows" / "tests.yml"
    jobs = re.split(r"^  (?=[a-z][a-z-]*:\n)", path.read_text(encoding="utf-8"), flags=re.M)
    marks = ("SBCI_DOWNLOAD", "--accept-terms", "accept_terms")
    downloading = [job for job in jobs if any(mark in job for mark in marks)]
    assert len(downloading) == 1 and downloading[0].startswith("five-minute-start:")
    steps = downloading[0].split("\n    steps:\n", 1)[1]
    assert steps.index("accept_terms('hcp-ya'") < steps.index("SBCI_DOWNLOAD")  # then the test
    condition = downloading[0].split("\n    if: >-\n", 1)[1].split("runs-on:")[0]
    condition = " ".join(condition.split())
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    home = re.search(r'^Homepage = "https://github.com/([^"]+)"', pyproject, re.MULTILINE)
    assert condition == (
        f"github.repository == '{home.group(1)}' && (github.event_name != 'pull_request' || "
        "github.event.pull_request.head.repo.full_name == github.repository)"
    )
