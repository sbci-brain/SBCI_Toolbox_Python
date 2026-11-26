"""scripts/hcp_figures.py's command line: a flag it does not know stops it before any work.

The full run takes hours and writes into the directory it is given, docs/figures for the
documentation's; a misspelt flag that was ignored started that run, and so did a flag of
--full-cohort given without it.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
hcp_figures = pytest.importorskip("hcp_figures")


def test_a_misspelt_flag_stops_before_anything_is_written(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "cohort").mkdir()
    with pytest.raises(SystemExit) as stopped:
        hcp_figures.main(["cohort", "figures", "--skip-cohrt"])
    assert stopped.value.code == 2
    assert "unrecognized arguments: --skip-cohrt" in capsys.readouterr().err
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cohort"]  # no figures folder


def test_the_flags_parse_as_before():
    args = hcp_figures.parse(
        ["hcp-ya", "out", "--skip-cohort", "--no-conseal", "--anatomy", "a", "--device", "gpu"]
    )
    assert args.cohort == Path("hcp-ya") and args.out == Path("out")
    assert args.skip_cohort and args.no_conseal and not args.only_cohort
    assert args.anatomy == Path("a") and args.device == "gpu" and args.dataset is None
    full = hcp_figures.parse(
        ["x", "out", "--full-cohort", "d", "--traits", "t.csv", "--rank", "4", "--groups", "g"]
    )
    assert full.full_cohort == Path("d") and full.traits == Path("t.csv")
    assert full.rank == 4 and full.candidates == 1 and full.groups == Path("g")
    assert full.covariates is None and full.full_fc is None


def test_full_cohort_without_traits_is_refused():
    with pytest.raises(SystemExit) as stopped:
        hcp_figures.parse(["x", "out", "--full-cohort", "d"])
    assert stopped.value.code == 2


@pytest.mark.parametrize(
    "flags",
    [["--skip"], ["--only-c"], ["--no-con"], ["--full-coh", "d", "--traits", "t.csv"]],
)
def test_a_flag_is_taken_whole_not_abbreviated(flags):
    with pytest.raises(SystemExit) as stopped:
        hcp_figures.parse(["x", "out", *flags])
    assert stopped.value.code == 2


@pytest.mark.parametrize(
    "flags",
    [
        ["--full-fc", "fc"],
        ["--traits", "t.csv"],
        ["--rank", "4"],
        ["--groups", "g", "--covariates", "c"],
    ],
)
def test_a_flag_of_full_cohort_without_it_is_refused(flags, capsys):
    with pytest.raises(SystemExit) as stopped:
        hcp_figures.parse(["x", "out", *flags])
    assert stopped.value.code == 2
    assert "only go with --full-cohort" in capsys.readouterr().err
