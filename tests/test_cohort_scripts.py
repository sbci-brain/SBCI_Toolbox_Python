"""The scripts beside the notebooks, on made-up subjects and tables.

``scripts/check_hcp_ya.py`` gives each subject its own sex; ``scripts/prediction_data.py``
draws its sample only from subjects with an SC file; ``scripts/make_cohort_tables.py``
builds the cohort's four tables from HCP-like exports, printing counts only; and
``scripts/reliability_data.py draw`` draws the reliability sample with a seed. Every id here
is made up; no HCP data is read.
"""

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import make_cohort_tables as tables  # noqa: E402

SUBJECTS = [f"S{k:02d}" for k in range(1, 13)]  # made-up ids, never an HCP one
RUNS = ("REST1_LR", "REST1_RL", "REST2_LR", "REST2_RL")


def rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture
def root(tmp_path):
    """A root whose full/data holds SC files of S01 to S10 (S11 and S12 have none)."""
    folder = tmp_path / "root"
    (folder / "full" / "data").mkdir(parents=True)
    for subject in SUBJECTS[:10]:
        (folder / "full" / "data" / f"sub-{subject}_sc.h5").write_bytes(b"")
    return folder


@pytest.fixture
def exports(tmp_path):
    """HCP-like exports with the HCP's column names, for S01 to S12 and more."""
    hcp = tmp_path / "hcp"
    hcp.mkdir()
    with open(hcp / "unrestricted.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Subject", "Release", "Gender", "Age", "PMAT24_A_CR", "PMAT24_A_SI"])
        for k, subject in enumerate(SUBJECTS):
            score = "" if k == 3 else str(10 + k)  # S04 has no score
            writer.writerow([subject, "S1200", "FM"[k % 2], "26-30", score, "0"])
    with open(hcp / "restricted.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Subject", "Age_in_Yrs", "Family_ID", "Mother_ID"])
        for k, subject in enumerate(SUBJECTS):
            writer.writerow([subject, "27", f"fam{k // 2}", f"m{k // 2}"])  # pairs of siblings
    for k, subject in enumerate(SUBJECTS):
        stats = hcp / subject / "T1w" / subject / "stats"
        stats.mkdir(parents=True)
        if k != 1:  # S02 has no aseg.stats
            (stats / "aseg.stats").write_text(
                "# Title Segmentation Statistics\n"
                "# Measure BrainSeg, BrainSegVol, Brain Segmentation Volume, 1200000.0, mm^3\n"
                "# Measure EstimatedTotalIntraCranialVol, eTIV, Estimated Total Intracranial "
                f"Volume, {1_500_000.0 + 1000 * k:.6f}, mm^3\n"
            )
        for j, run in enumerate(RUNS):
            if k == 2 and run == "REST2_RL":  # S03 misses a run
                continue
            results = hcp / subject / "MNINonLinear" / "Results" / f"rfMRI_{run}"
            results.mkdir(parents=True)
            (results / "Movement_RelativeRMS_mean.txt").write_text(f"{0.05 + 0.01 * j + k / 100}\n")
    return hcp


def test_check_hcp_ya_takes_each_subjects_sex_by_id_not_by_row(tmp_path):
    import check_hcp_ya

    from sbci.download import _write_manifest_copy

    # The package's own manifest writer, on a made-up index: eleven tutorial subjects and
    # one more whose file an earlier download left in the folder, listed first.
    entries = [
        {"subject": f"sub-T{k:02d}", "sex": "FM"[k % 3 == 0], "age_bin": "26-30",
         "tutorial": True, "files": {"sc": {"bytes": 1}, "fc": {"bytes": 1}}}
        for k in range(11)
    ]  # fmt: skip
    extra = {"subject": "sub-A00", "sex": "M", "age_bin": "22-25", "tutorial": False,
             "files": {"sc": {"bytes": 1}, "fc": {"bytes": 1}}}  # fmt: skip
    index = {"subjects": [extra, *entries]}
    verified = {tmp_path / f"{e['subject']}_{m}.h5": True for e in entries for m in ("sc", "fc")}
    verified[tmp_path / "sub-A00_sc.h5"] = True
    _write_manifest_copy(index, tmp_path, lambda line: None, verified)
    assert len((tmp_path / "manifest.csv").read_text().splitlines()) == 13  # 12 rows
    paths = [tmp_path / f"{e['subject']}_sc.h5" for e in entries]
    female = check_hcp_ya.female_by_subject(tmp_path / "manifest.csv", paths)
    assert female.shape == (11,)
    assert female.tolist() == [float(e["sex"] == "F") for e in entries]


def prediction_root(root, monkeypatch, scored, with_sc, seed=0):
    """A made-up data root for prediction_data.sample(), its paths pointed at it.

    The traits table lists ``scored``, each with a score, in families of one to four;
    ``full/data`` holds the SC files of ``with_sc``.
    """
    import prediction_data

    rng = np.random.default_rng(seed)
    (root / "full" / "data").mkdir(parents=True)
    (root / "restricted").mkdir()
    for subject in with_sc:
        (root / "full" / "data" / f"{subject}_sc.h5").write_bytes(b"")
    order = rng.permutation(len(scored))
    family, start, f = {}, 0, 0
    while start < len(scored):  # families of one to four, mixing subjects with and without SC
        size = int(rng.integers(1, 5))
        for k in order[start : start + size]:
            family[scored[k]] = f"family{f}"
        start, f = start + size, f + 1
    with open(root / "open_access_traits.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["subject", "sex", "age_bin", "fluid_intelligence_pmat24"])
        writer.writerows([s, "F", "26-30", "17"] for s in scored)
    with open(root / "restricted" / "families.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["subject", "group"])
        writer.writerows([s, family[s]] for s in scored)
    monkeypatch.setattr(prediction_data, "ROOT", root)
    monkeypatch.setattr(prediction_data, "SC", root / "full" / "data")
    monkeypatch.setattr(prediction_data, "OUT", root / "prediction")
    return prediction_data


def test_the_prediction_sample_draws_only_subjects_with_an_sc_file(tmp_path, monkeypatch, capsys):
    released = [f"sub-R{k:04d}" for k in range(946)]  # made-up ids, as A7's check made them
    others = [f"sub-U{k:04d}" for k in range(260)]  # in the traits table, with no connectome
    module = prediction_root(tmp_path, monkeypatch, released + others, released)
    module.sample()
    drawn = [s for s, _ in module.read_sample()]
    assert len(drawn) >= module.SIZE
    assert not [s for s in drawn if s.startswith("sub-U")]  # none without a connectome
    assert "260 subjects with a score but no SC file were not drawn" in capsys.readouterr().out


def test_subjects_without_an_sc_file_leave_the_draw_as_it_was(tmp_path, monkeypatch):
    # The draw from a table of subjects that all have a file -- the lab's, whose subjects all
    # do -- is the code's draw before the filter; listing more subjects, with no file, in the
    # same families and in families of their own, must not move it.
    released = [f"sub-R{k:04d}" for k in range(600)]
    module = prediction_root(tmp_path / "lab", monkeypatch, released, released)
    module.sample()
    lab = (tmp_path / "lab" / "prediction" / "sample.csv").read_text()
    with open(tmp_path / "lab" / "restricted" / "families.csv", newline="") as handle:
        family = {row["subject"]: row["group"] for row in csv.DictReader(handle)}
    wider = tmp_path / "wider"
    prediction_root(wider, monkeypatch, released, released)  # the same table and families
    with open(wider / "restricted" / "families.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["subject", "group"])
        writer.writerows(family.items())
        writer.writerows([f"sub-U{k:04d}", family[released[k]]] for k in range(0, 600, 7))
        writer.writerows([f"sub-V{k:04d}", f"new{k // 2}"] for k in range(40))
    with open(wider / "open_access_traits.csv", "a", newline="") as handle:
        csv.writer(handle).writerows(
            [s, "M", "22-25", "20"]
            for s in [f"sub-U{k:04d}" for k in range(0, 600, 7)]
            + [f"sub-V{k:04d}" for k in range(40)]
        )
    module.sample()
    assert (wider / "prediction" / "sample.csv").read_text() == lab


def test_the_four_tables_from_the_hcps_exports(root, exports, capsys):
    pattern = str(exports / "{id}" / "T1w" / "{id}" / "stats" / "aseg.stats")
    motion = str(exports / "{id}" / "MNINonLinear" / "Results" / "rfMRI_{run}")
    tables.main(
        [
            "--root", str(root),
            "--unrestricted", str(exports / "unrestricted.csv"),
            "--restricted", str(exports / "restricted.csv"),
            "--aseg", pattern,
            "--motion", motion + "/Movement_RelativeRMS_mean.txt",
        ]
    )  # fmt: skip
    traits = rows(root / "open_access_traits.csv")
    assert list(traits[0]) == ["subject", "sex", "age_bin", "fluid_intelligence_pmat24"]
    assert [r["subject"] for r in traits] == [f"sub-{s}" for s in SUBJECTS[:10]]  # full/data's
    assert traits[0] == {"subject": "sub-S01", "sex": "F", "age_bin": "26-30",
                         "fluid_intelligence_pmat24": "10"}  # fmt: skip
    assert traits[3]["fluid_intelligence_pmat24"] == ""  # no score: an empty cell
    heads = rows(root / "head_size.csv")
    assert list(heads[0]) == ["subject", "intracranial volume"]
    assert len(heads) == 9 and "sub-S02" not in {r["subject"] for r in heads}
    assert float(heads[0]["intracranial volume"]) == pytest.approx(1.5)  # mm^3 to litres
    moved = rows(root / "fc" / "covariates.csv")
    assert list(moved[0]) == ["subject", "head motion"]
    assert len(moved) == 9 and "sub-S03" not in {r["subject"] for r in moved}
    assert float(moved[0]["head motion"]) == pytest.approx(0.065)  # the four runs' mean
    families = rows(root / "restricted" / "families.csv")
    assert list(families[0]) == ["subject", "group"] and len(families) == 10
    printed = capsys.readouterr().out
    for value in [*SUBJECTS, "fam0", "1.5", "0.065"]:
        assert value not in printed  # counts only: no id, no family, no value
    assert "10 subjects in 5 families" in printed


def test_release_takes_the_packages_index(root, exports, monkeypatch):
    import sbci.download

    index = {"subjects": [{"subject": f"sub-{s}"} for s in SUBJECTS]}
    monkeypatch.setattr(sbci.download, "load_manifest", lambda cohort: index)
    tables.main(
        ["--root", str(root), "--release", "--unrestricted", str(exports / "unrestricted.csv")]
    )
    assert len(rows(root / "open_access_traits.csv")) == 12


def test_restricted_data_is_never_written_into_the_repository(exports, monkeypatch):
    inside = Path(tables.__file__).resolve().parents[1] / "a-data-root-inside-the-checkout"
    monkeypatch.setattr(tables, "kept_subjects", lambda root, release: ["sub-S01"])
    with pytest.raises(SystemExit, match="restricted HCP data must stay out"):
        tables.main(["--root", str(inside), "--restricted", str(exports / "restricted.csv")])
    assert not inside.exists()


def test_a_table_without_the_hcps_columns_is_refused(root, tmp_path):
    other = tmp_path / "other.csv"
    other.write_text("Subject,Sex\nS01,F\n")
    with pytest.raises(SystemExit, match="no column Gender, Age, PMAT24_A_CR"):
        tables.main(["--root", str(root), "--unrestricted", str(other)])


def test_the_reliability_draw_is_seeded_and_keeps_the_basis_out_of_split_families(
    root, monkeypatch, capsys
):
    import reliability_data as data

    import sbci.io

    candidates = [f"sub-D{k:03d}" for k in range(130)]  # made-up ids
    for subject in candidates:
        (root / "full" / "data" / f"{subject}_sc.h5").write_bytes(b"")
    (root / "fc" / "data").mkdir(parents=True)
    for subject in candidates:
        (root / "fc" / "data" / f"{subject}_fc.h5").write_bytes(b"")
    runs = {f"sub-D{k:03d}": list(RUNS if k % 10 else RUNS[:3]) for k in range(130)}

    def header(path):
        return {"metadata": {"fc_runs": runs[Path(path).name.removesuffix("_fc.h5")]}}

    monkeypatch.setattr(sbci.io, "read_header", header)
    (root / "restricted").mkdir()
    with open(root / "restricted" / "families.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["subject", "group"])
        for k, subject in enumerate(candidates):
            writer.writerow([subject, f"f{k // 2}"])  # pairs of siblings
    monkeypatch.setattr(data, "ROOT", root)
    monkeypatch.setattr(data, "SC", root / "full" / "data")
    data.draw(seed=7)
    manifest = root / "reliability" / "manifest.csv"
    first = manifest.read_text().splitlines()
    assert first[0] == "subject" and len(first) == 101 and len(set(first[1:])) == 100
    assert all(runs[s] == list(RUNS) for s in first[1:])  # all four runs, every one
    family = {s: f"f{k // 2}" for k, s in enumerate(candidates)}
    split = {family[s] for s in first[1:31]}
    assert not split & {family[s] for s in first[31:61]}  # the basis: other families
    assert data.sample() == first[1:31] and data.others() == first[31:61]  # what split reads
    printed = capsys.readouterr().out
    assert "D0" not in printed and "f1" not in printed  # counts only
    assert "13 more have fewer runs" in printed and "0 share a family" in printed
    with pytest.raises(SystemExit, match="--force replaces it"):
        data.draw(seed=7)
    data.draw(seed=7, force=True)
    assert manifest.read_text().splitlines() == first  # the seed fixes the draw
    data.draw(seed=8, force=True)
    assert manifest.read_text().splitlines() != first
