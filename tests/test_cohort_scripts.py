"""The scripts beside the notebooks, on made-up subjects and tables.

``scripts/check_hcp_ya.py`` gives each subject its own sex; ``scripts/prediction_data.py``
draws its sample only from subjects with an SC file. Every id here is made up; no HCP data
is read.
"""

import csv
import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))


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
