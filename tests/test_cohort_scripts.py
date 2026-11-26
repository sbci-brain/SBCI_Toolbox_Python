"""The scripts beside the notebooks, on made-up subjects and tables.

``scripts/check_hcp_ya.py`` gives each subject its own sex. Every id here is made up; no
HCP data is read.
"""

import sys
from pathlib import Path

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
