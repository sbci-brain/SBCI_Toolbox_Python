r"""The cohort's four tables, built from the HCP's own exports.

    python scripts/make_cohort_tables.py --root ROOT [--release] \
        [--unrestricted UNRESTRICTED.csv] [--restricted RESTRICTED.csv] \
        [--aseg 'HCP/{id}/T1w/{id}/stats/aseg.stats'] \
        [--motion 'HCP/{id}/MNINonLinear/Results/rfMRI_{run}/Movement_RelativeRMS_mean.txt']

``notebooks/03_cohort.ipynb``, ``scripts/prediction_data.py`` and the prediction and
reliability notebooks read four tables beside the connectomes, in the folder they name
``ROOT``. Each argument builds one of them in the folder ``--root`` names, with a row for
each subject that has an SC file in its ``full/data`` folder, or, with ``--release``, for
each of the 946 young adults of the release as the package's index lists them:

- ``--unrestricted``, the HCP's open-access table (one row a subject, ``Subject``,
  ``Gender``, ``Age`` and ``PMAT24_A_CR`` among its columns), gives
  ``open_access_traits.csv``: ``subject``, ``sex`` (``F`` or ``M``), ``age_bin`` (the
  HCP's band, ``22-25``, ``26-30``, ``31-35`` or ``36+``) and
  ``fluid_intelligence_pmat24``, the number of Penn Matrix Test items answered
  correctly, left empty where the HCP has none.
- ``--aseg``, FreeSurfer's ``aseg.stats`` of each subject, gives ``head_size.csv``:
  ``subject`` and ``intracranial volume``, the estimated total intracranial volume
  (``EstimatedTotalIntraCranialVol``) in litres.
- ``--motion``, the HCP's ``Movement_RelativeRMS_mean.txt`` of each resting-state run,
  gives ``fc/covariates.csv``: ``subject`` and ``head motion``, the mean of the four
  runs' values (REST1_LR, REST1_RL, REST2_LR and REST2_RL); a subject missing a run has
  no row.
- ``--restricted``, the HCP's restricted table (``Subject`` and ``Family_ID`` among its
  columns), gives ``restricted/families.csv``: ``subject`` and ``group``, its family.
  This is restricted HCP data, under the HCP's restricted data use terms: the table is
  written into ``--root`` only, never inside this repository, and no family is shown.

``{id}`` in a pattern is the bare HCP id and ``{run}`` the run. Subjects are written as
``sub-<id>``, sorted. The script prints counts only, never an id or a value; a subject
missing from a source is counted and has no row. The lab's own tables were made before
this script; the sources here are those the review of the notebooks traced them to, so a
table built here can be compared with the lab's (the notebooks print their counts, such
as 943 subjects with a score and 913 with head motion).
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from collections import Counter
from pathlib import Path

RUNS = ("REST1_LR", "REST1_RL", "REST2_LR", "REST2_RL")
BANDS = ("22-25", "26-30", "31-35", "36+")
SEXES = ("F", "M")
MISSING = {"", "NA", "N/A", "NaN", "nan", "NULL", "null", "None"}
ETIV = re.compile(r"^#\s*Measure\s+EstimatedTotalIntraCranialVol\b")
REPOSITORY = Path(__file__).resolve().parents[1]


def kept_subjects(root: Path, release: bool) -> list[str]:
    """``sub-<id>`` of every subject the tables are for, sorted."""
    if release:
        from sbci.download import load_manifest

        return sorted(entry["subject"] for entry in load_manifest("hcp-ya")["subjects"])
    folder = root / "full" / "data"
    found = sorted(path.name.removesuffix("_sc.h5") for path in folder.glob("sub-*_sc.h5"))
    if not found:
        raise SystemExit(
            f"{folder} holds no sub-*_sc.h5 files, so there is no subject to write a row for: "
            f"`sbci download hcp-ya --all --sc-only --out {folder}` downloads them; or pass "
            "--release for the 946 the package's index lists"
        )
    return found


def read_table(path: Path, needed: tuple[str, ...]) -> dict[str, dict[str, str]]:
    """The rows of an HCP table by ``sub-<Subject>``; it must have the ``needed`` columns."""
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        absent = [name for name in needed if name not in (reader.fieldnames or [])]
        if absent:
            raise SystemExit(f"{path.name} has no column {', '.join(absent)}")
        rows = {}
        for row in reader:
            subject = f"sub-{row['Subject'].strip()}"
            if subject in rows:
                raise SystemExit(f"{path.name} lists a subject twice")
            rows[subject] = row
    return rows


def destination(root: Path, relative: str, restricted: bool = False) -> Path:
    """Where a table goes under ``root``, its folder made; restricted data never in here."""
    path = root / relative
    if restricted and REPOSITORY in path.resolve().parents:
        raise SystemExit(
            f"--root lies inside this repository ({REPOSITORY.name}): restricted HCP data "
            "must stay out of it; name a folder outside it"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def traits(root: Path, subjects: list[str], table: Path) -> None:
    rows = read_table(table, ("Subject", "Gender", "Age", "PMAT24_A_CR"))
    out, absent, scored, odd = [], 0, 0, Counter()
    for subject in subjects:
        row = rows.get(subject)
        if row is None:
            absent += 1
            continue
        sex, band, score = (row[k].strip() for k in ("Gender", "Age", "PMAT24_A_CR"))
        odd["sex"] += sex not in SEXES
        odd["age band"] += band not in BANDS
        if score in MISSING:
            score = ""
        else:
            try:
                float(score)
            except ValueError:
                odd["score"] += 1
                score = ""
        scored += score != ""
        out.append([subject, sex, band, score])
    if odd["sex"] or odd["age band"]:
        raise SystemExit(
            f"{table.name}: {odd['sex']} subjects with a sex other than F or M and "
            f"{odd['age band']} with an age band other than {', '.join(BANDS)}"
        )
    path = destination(root, "open_access_traits.csv")
    write(path, ["subject", "sex", "age_bin", "fluid_intelligence_pmat24"], out)
    print(
        f"{path.name}: {len(out)} subjects, {scored} of them with a fluid-intelligence score; "
        f"{absent} not in the open-access table"
        + (f"; {odd['score']} scores not numbers, left empty" if odd["score"] else "")
    )


def intracranial_volume(stats: Path) -> float:
    """FreeSurfer's estimated total intracranial volume, in litres, from ``aseg.stats``."""
    with open(stats, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if ETIV.match(line):
                value = float(line.split(",")[3])
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"{stats.name}: the volume is not a positive number")
                return value / 1e6  # mm^3 to litres
    raise ValueError(f"{stats.name} records no EstimatedTotalIntraCranialVol")


def head_size(root: Path, subjects: list[str], pattern: str) -> None:
    out, absent = [], 0
    for subject in subjects:
        stats = Path(pattern.format(id=subject.removeprefix("sub-")))
        if not stats.is_file():
            absent += 1
            continue
        out.append([subject, repr(intracranial_volume(stats))])
    path = destination(root, "head_size.csv")
    write(path, ["subject", "intracranial volume"], out)
    print(
        f"{path.name}: {len(out)} subjects with an intracranial volume; {absent} without aseg.stats"
    )


def head_motion(root: Path, subjects: list[str], pattern: str) -> None:
    out, partial = [], Counter()
    for subject in subjects:
        files = [Path(pattern.format(id=subject.removeprefix("sub-"), run=run)) for run in RUNS]
        present = [f for f in files if f.is_file()]
        if len(present) < len(RUNS):
            partial[len(present)] += 1
            continue
        values = [float(f.read_text().split()[0]) for f in present]
        out.append([subject, repr(sum(values) / len(values))])
    path = destination(root, "fc/covariates.csv")
    write(path, ["subject", "head motion"], out)
    print(
        f"fc/covariates.csv: {len(out)} subjects with all four runs' head motion; "
        + (
            "without it: " + ", ".join(f"{n} with {k} runs" for k, n in sorted(partial.items()))
            if partial
            else "none without it"
        )
    )


def families(root: Path, subjects: list[str], table: Path) -> None:
    rows = read_table(table, ("Subject", "Family_ID"))
    out, absent = [], 0
    for subject in subjects:
        row = rows.get(subject)
        group = row["Family_ID"].strip() if row else ""
        if not group:
            absent += 1
            continue
        out.append([subject, group])
    path = destination(root, "restricted/families.csv", restricted=True)
    write(path, ["subject", "group"], out)
    print(
        f"restricted/families.csv: {len(out)} subjects in {len({g for _, g in out})} families; "
        f"{absent} without a family in the restricted table"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="the folder the notebooks and scripts read as ROOT: the tables go into it",
    )
    parser.add_argument("--unrestricted", type=Path, help="the HCP's open-access CSV")
    parser.add_argument("--restricted", type=Path, help="the HCP's restricted CSV")
    parser.add_argument("--aseg", help="each subject's aseg.stats, {id} for the HCP id")
    parser.add_argument(
        "--motion", help="each run's Movement_RelativeRMS_mean.txt, {id} and {run} in it"
    )
    parser.add_argument(
        "--release", action="store_true", help="rows for the 946 of the release, not full/data"
    )
    args = parser.parse_args(argv)
    if not (args.unrestricted or args.restricted or args.aseg or args.motion):
        parser.error("name at least one source: --unrestricted, --restricted, --aseg or --motion")
    for name in ("aseg", "motion"):
        pattern = getattr(args, name)
        if pattern and "{id}" not in pattern:
            parser.error(f"--{name} needs {{id}} where the HCP id goes")
    if args.motion and "{run}" not in args.motion:
        parser.error("--motion needs {run} where the run goes")
    for table in (args.unrestricted, args.restricted):
        if table and not table.is_file():
            parser.error(f"{table} is not a file")
    subjects = kept_subjects(args.root, args.release)
    print(f"{len(subjects)} subjects ({'the release' if args.release else 'full/data'})")
    if args.unrestricted:
        traits(args.root, subjects, args.unrestricted)
    if args.aseg:
        head_size(args.root, subjects, args.aseg)
    if args.motion:
        head_motion(args.root, subjects, args.motion)
    if args.restricted:
        families(args.root, subjects, args.restricted)
    return 0


if __name__ == "__main__":
    sys.exit(main())
