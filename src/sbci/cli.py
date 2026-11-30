"""The ``sbci`` command line."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence

import numpy as np

from . import __version__
from .errors import SbciError
from .validate import validate_file


def _seed(text: str) -> int:
    """A generator seed, as numpy takes it: a whole number, 0 or more."""
    import argparse

    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"a seed is a whole number, got {text!r}") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"a seed is 0 or more, got {value}")
    return value


def build_parser() -> argparse.ArgumentParser:
    """Assemble the argument parser."""
    parser = argparse.ArgumentParser(
        prog="sbci", description="SBCI Toolbox: continuous brain connectivity"
    )
    parser.add_argument("--version", action="version", version=f"sbci {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser(
        "download",
        help="fetch HCP Young Adult connectomes from UNC Dataverse: the tutorial's eleven "
        "subjects, about 1 GB, any of the 946 by id, or all of them, 85 GB",
        description="Fetch HCP Young Adult connectomes from their release on UNC Dataverse "
        "(doi:10.15139/S3/NDAJYX), check every file's SHA-256, and keep the files already "
        "present and correct, so it can be run again. With no --subject or --all it fetches "
        "the tutorial's eleven subjects, about 1 GB; --list shows all 946. The files come "
        "under the WU-Minn HCP Consortium Open Access Data Use Terms, accepted once a "
        "machine, by a person, at the prompt this command shows in a terminal; the "
        "acceptance is kept in $SBCI_CONFIG_DIR, else $XDG_CONFIG_HOME/sbci, else "
        "~/.config/sbci.",
    )
    download.add_argument("cohort", help="cohort name: hcp-ya")
    which = download.add_mutually_exclusive_group()
    which.add_argument(
        "--subject",
        action="append",
        help="one subject id, e.g. 100307 or sub-100307, any of the 946; repeatable",
    )
    which.add_argument("--all", action="store_true", help="every subject, 946, about 85 GB")
    which.add_argument(
        "--list",
        action="store_true",
        help="list the subjects, with sex, age band and size, and download nothing",
    )
    download.add_argument(
        "--out", default=".", help="destination directory (default: the current directory)"
    )
    modality = download.add_mutually_exclusive_group()
    modality.add_argument("--sc-only", action="store_true", help="structural files only")
    modality.add_argument("--fc-only", action="store_true", help="functional files only")
    download.add_argument("--force", action="store_true", help="re-download files already present")
    download.add_argument(
        "--accept-terms",
        action="store_true",
        help="for a script that a person who has read the WU-Minn HCP Open Access Data Use "
        "Terms has authorized: records them as accepted on this machine without asking. A "
        "person accepts them by running this command in a terminal, which asks once a "
        "machine; an automated assistant must not pass it for a person",
    )

    basis = subparsers.add_parser(
        "basis",
        help="fetch the SBCI_Toolkit's Laplace-Beltrami basis, 100 MB, for comparisons with "
        "the MATLAB; smooth() does not need it",
        description="Fetch the SBCI_Toolkit's Laplace-Beltrami basis of the ico4 grid, the "
        "one the MATLAB's rdk and matern kernels use: two files of about 50 MB from the SBCI "
        "group's SBCI_Toolkit on GitHub, read at one fixed commit and each checked against "
        "its SHA-256. smooth() does not need it, since it builds the grid's own basis; it "
        "serves comparisons with the MATLAB, smooth(..., eigenpairs=find_basis()).",
    )
    basis.add_argument(
        "--out",
        help="where to put it (default: $SBCI_LBO_DIR, else ~/.cache/sbci/lbo, where "
        "find_basis() looks)",
    )
    basis.add_argument("--force", action="store_true", help="fetch it again even if present")

    validate = subparsers.add_parser(
        "validate",
        help="check a file against the spec",
        description="Check a .h5 connectome file against the package's file format: its "
        "structure, its arrays and its metadata, in thirteen checks, each printed as [PASS] "
        "or [FAIL]. The exit status is 0 when all pass, 1 otherwise.",
    )
    validate.add_argument("path", help="path to a .h5 computational file")

    info = subparsers.add_parser(
        "info",
        help="summarize a connectome file",
        description="Print what a .h5 connectome file holds, without opening Python: its "
        "modality, vertices and cortex, grid, format version and normalization; for SC the "
        "kernel and bandwidth, the streamline count, whether it carries endpoints, and its "
        "total mass; for FC the nuisance model; then the pipeline version and the value "
        "range. The exit status is 1 for a file that cannot be read.",
    )
    info.add_argument("path", help="path to a .h5 computational file")

    example = subparsers.add_parser(
        "example",
        help="write a synthetic connectome, to try the package without data",
        description="Write a synthetic connectome on the real ico4 grid, to try the package "
        "without data or before the HCP's terms are accepted. The SC carries synthetic "
        "streamline endpoints, so smooth() and endpoints_align() run on it; --modality fc "
        "writes an FC. It is not measured data: never use it for a claim about brains.",
    )
    example.add_argument(
        "--modality", default="sc", choices=("sc", "fc"), help="which kind to build"
    )
    example.add_argument("--seed", type=_seed, default=0, help="generator seed, 0 or more")
    example.add_argument(
        "--out", default=None, help="destination file (default: sub-example_<modality>.h5)"
    )

    cohort = subparsers.add_parser(
        "cohort",
        help="check a folder of sub-<id>_<sc|fc>.h5 files against a subject table: who is in, "
        "who is left out, and why",
        description="Check folders of sub-<id>_<sc|fc>.h5 files against subject tables: who "
        "is in, who is left out, and why. The exit status is 0 when the cohort loads, and 1 "
        "when it is refused, with the reasons printed (and written to --report).",
    )
    cohort.add_argument(
        "folder", nargs="+", help="folders of computational files, searched with subfolders"
    )
    cohort.add_argument(
        "--table",
        action="append",
        help="a .csv or .tsv with one row per subject, and a subject or participant_id column; "
        "repeatable, the tables joined on the subject",
    )
    cohort.add_argument(
        "--modalities", default="sc", help="what every subject needs: sc, fc or sc,fc (default sc)"
    )
    cohort.add_argument("--session", help="use only the files of this ses- label")
    cohort.add_argument(
        "--require",
        action="append",
        default=[],
        help="a table column every subject needs a value in; repeatable",
    )
    cohort.add_argument(
        "--validate",
        action="store_true",
        help="run every check of sbci validate on every file, reading each in full",
    )
    cohort.add_argument(
        "--mismatch",
        default="refuse",
        choices=("refuse", "exclude", "report"),
        help="when files disagree on how they were made: refuse (default), exclude the minority, "
        "or report and keep everyone",
    )
    cohort.add_argument(
        "--subject-column", help="the tables' id column, if not subject or the like"
    )
    cohort.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="SUBJECT=REASON",
        help="leave a subject out on grounds decided upstream; repeatable",
    )
    cohort.add_argument(
        "--report",
        help="write the per-subject report here (.csv or .tsv), the cohort refused or not",
    )

    atlases = subparsers.add_parser(
        "atlases",
        help="list the bundled atlases",
        description="List the atlases bundled with the package, with their region counts and "
        "the short names load_atlas() takes; --match narrows the list, and the exit status "
        "is 1 when no atlas matches.",
    )
    atlases.add_argument("--match", help="only names containing this text")

    convert = subparsers.add_parser(
        "convert",
        help="write one subject's sub-<id>_sc.h5 and _fc.h5 from the SBCI pipeline's output",
        description="Read one subject's sbci_connectome folder, as the SBCI processing pipeline "
        "leaves it, and write sub-<id>_sc.h5 and sub-<id>_fc.h5: the diagonal dropped and the "
        "medial wall zeroed, each share reported, SC scaled to unit mass. Each file is "
        "validated before it takes its name. A JSON report goes to stdout. Exit status 0 when "
        "everything found was written and passed, 1 for an unusable input or a failed check, "
        "2 for a usage error.",
    )
    convert.add_argument("folder", help="the subject's sbci_connectome folder")
    convert.add_argument("--subject", required=True, help="subject id, e.g. sub-01 or 01")
    convert.add_argument("--out", required=True, help="folder for the .h5 files; made if absent")
    convert.add_argument("--pipeline-version", help="the pipeline's version, recorded as given")
    convert.add_argument(
        "--container-version", help="the container's version, recorded as given: name its digest"
    )
    convert.add_argument(
        "--config",
        help="the run's pipeline profile (KEY=VALUE lines, read and never run): its BANDWIDTH "
        "and RESOLUTION have to agree with the file names, its FMRI_ settings are recorded",
    )
    convert.add_argument(
        "--session", help="a session label: the files become sub-<id>_ses-<label>_<sc|fc>.h5"
    )
    convert.add_argument(
        "--mapping",
        help="the run's mapping_avg_ico4.npz, to compare with the bundled vertex areas "
        "(default: beside the folder, or in the run's files/grid)",
    )

    qc = subparsers.add_parser(
        "qc",
        help="write a quality-control page for one subject's files, index.html, and a verdict",
        description="Check one subject's files and write index.html in the --out folder: every "
        "validator check, the files' measures and figures, and the pipeline run's records. "
        "A JSON summary goes to stdout. Exit status 0 when everything passes, 1 when a check "
        "fails or a measure is outside the reference limits, 2 for a usage error.",
    )
    qc.add_argument("--sc", help="the subject's sub-<id>_sc.h5")
    qc.add_argument("--fc", help="the subject's sub-<id>_fc.h5")
    qc.add_argument(
        "--run-dir", help="the pipeline run's output folder, whose config/ and logs/ are shown"
    )
    qc.add_argument("--out", required=True, help="folder for index.html; made if absent")
    qc.add_argument(
        "--limits",
        help="reference limits built by tools/build_qc_reference.py (default: $SBCI_QC_LIMITS, "
        "else the package's own, if it ships any)",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Returns the process exit status."""
    try:
        status = _command(argv)
        sys.stdout.flush()  # here, where a reader gone is caught, and not at exit
    except BrokenPipeError:
        # The output's reader stopped reading, as `sbci download hcp-ya --list | head -3`
        # does, and a traceback followed. Python flushes stdout again at exit, so it is
        # pointed at devnull first, as the signal module's documentation does it (Note on
        # SIGPIPE); the exit is quiet, with status 1.
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        return 1
    return status


def _command(argv: Sequence[str] | None = None) -> int:
    """Run the command ``argv`` names; :func:`main` is the entry point around it."""
    args = build_parser().parse_args(argv)

    if args.command == "validate":
        checks = validate_file(args.path)
        for check in checks:
            print(check)
        return 0 if all(c.passed for c in checks) else 1

    if args.command == "info":
        try:
            return _info(args.path)
        except BrokenPipeError:
            raise  # main() ends it quietly: the reader stopped reading
        except (SbciError, OSError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 1

    if args.command == "example":
        from .examples import example as _example

        connectome = _example(args.modality, seed=args.seed)
        try:
            path = connectome.save(args.out or f"sub-example_{args.modality}.h5")
        except (ValueError, OSError) as error:  # a name load() would refuse, or no such directory
            print(f"error: {error}", file=sys.stderr)
            return 1
        print(f"wrote {path}")
        print("  synthetic connectivity on the real ico4 grid -- not measured data")
        if connectome.has_endpoints:
            print(
                f"  carries {connectome.endpoints.n_streamlines:,} synthetic streamline "
                "endpoints, so smooth() and endpoints_align() run on it"
            )
        return 0

    if args.command == "cohort":
        from pathlib import Path

        from .cohort import CohortError, _write_report, load_cohort
        from .export import TABLE_SUFFIXES, _form, _target

        if args.report:
            # before the scan, which takes a while on hundreds of files, not after it:
            # the folder and the file itself, a read-only one refused as the write would be
            try:
                _form(Path(args.report), TABLE_SUFFIXES)
                if Path(args.report).is_dir():
                    raise IsADirectoryError(f"{args.report} is a folder; name a file in it")
                _target(Path(args.report))
            except (ValueError, OSError) as error:
                print(f"error: --report: {error}", file=sys.stderr)
                return 1
        modalities = tuple(m.strip() for m in args.modalities.split(",") if m.strip())
        exclude = {}
        for item in args.exclude:
            subject, sep, reason = item.partition("=")
            if not sep or not subject.strip():
                print(f"error: --exclude takes SUBJECT=REASON, got {item!r}", file=sys.stderr)
                return 1
            exclude[subject.strip()] = reason.strip() or "excluded"
        try:
            loaded = load_cohort(
                args.folder,
                table=args.table,
                modalities=modalities,
                session=args.session,
                require=args.require,
                subject_column=args.subject_column,
                exclude=exclude,
                validate=args.validate,
                mismatch=args.mismatch,
            )
            print(loaded.summary())
            if args.report:
                print(f"report written to {loaded.save_report(args.report)}")
        except BrokenPipeError:
            raise  # main() ends it quietly: the reader stopped reading
        except CohortError as error:
            print(f"error: {error}", file=sys.stderr)
            if args.report and error.report:
                try:
                    print(f"report written to {_write_report(error.report, args.report)}")
                except (ValueError, OSError) as failure:
                    print(f"error: the report could not be written: {failure}", file=sys.stderr)
            elif args.report:
                print(f"no report written to {args.report}: no subject was seen", file=sys.stderr)
            return 1
        except (ValueError, OSError, SbciError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        return 0

    if args.command == "atlases":
        from .atlas import ALIASES, DISPLAY, _key, list_atlases, load_atlas

        names = list_atlases()
        # The short names load_atlas takes, Schaefer200 and the like, are found and shown too.
        known_as: dict[str, list[str]] = {}
        for alias, target in ALIASES.items():
            known_as.setdefault(target, []).append(DISPLAY.get(alias, alias.title()))
        if args.match:
            wanted = _key(args.match)
            names = tuple(
                n
                for n in names
                if wanted in _key(n) or any(wanted in _key(a) for a in known_as.get(n, []))
            )
        if not names:
            print(f"no bundled atlas matches {args.match!r}")
            return 1
        for name in names:
            label = name + (f" ({', '.join(known_as[name])})" if name in known_as else "")
            print(f"  {label:48s} {load_atlas(name).n_regions:5d} regions")
        return 0

    if args.command == "download":
        from . import download

        modalities = ("sc",) if args.sc_only else ("fc",) if args.fc_only else ("sc", "fc")
        subjects = "all" if args.all else args.subject
        if args.list:
            try:
                return _list_subjects(download.load_manifest(args.cohort), modalities)
            except ValueError as error:
                print(f"error: {error}", file=sys.stderr)
                return 1
        try:
            # what is asked for is checked first, so a wrong id is not met with the terms,
            # and so is where it goes: a file there was found once the terms were recorded
            download._check_request(download.load_manifest(args.cohort), subjects, modalities)
            download._check_out(args.out)
            if not args.accept_terms and not download.terms_accepted(args.cohort):
                if not _ask_terms(args.cohort):
                    return 1
            written = download.fetch_cohort(
                args.out,
                cohort=args.cohort,
                subjects=subjects,
                modalities=modalities,
                force=args.force,
                accept_terms=args.accept_terms,
            )
        except BrokenPipeError:
            raise  # main() ends it quietly: the reader stopped reading
        except (ValueError, OSError, RuntimeError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        print(f"{len(written)} file(s) in {args.out}")
        return 0

    if args.command == "basis":
        from pathlib import Path

        from . import download

        try:
            where = download.fetch_basis(args.out, force=args.force)
        except BrokenPipeError:
            raise  # main() ends it quietly: the reader stopped reading
        except OSError as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        print(f"the Laplace-Beltrami basis is in {where}")
        if args.out is not None and Path(args.out).resolve() != download.basis_dir().resolve():
            print(
                f"  find_basis() looks elsewhere: point SBCI_LBO_DIR at {where}, "
                "or pass eigenpairs="
            )
        return 0

    if args.command == "convert":
        from .convert import command as convert_command

        return convert_command(args)

    if args.command == "qc":
        from .qc import command as qc_command

        return qc_command(args)

    return 0  # pragma: no cover - unreachable, subcommand is required


def _list_subjects(manifest: dict, modalities: tuple) -> int:
    """Print the cohort's subjects, one a line: sex, age band, size, the tutorial's marked."""
    entries = manifest["subjects"]
    if not entries:
        print(f"the {manifest.get('cohort', 'requested')} cohort has not been released yet")
        return 1
    print(f"{'subject':<12}{'sex':<5}{'age':<7}{'MB':>7}")
    total = 0
    for entry in entries:
        size = sum(int(entry["files"][m]["bytes"]) for m in modalities if m in entry["files"])
        total += size
        mark = "  tutorial" if entry.get("tutorial") else ""
        print(
            f"{entry['subject']:<12}{entry.get('sex', ''):<5}{entry.get('age_bin', ''):<7}"
            f"{size / 1e6:>7.1f}{mark}"
        )
    tutorial = sum(1 for e in entries if e.get("tutorial"))
    print(
        f"{len(entries)} subjects, {total / 1e9:.1f} GB of {' and '.join(modalities)}; "
        f"`sbci download hcp-ya` fetches the {tutorial} marked tutorial, --subject ID any one "
        "(repeatable), --all every one"
    )
    return 0


def _ask_terms(cohort: str) -> bool:
    """Show the cohort's terms and record them accepted on "I agree"; asked once a machine.

    The terms and the question go to stderr, and are asked only where stdin and stderr are
    both terminals: a person reads them even with the output sent to a file (``> log.txt``),
    and no answer is taken where they would go unseen, with stderr sent elsewhere, nor from
    a pipe. The terms are shown word for word as :func:`sbci.download.terms_text` gives
    them, the words whose SHA-256 the record keeps; below them the prompt says that a person
    accepts them and an automated assistant stops and asks, and names the record's path
    before the answer.
    """
    from .download import (
        TERMS_NOTICE,
        TERMS_RULE,
        accept_terms,
        terms_record_path,
        terms_refusal,
        terms_text,
    )

    if not (sys.stdin.isatty() and sys.stderr.isatty()):
        refusal = terms_refusal(cohort)
        if sys.stdin.isatty():  # at a terminal, but the terms would go elsewhere
            refusal += (
                " The terms, and the question, go to standard error, which is sent elsewhere "
                "here: run it again without redirecting standard error."
            )
        print(f"error: {refusal}", file=sys.stderr)
        return False
    terms = terms_text(cohort)
    ending = "" if terms.endswith("\n") else "\n"
    sys.stderr.write(
        f"{TERMS_NOTICE}\n{TERMS_RULE}\n{terms}{ending}{TERMS_RULE}\n"
        "A person accepts these terms, once on this machine; an automated assistant must stop "
        "here and ask the person.\n"
        f"Typing I agree records the acceptance in {terms_record_path()}.\n"
        'Type "I agree" to accept them: '
    )
    sys.stderr.flush()
    answer = sys.stdin.readline()  # "" at the end of input
    if answer.strip().lower() != "i agree":
        print("error: the terms were not accepted; nothing was downloaded", file=sys.stderr)
        return False
    path = accept_terms(cohort, how='typed "I agree" at the prompt of sbci download')
    print(f"accepted, and recorded in {path}", file=sys.stderr)
    return True


def _info(path: str) -> int:
    """Print what a file holds, so a user need not open Python to look."""
    from .connectome import ContinuousConnectome

    connectome = ContinuousConnectome.load(path)
    fields = connectome.metadata.fields
    print(f"{path}")
    print(f"  modality        {connectome.modality}")
    print(f"  vertices        {connectome.n_vertices} ({int(connectome.mask.sum())} cortex)")
    print(f"  grid            {fields.get('grid')}")
    print(f"  spec version    {fields.get('spec_version')}")
    print(f"  normalization   {fields.get('normalization')}")
    if connectome.modality == "sc":
        settings = f"bandwidth {fields.get('bandwidth')}"
        if fields.get("kernel") == "matern":
            from .smoothing import DEFAULT_NU

            settings += f", nu {fields.get('nu', DEFAULT_NU)}"  # a Matern file without nu is 3
        print(f"  kernel          {fields.get('kernel')} ({settings})")
        print(f"  streamlines     {fields.get('streamline_count')}")
        print(f"  endpoints       {'yes' if connectome.has_endpoints else 'no'}")
    else:
        print(f"  nuisance model  {fields.get('fc_nuisance_model')}")
    print(f"  pipeline        {fields.get('pipeline_version')}")
    if connectome.modality == "sc":
        # A density's mass is area-weighted; the bare sum of entries is not it.
        dense = connectome.dense(np.float64)
        print(f"  total mass      {float(connectome.area @ dense @ connectome.area):.6g}")
    print(f"  value range     [{connectome.data.min():.6g}, {connectome.data.max():.6g}]")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
