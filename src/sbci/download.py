"""Fetching the HCP Young Adult connectomes from their release on UNC Dataverse.

The SC and FC files of 946 HCP Young Adult subjects are published as one dataset on UNC
Dataverse, in tar archives of at most 50 subjects. The repository carries an index instead
of the files: ``data/hcp_ya.json`` gives, for every subject's SC and FC file, its archive,
where its bytes start there, its size and SHA-256, beside the subject's sex and open-access
age band, the dataset's DOI and version, each archive's file id in that version, and the
terms the files come under. :func:`fetch_cohort` downloads what is asked for -- by default
the eleven subjects of the tutorial, any of the 946 by id, or all of them -- verifies every
file against the index, and skips files already present and correct, so it can be re-run;
``sbci download hcp-ya`` is the command form.

A file comes as a range request for its own bytes inside its archive, so one subject is
about 90 MB whichever archive holds it, and a transfer cut part way is taken up where it
stopped. An archive whose files are all wanted, and none of them here yet, is read whole as
one stream instead, its files split off as they pass; if that stream breaks, the files it
had not yet given come by range. Nothing is written through a symbolic link in the download
folder: a link where a part, its lock or ``DATA_USE.txt`` would be written is refused, one
named ``manifest.csv`` is left as it is, and one where a file goes is kept if it points at
that file, verified, and is otherwise replaced by the file, its target left alone. A server
that answers it is busy (429, 500, 502, 503 or 504) is asked again after a pause, its
Retry-After honoured up to a minute, five times in all; one that cannot be reached at all is
said so, at once where that will last.

The files are redistributed under the WU-Minn HCP Consortium Open Access Data Use Terms.
Downloading needs those terms accepted once on the machine, by a person: ``sbci download``
shows them in a terminal, word for word as :func:`terms_text` gives them, and asks for
I agree. ``accept_terms=True`` / ``--accept-terms`` are for a script that person has
authorized; an automated assistant never passes them for a person, but stops and asks. The
acceptance is kept in the user's configuration directory (:func:`terms_record_path`:
``$SBCI_CONFIG_DIR``, else ``$XDG_CONFIG_HOME/sbci``, else ``~/.config/sbci``), with the
SHA-256 of those words and how they were accepted. Every download also writes them beside
the files, as ``DATA_USE.txt``. A Dataverse that asks a
downloader for the dataset's guestbook (6.10 and later) is sent the answer "I agree", which
that acceptance stands behind, to its one question asking for agreement to the terms
(:data:`GUESTBOOK_QUESTION`) and to no other: a guestbook that asks anything else is refused.

:func:`fetch_basis` fetches the other data the package does not bundle: the SBCI_Toolkit's
Laplace-Beltrami basis of the grid, two files of 50 MB read at one commit and verified, which
the MATLAB's ``rdk`` and ``matern`` kernels use. ``smooth()`` does not need them: it builds the
grid's own basis (:func:`sbci.smoothing.laplace_beltrami_basis`). They serve comparisons with
the MATLAB (``smooth(..., eigenpairs=find_basis())``); ``sbci basis`` fetches them.
"""

from __future__ import annotations

import errno
import hashlib
import json
import numbers
import os
import re
import tarfile
import time
import warnings
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib import resources
from pathlib import Path

COHORTS = ("hcp-ya",)
MANIFESTS = {"hcp-ya": "hcp_ya.json"}
CHUNK = 1 << 20
#: Tries of one transfer before giving up; each takes up where the last stopped.
ATTEMPTS = 4
#: The answer a Dataverse guestbook is sent, once the terms are accepted.
ANSWER = "I agree"
TERMS_RECORD = "accepted_terms.json"
TERMS_URL = (
    "https://www.humanconnectome.org/study/hcp-young-adult/document/"
    "wu-minn-hcp-consortium-open-access-data-use-terms"
)
#: The release's guestbook question, the one question ``sbci download`` answers, with
#: :data:`ANSWER`, for a person who has accepted the terms. Dataverse 6.10 and later asks it
#: of a download through the API; these are its words as UNC's demo server, which holds the
#: same guestbook, lists them. The index may give other words as
#: ``release.guestbook_question``. A required question in any other words is refused, not
#: answered: what it asks is the person's to answer.
GUESTBOOK_QUESTION = (
    'Type "I agree" to confirm that you have read and agree to the WU-Minn HCP Consortium '
    f"Open Access Data Use Terms ({TERMS_URL})."
)
#: What ``sbci download`` shows above the terms' own words (:func:`terms_text`), before it
#: asks for them to be accepted.
TERMS_NOTICE = f"""\
The HCP Young Adult connectomes are derived from data of the WU-Minn Human Connectome
Project and redistributed under the WU-Minn HCP Consortium Open Access Data Use Terms:
  {TERMS_URL}
Read them there, and the summary below, which is written beside the files as DATA_USE.txt."""
#: Between two rules of this length ``sbci download`` shows :func:`terms_text`, word for word.
TERMS_RULE = "-" * 72

#: The SBCI_Toolkit's Laplace-Beltrami basis of the ico4 grid, which the MATLAB's kernels use:
#: two files of the SBCI group's SBCI_Toolkit, read at one commit, each with its size and its
#: SHA-256 -- the files the comparisons with MATLAB were run with.
BASIS_URL = (
    "https://raw.githubusercontent.com/sbci-brain/SBCI_Toolkit/{commit}/concon_estimate/{name}"
)
BASIS_COMMIT = "a558fe82c04ccb477841026314012560407a7f72"
BASIS_FILES = {
    "EV_LBO_ds_ico4_L.mat": (
        50_446_455,
        "ad8b489b211ca54c084702d889068af2b9e63ebc3f836b0a972efc504c76a81f",
    ),
    "EV_LBO_ds_ico4_R.mat": (
        50_446_322,
        "ffd64b273b5c786e7c33aca43de3a33c35de8b0c9781c38140f071357e68a49a",
    ),
}


class TermsNotAccepted(RuntimeError):
    """The cohort's terms of use have not been accepted on this machine."""


def load_manifest(cohort: str = "hcp-ya") -> dict:
    """The cohort's index as shipped with the package."""
    if cohort not in MANIFESTS:
        raise ValueError(f"cohort must be one of {COHORTS}, got {cohort!r}")
    path = resources.files("sbci.data") / MANIFESTS[cohort]
    with open(str(path), encoding="utf-8") as handle:
        return json.load(handle)


def sha256_of(path: Path) -> str:
    """Hex digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


# --- the terms ---------------------------------------------------------------------------


def config_dir() -> Path:
    """Where the package keeps what it remembers.

    ``$SBCI_CONFIG_DIR``, else ``$XDG_CONFIG_HOME/sbci``, else ``~/.config/sbci``.
    """
    given = os.environ.get("SBCI_CONFIG_DIR")
    if given:
        return Path(given)
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "sbci"


def terms_record_path() -> Path:
    """Where this machine's acceptances of terms are kept: ``accepted_terms.json`` there."""
    return config_dir() / TERMS_RECORD


def terms_text(cohort: str = "hcp-ya") -> str:
    """The cohort's terms in the index's own words; empty for a cohort without terms.

    ``sbci download`` shows them word for word before it asks, every download writes them
    beside the files as ``DATA_USE.txt``, and an acceptance records their SHA-256: what is
    accepted is what was shown.
    """
    return load_manifest(cohort).get("data_use", "")


def _terms_digest(manifest: dict) -> str:
    """What an acceptance is of: these terms, as the index words them and the prompt shows them."""
    return hashlib.sha256(manifest.get("data_use", "").encode("utf-8")).hexdigest()


def _read_record() -> dict:
    """The acceptances on record, ``{cohort: {...}}``; one of another shape is none.

    A record that is JSON but not an object of objects -- ``[]``, ``"accepted"``,
    ``{"hcp-ya": "yes"}`` -- escaped as an AttributeError or a TypeError; it reads
    as terms not accepted, and accepting them writes the record anew.
    """
    try:
        record = json.loads(terms_record_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(record, dict):
        return {}
    return {cohort: entry for cohort, entry in record.items() if isinstance(entry, dict)}


def terms_accepted(cohort: str = "hcp-ya") -> bool:
    """Whether the cohort's terms, as they now stand, were accepted on this machine."""
    manifest = load_manifest(cohort)
    if not manifest.get("data_use"):
        return True
    entry = _read_record().get(cohort) or {}
    return entry.get("terms_sha256") == _terms_digest(manifest)


def accept_terms(cohort: str = "hcp-ya", how: str = "accept_terms()") -> Path:
    """Record that a person accepts the cohort's terms of use on this machine; the record's path.

    For a person who has read the terms -- for ``hcp-ya`` the WU-Minn HCP Consortium Open
    Access Data Use Terms (:data:`TERMS_URL`), which ``DATA_USE.txt`` summarizes -- or a
    script that person has authorized. An automated assistant never calls it for a person:
    it stops and asks. ``sbci download`` calls it when the person types I agree. The
    record, :func:`terms_record_path`, keeps the SHA-256 of :func:`terms_text`, so terms
    that change are asked for again, and ``how`` they were accepted.
    """
    manifest = load_manifest(cohort)
    record = _read_record()
    record[cohort] = {
        "terms_sha256": _terms_digest(manifest),
        "terms": manifest.get("release", {}).get("terms", TERMS_URL),
        "dataset": manifest.get("release", {}).get("dataset"),
        "accepted": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "how": how,
    }
    path = terms_record_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return path


def terms_refusal(cohort: str = "hcp-ya", flag: str = "--accept-terms") -> str:
    """What a download is told while the terms are not accepted: who accepts them, and how.

    The terms' address; that a person accepts them, at the prompt of ``sbci download`` in a
    terminal; where the acceptance is recorded (:func:`terms_record_path`); that a script
    the person has authorized may pass ``flag``, the caller's switch; and that an automated
    assistant stops and asks the person instead.
    """
    url = load_manifest(cohort).get("release", {}).get("terms", TERMS_URL)
    return (
        f"the {cohort} files come under the WU-Minn HCP Consortium Open Access Data Use Terms "
        f"({url}). A person must accept them once on this machine: run `sbci download "
        f"{cohort}` yourself in a terminal, read the terms it shows, and type I agree; the "
        f"acceptance is then recorded in {terms_record_path()}. A script that person has "
        f"authorized may pass {flag}. An automated assistant must stop here and ask the person."
    )


def _require_terms(manifest: dict, cohort: str, accept: bool, report) -> None:
    """Go on once the terms are accepted; with ``accept``, record them and say where."""
    if not manifest.get("data_use") or terms_accepted(cohort):
        return
    if accept:
        path = accept_terms(cohort, how="accept_terms=True (--accept-terms)")
        report(
            f"  the {cohort} terms are recorded as accepted on this machine, by "
            f"accept_terms=True (--accept-terms), in {path}"
        )
        return
    raise TermsNotAccepted(
        terms_refusal(cohort, "accept_terms=True (--accept-terms on the command line)")
    )


# --- what is asked for -------------------------------------------------------------------


def _check_request(manifest: dict, subjects, modalities) -> tuple[list, tuple]:
    """The index's entries asked for, in its order, and the modalities as a tuple."""
    entries = manifest["subjects"]
    if subjects is None:
        chosen = [e for e in entries if e.get("tutorial", True)]
    elif isinstance(subjects, str) and subjects.strip() == "all":
        chosen = list(entries)
    else:
        from .cohort import subject_id

        # One id alone, as a string or any number: np.int64(100307) and 100307.0 were
        # taken for lists of ids, and failed as a TypeError.
        if isinstance(subjects, (str, numbers.Number)):
            subjects = [subjects]
        wanted = set()
        for s in subjects:
            # HCP ids are often written bare (100307), and as numbers -- as floats, read
            # from a table -- where the files are sub-100307; a fraction is no id.
            if isinstance(s, numbers.Real) and not isinstance(s, numbers.Integral):
                if not float(s).is_integer():
                    raise ValueError(
                        f"a subject id is a name or a whole number, as 100307 is; got {s!r}"
                    )
            wanted.add(subject_id(s))
        known = {entry["subject"] for entry in entries}
        if not wanted <= known:
            raise ValueError(
                f"unknown subjects {sorted(wanted - known)}; the cohort has {len(known)} subjects"
            )
        chosen = [e for e in entries if e["subject"] in wanted]
    # One modality may come as a plain string, as one subject may; tuple("sc")
    # would read it letter by letter.
    modalities = (modalities,) if isinstance(modalities, str) else tuple(modalities)
    for modality in modalities:
        if modality not in ("sc", "fc"):
            raise ValueError(f"modalities are 'sc' and 'fc', got {modality!r}")
    held = sorted({modality for entry in entries for modality in entry["files"]})
    if held and not set(modalities) & set(held):
        raise ValueError(
            f"the {manifest.get('cohort', 'requested')} cohort has no {' or '.join(modalities)} "
            f"files; it holds {' and '.join(held)}"
        )
    return chosen, modalities


def _write_manifest_copy(manifest: dict, out: Path, report, verified: dict) -> None:
    """``manifest.csv`` beside the files: every subject with a file here, and its demographics.

    A file counts if it is the index's: ``verified[path]``, where this download checked
    its SHA-256, and otherwise of the size the index gives it. A subject was listed for
    a file of its name alone, an empty or a stale one. Rewritten as subjects arrive; a
    table of another making under that name is left alone, as is a symbolic link there,
    which is never written through.
    """

    def here(entry, modality) -> bool:
        path = out / f"{entry['subject']}_{modality}.h5"
        if path in verified:
            return verified[path]
        size = entry["files"][modality].get("bytes")
        return path.is_file() and size is not None and path.stat().st_size == int(size)

    entries = manifest["subjects"]
    columns = ["subject"] + [c for c in ("sex", "age_bin") if any(c in e for e in entries)]
    present = [e for e in entries if any(here(e, m) for m in e["files"])]
    header = ",".join(columns) + "\n"
    text = header + "".join(",".join(str(e.get(c, "")) for c in columns) + "\n" for e in present)
    path = out / "manifest.csv"
    if path.is_symlink() or (path.exists() and not path.is_file()):
        report(f"  {path} is not a file sbci wrote; left as it is")
        return
    if path.exists():
        old = path.read_text(encoding="utf-8")
        if old == text:
            return
        if not old.startswith(header):
            report(f"  {path} is a table sbci did not write; left as it is")
            return
    _write_text(path, text)


def _write_data_use(manifest: dict, out: Path, report) -> None:
    """``DATA_USE.txt`` beside the files: the terms, and the dataset they came from.

    A symbolic link under that name is refused, not written through.
    """
    terms = manifest.get("data_use")
    if not terms:
        return
    release = manifest.get("release") or {}
    if release.get("dataset"):
        doi = release["dataset"].removeprefix("doi:")
        terms += (
            f"\nThese files are from version {release.get('version')} of the dataset "
            f"https://doi.org/{doi}, whose README.md and PROCESSING.md describe them.\n"
        )
        if release.get("citation"):
            terms += f"Cite it as: {release['citation']}\n"
    notice = out / "DATA_USE.txt"
    _no_link(notice)
    if not notice.is_file() or notice.read_text(encoding="utf-8") != terms:
        _write_text(notice, terms)
    report(f"  these data come with terms of use: read {notice}")


# --- the transfer --------------------------------------------------------------------------

#: flock's errors that say the filesystem keeps no locks, not that another download holds one.
_NO_LOCKS = frozenset(
    getattr(errno, name)
    for name in ("ENOLCK", "ENOSYS", "EOPNOTSUPP", "ENOTSUP")
    if hasattr(errno, name)
)
#: Folders already warned that they keep no locks: the warning comes once for each.
_UNLOCKED: set = set()
#: Tries at the lock while other downloads let go of the sidecar and remove it under it.
LOCK_TRIES = 10
#: Answers that say a server is busy, or down for a moment: the request is made again,
#: after a pause, up to :data:`BUSY_TRIES` times in all.
BUSY = frozenset({429, 500, 502, 503, 504})
BUSY_TRIES = 5
#: The longest pause between those tries, in seconds; a longer Retry-After is cut to it.
LONGEST_PAUSE = 60


def _no_link(path: Path) -> None:
    """Refuse a symbolic link at ``path``: in a download folder it could point at any file."""
    if path.is_symlink():
        raise OSError(
            f"{path} is a symbolic link, and sbci writes through no link in a download folder, "
            "where one could point at any file; remove it and run the download again"
        )


def _open_writable(path: Path, flags: int) -> int:
    """``os.open(path, flags)`` to write, refusing a symbolic link there, one put there even now.

    ``O_NOFOLLOW`` makes the open itself fail on a link, where the system has it (POSIX;
    Windows has not, and only the look before the open guards there). The file is made as
    ``open()`` makes one, 0o666 less the umask, so a shared folder keeps its group's rights,
    and in binary on Windows, where ``os.open`` is text unless told.
    """
    _no_link(path)
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    try:
        return os.open(path, flags, 0o666)
    except OSError:
        _no_link(path)  # a link made between the look and the open
        raise


def _write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` as ``Path.write_text`` does, but never through a symbolic link."""
    fd = _open_writable(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(text)


def _open_sidecar(lock: Path):
    """The lock's sidecar, open as ``open(lock, "a+")`` opens it, but never through a link."""
    fd = _open_writable(lock, os.O_RDWR | os.O_CREAT | os.O_APPEND)
    try:
        return os.fdopen(fd, "a+")
    except BaseException:
        os.close(fd)
        raise


def _lock(handle, partial: Path, name: str) -> bool:
    """Lock the sidecar open as ``handle``: True when locked, False on a filesystem without locks.

    Only an answer that the lock is held (BlockingIOError, EWOULDBLOCK or EAGAIN) means
    another download: flock answering ENOLCK, ENOSYS or EOPNOTSUPP says the filesystem keeps
    no locks -- a Lustre mounted without them answers ENOSYS -- where no download could ever
    take one, and the download goes on without it, with a warning, once for the folder.
    Any other error is said as itself.
    """
    held = OSError(
        f"another download is writing {name} into {partial.parent}; wait for it, or "
        "download into another folder"
    )
    if os.name == "nt":  # pragma: no cover - Windows has no flock
        import msvcrt

        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise held from None
        return True
    import fcntl

    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:  # the lock is the other download's, and stays its
        raise held from None
    except OSError as error:
        if error.errno not in _NO_LOCKS:
            raise OSError(
                f"{partial.parent} could not be locked for {name}: {error.strerror}"
            ) from None
        if partial.parent not in _UNLOCKED:
            _UNLOCKED.add(partial.parent)
            warnings.warn(
                f"{partial.parent} is on a filesystem that keeps no file locks "
                f"({error.strerror}), so sbci cannot keep two downloads into it apart; it "
                "goes on without the lock. Run one download at a time into this folder.",
                RuntimeWarning,
                stacklevel=4,
            )
        return False
    return True


def _same_file(handle, path: Path) -> bool:
    """Whether ``path`` still names the file open as ``handle``, a link there not followed."""
    try:
        return os.path.samestat(os.fstat(handle.fileno()), os.lstat(path))
    except FileNotFoundError:
        return False


@contextmanager
def _owned(partial: Path, name: str):
    """Hold ``partial`` for this download; a second download into the folder is refused.

    Two downloads into one folder would take up the same ``.part`` and append to it
    between them, and the bytes that came would be blamed on the server. The lock is
    advisory, on a sidecar beside the part, held while the part is written, verified and
    moved onto its destination; the sidecar goes with it, removed while still held, so a
    download that locks it the moment it is let go finds it gone. A lock taken on a sidecar
    the name no longer leads to is let go and taken again on the one there now, so two
    downloads never hold one part. A download that cannot take the lock is told whose it
    is. On a filesystem that keeps no locks the download goes on without one, with a
    warning (:func:`_lock`), and removes the sidecar only if it is still the one it opened.
    The sidecar is never opened through a symbolic link.
    """
    lock = partial.with_name(partial.name + ".lock")
    for _ in range(LOCK_TRIES):
        handle = _open_sidecar(lock)
        try:
            locked = _lock(handle, partial, name)
            if not locked or _same_file(handle, lock):
                break
        except BaseException:
            handle.close()  # a lock held is the other download's, and stays its
            raise
        handle.close()  # a sidecar another download let go of and removed: take the new one
    else:
        raise OSError(
            f"the lock beside {partial} changed hands {LOCK_TRIES} times as it was taken; "
            "run the download again"
        )
    try:
        yield
    finally:
        if os.name == "nt":  # pragma: no cover - Windows removes no file held open
            handle.close()
            try:
                lock.unlink(missing_ok=True)
            except OSError:
                pass  # open in another download, which removes it in turn
        else:
            try:
                if _same_file(handle, lock):
                    lock.unlink(missing_ok=True)  # held still: none can lock it, then find it gone
            finally:
                handle.close()  # releases the lock


def _pause(error, attempt: int) -> float:
    """Seconds before asking a busy server again: its Retry-After, else 2, 4, 8, 16 seconds.

    Retry-After is a number of seconds or an HTTP date (RFC 9110, 10.2.3), which is UTC;
    anything else in it is set aside. The pause is at most :data:`LONGEST_PAUSE`.
    """
    from email.utils import parsedate_to_datetime

    given = str((error.headers.get("Retry-After") if error.headers else None) or "").strip()
    wait = None
    if re.fullmatch(r"[0-9]+", given):
        wait = float(given)
    elif given:
        try:
            when = parsedate_to_datetime(given)
        except (TypeError, ValueError, IndexError, OverflowError):
            when = None
        if when is not None:
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            wait = (when - datetime.now(timezone.utc)).total_seconds()
    if wait is None:
        wait = 2.0**attempt
    return min(max(wait, 0.0), LONGEST_PAUSE)


def _urlopen(request, timeout: float):
    """``urlopen``, asked again after a pause while the server answers that it is busy.

    429, 500, 502, 503 and 504 are asked again, up to :data:`BUSY_TRIES` times in all,
    after :func:`_pause`. A request that sends data, as a guestbook's answer does, only on
    429 and 503, which say it was not taken in: Dataverse records a guestbook answer when
    it is posted, and one asked again after a 500, 502 or 504 could be recorded twice. Any
    other answer, and the last busy one, is raised as it came.
    """
    from urllib.error import HTTPError
    from urllib.request import urlopen

    for attempt in range(1, BUSY_TRIES + 1):
        try:
            return urlopen(request, timeout=timeout)
        except HTTPError as error:
            busy = error.code in BUSY and (request.data is None or error.code in (429, 503))
            if not busy or attempt == BUSY_TRIES:
                raise
            wait = _pause(error, attempt)
            error.close()
            time.sleep(wait)
    raise AssertionError("unreachable")  # pragma: no cover


def _busy(where: str, code: int, name: str) -> OSError:
    """The error of a server still busy after :data:`BUSY_TRIES` tries."""
    return OSError(
        f"{where} answered {code} for {name} {BUSY_TRIES} times, so it is busy or down for "
        "now; run the download again later, and it takes up where it stopped"
    )


def _unreachable(error) -> tuple[str, bool] | None:
    """Why a server could not be reached at all, and whether that will last; None otherwise.

    None is a transfer that broke, or an answer the server sent. A certificate that does
    not verify, or a name that does not exist, will not mend in seconds: lasting. A
    connection refused, as by a server restarting, a network or host out of reach, or a
    name the resolver could not look up for now (EAI_AGAIN) may: they are tried again, as
    a transfer that broke is.
    """
    import socket
    import ssl
    from urllib.error import HTTPError, URLError

    if isinstance(error, HTTPError):
        return None
    reason = error.reason if isinstance(error, URLError) else error
    if isinstance(reason, ssl.SSLCertVerificationError):
        said = getattr(reason, "verify_message", None) or reason  # set when ssl raised it
        return f"its certificate could not be verified ({said})", True
    if isinstance(reason, socket.gaierror):
        unknown = {
            getattr(socket, code)
            for code in ("EAI_NONAME", "EAI_NODATA", "EAI_FAIL")
            if hasattr(socket, code)
        }
        return f"its name could not be resolved ({reason.strerror or reason})", (
            reason.errno in unknown
        )
    if isinstance(reason, ConnectionRefusedError):
        return "the connection was refused", False
    if isinstance(reason, OSError) and reason.errno in (errno.ENETUNREACH, errno.EHOSTUNREACH):
        return reason.strerror or str(reason), False
    return None


def _transfer(opener, destination: Path, size: int, name: str, where: str) -> None:
    """Bytes 0 to ``size - 1`` of a file into ``destination``, taken up where a try stopped.

    ``opener(first, last)`` returns a response holding those bytes of the file, inclusive,
    checked to be those. A connection cut part way may raise ``IncompleteRead``, an
    HTTPException and no OSError, or end the response early without a word; either way the
    next try takes up from the bytes that came, up to :data:`ATTEMPTS` tries. A server that
    cannot be reached at all is said so, "could not reach": at once where that will last (a
    certificate that does not verify, a name that does not exist), and otherwise once the
    tries are spent (:func:`_unreachable`). ``destination`` is never written through a
    symbolic link: one there is refused before the request.
    """
    from http.client import HTTPException
    from ssl import SSLError
    from urllib.error import URLError

    last = None
    for attempt in range(1, ATTEMPTS + 1):
        _no_link(destination)
        have = destination.stat().st_size if destination.exists() else 0
        if have > size:
            destination.unlink()
            have = 0
        if have == size:
            return
        try:
            with opener(have, size - 1) as response:
                fd = _open_writable(destination, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
                with os.fdopen(fd, "ab") as handle:
                    while block := response.read(CHUNK):
                        handle.write(block)
        except (HTTPException, URLError, TimeoutError, ConnectionError, SSLError) as error:
            unreachable = _unreachable(error)
            if unreachable and unreachable[1]:
                raise OSError(f"could not reach {where}: {unreachable[0]}") from None
            last = error
            if attempt < ATTEMPTS:
                time.sleep(2 * attempt)
            continue
        got = destination.stat().st_size
        if got == size:
            return
        if got > size:
            destination.unlink()
            raise OSError(f"{where} sent more than the {size} bytes {name} should have")
    unreachable = _unreachable(last) if last is not None else None
    if unreachable:
        raise OSError(
            f"could not reach {where}: {unreachable[0]}, tried {ATTEMPTS} times; run the "
            "download again once it can be reached, and it takes up where it stopped"
        ) from last
    reason = f" ({type(last).__name__}: {last})" if last else ""
    raise OSError(
        f"the connection broke {ATTEMPTS} times while {where} was sending "
        f"{name}{reason}; run the download again to take up where it stopped"
    ) from last


def _ranged(url: str, first: int, last: int, name: str):
    """Bytes ``first`` to ``last`` of the file at ``url``, checked to be those, or refused."""
    from urllib.error import HTTPError
    from urllib.request import Request

    from . import __version__

    host = url.split("/")[2]
    headers = {"User-Agent": f"sbci/{__version__}", "Range": f"bytes={first}-{last}"}
    try:
        response = _urlopen(Request(url, headers=headers), timeout=60)
    except HTTPError as error:
        if error.code in BUSY:
            raise _busy(host, error.code, name) from None
        raise OSError(f"{host} answered {error.code} for {name}") from None
    if response.status == 206:
        found = re.match(r"bytes (\d+)-(\d+)/", response.headers.get("Content-Range", ""))
        if found and (int(found.group(1)), int(found.group(2))) == (first, last):
            return response
    elif response.status == 200 and first == 0:
        return response  # the whole file, which is what was asked for
    response.close()
    raise OSError(
        f"{host} sent other bytes of {name} than {first} to {last}; it does not serve parts "
        "of files"
    )


def _words(text: str) -> str:
    """A question's words, to compare: case, spacing, quote marks and a closing stop set aside."""
    text = text.translate({ord(mark): None for mark in "\"'\u201c\u201d\u2018\u2019"})
    return " ".join(text.split()).casefold().rstrip(" .:!")


class _Dataverse:
    """Reads files of one published dataset version, whole or by byte range, without a token."""

    def __init__(self, release: dict, archives: dict, report: Callable[[str], None]):
        self.server = release["server"].rstrip("/")
        self.archives = archives
        self.report = report
        self.signed: dict = {}
        self.question = release.get("guestbook_question") or GUESTBOOK_QUESTION

    def _get(self, url, start=None, end=None, data=None, json_body=False):
        from urllib.request import Request

        from . import __version__

        headers = {"User-Agent": f"sbci/{__version__}"}
        if start is not None:
            headers["Range"] = f"bytes={start}-{end}"
        if json_body:
            headers["Content-Type"] = "application/json"
        return _urlopen(Request(url, data=data, headers=headers), timeout=120)

    def _call(self, url: str, body: dict | None = None) -> dict:
        """The ``data`` of the API's JSON answer to a GET, or to a POST of ``body``."""
        from urllib.error import HTTPError

        data = None if body is None else json.dumps(body).encode("utf-8")
        try:
            with self._get(url, data=data, json_body=body is not None) as response:
                return json.loads(response.read().decode("utf-8")).get("data") or {}
        except HTTPError as error:
            text = error.read().decode("utf-8", "replace")[:300]
            raise OSError(f"{self.server} answered {error.code} to {url}: {text}") from None

    def _guestbook_answers(self, guestbook: int) -> list:
        """The guestbook's terms question answered "I agree"; refused if it asks anything else.

        Only a required question in the words of :data:`GUESTBOOK_QUESTION` (or the index's
        ``release.guestbook_question``) is answered, case, spacing, quote marks and a closing
        stop aside: "I agree" to any other question would answer for the person. Dataverse
        lists a question's words as ``question``.
        """
        book = self._call(f"{self.server}/api/guestbooks/{guestbook}")
        asked = [
            name
            for name in ("name", "email", "institution", "position")
            if book.get(f"{name}Required")
        ]
        if asked:
            raise OSError(
                f"the dataset's guestbook asks each downloader for {', '.join(asked)}, which "
                "sbci does not send; download in a browser instead"
            )
        answers = []
        for question in book.get("customQuestions", []):
            if not question.get("required"):
                continue
            text = str(question.get("question") or question.get("questionString") or "")
            if _words(text) != _words(self.question):
                raise OSError(
                    f"the dataset's guestbook asks each downloader {text!r}, which is not the "
                    f"question sbci answers for a person who has accepted the terms "
                    f"({self.question!r}); sbci answers no other for them: download in a "
                    "browser, where you answer it yourself"
                )
            answers.append({"id": question["id"], "value": ANSWER})
        return answers

    def _signed_url(self, file_id: int, guestbook: int) -> str:
        """A download address the server signs once the guestbook is answered (Dataverse 6.10)."""
        answers = self._guestbook_answers(guestbook)
        url = f"{self.server}/api/access/datafile/{file_id}"
        data = self._call(url, {"guestbookResponse": {"answers": answers}})
        signed = data.get("signedUrl") or data.get("url")
        if not signed:
            raise OSError(f"{self.server} answered the guestbook but gave no download address")
        return signed

    def open(self, archive: str, start: int | None = None, end: int | None = None):
        """The archive's bytes from ``start`` to ``end`` (inclusive), or the whole archive."""
        from urllib.error import HTTPError

        file_id = self.archives[archive]["id"]
        plain = f"{self.server}/api/access/datafile/{file_id}"
        signed_now = False
        while True:
            url = self.signed.get(file_id) or plain
            try:
                response = self._get(url, start, end)
                break
            except HTTPError as error:
                text = error.read().decode("utf-8", "replace")[:300]
                if error.code in BUSY:
                    raise _busy(self.server, error.code, archive) from None
                if url != plain:
                    del self.signed[file_id]
                    if signed_now:
                        raise OSError(
                            f"{self.server} took the guestbook's answer for {archive} but "
                            f"refused the download address it signed ({error.code} {text})"
                        ) from None
                    continue  # signed for an earlier request, and expired since: sign anew
                found = re.search(r"Guestbook response for guestbookID (\d+)", text)
                if error.code != 400 or not found or signed_now:
                    raise OSError(
                        f"{self.server} answered {error.code} for {archive}: {text}"
                    ) from None
                self.signed[file_id] = self._signed_url(file_id, int(found.group(1)))
                signed_now = True
        if start is not None:
            if response.status != 206:
                response.close()
                raise OSError(
                    f"{self.server} sent all of {archive} where only bytes {start}-{end} were "
                    "asked for; it does not serve parts of files"
                )
            found = re.match(r"bytes (\d+)-(\d+)/", response.headers.get("Content-Range", ""))
            if not found or (int(found.group(1)), int(found.group(2))) != (start, end):
                response.close()
                raise OSError(
                    f"{self.server} sent bytes "
                    f"{response.headers.get('Content-Range', '(unsaid)')} of {archive}, not "
                    f"{start}-{end}"
                )
        return response

    def fetch(self, source: dict, destination: Path, report: Callable[[str], None]) -> None:
        """One file's bytes into ``destination``, taken up where an earlier try stopped."""
        offset = int(source["offset"])
        _transfer(
            lambda first, last: self.open(source["archive"], offset + first, offset + last),
            destination,
            int(source["bytes"]),
            destination.name.removesuffix(".part"),
            self.server,
        )

    def stream(self, archive: str, members: dict, report: Callable[[str], None]) -> list:
        """Read ``archive`` whole, writing each member named in ``members`` as it passes.

        ``members[name] = (destination, sha256)``; each is written beside its destination,
        verified, and moved onto it. Returns the destinations written. A stream that breaks
        is reported and ends there: the files that came are kept, and the caller fetches the
        rest by range, the one cut short from the bytes of it that came. A member of a wanted
        name that is not a regular file is passed over, and its file comes by range too.
        """
        from http.client import HTTPException
        from ssl import SSLError
        from urllib.error import URLError

        written = []
        try:
            with self.open(archive) as response:
                with tarfile.open(fileobj=response, mode="r|") as stream:
                    for info in stream:
                        if info.name not in members:
                            continue
                        destination, digest = members[info.name]
                        if not info.isreg():  # a directory or a link has no bytes to give
                            report(
                                f"  {info.name} in {archive} is not a regular file; it comes "
                                "by range instead"
                            )
                            continue
                        partial = destination.with_name(destination.name + ".part")
                        source = stream.extractfile(info)
                        with _owned(partial, destination.name):
                            fd = _open_writable(partial, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
                            with os.fdopen(fd, "wb") as handle:
                                while block := source.read(CHUNK):
                                    handle.write(block)
                            _verify(partial, digest, destination.name)
                            partial.replace(destination)
                        written.append(destination)
        except (
            HTTPException,
            URLError,
            TimeoutError,
            ConnectionError,
            SSLError,
            tarfile.TarError,
        ) as error:
            unreachable = _unreachable(error)
            if unreachable and unreachable[1]:
                raise OSError(f"could not reach {self.server}: {unreachable[0]}") from None
            if unreachable:
                report(
                    f"  could not reach {self.server} for {archive} whole ({unreachable[0]}); "
                    "its files come one by one"
                )
            else:
                report(
                    f"  the connection broke while {self.server} was sending {archive} whole "
                    f"({type(error).__name__}), after {len(written)} of its {len(members)} "
                    "files; the rest come one by one"
                )
        return written


class _Mismatch(OSError):
    """A file whose SHA-256 is not the one recorded for it."""


def _verify(destination: Path, digest: str, name: str | None = None) -> None:
    """Remove ``destination`` and raise when its SHA-256 is not ``digest``; ``name`` is shown."""
    found = sha256_of(destination)
    if found != digest:
        destination.unlink(missing_ok=True)
        raise _Mismatch(
            f"{name or destination.name}: SHA-256 {found[:16]}... does not match the "
            f"{digest[:16]}... recorded for it; the download was removed. Try again, and if it "
            "repeats the published file has changed."
        )


def _fetch_verified(fetch, partial: Path, size: int, digest: str, name: str, report) -> None:
    """``fetch()`` into ``partial`` and verify it; a part left here that proves wrong, again.

    A ``.part`` an earlier transfer left -- of another file, or of another version of this
    one -- was taken up, failed its SHA-256, and the error blamed the published file. The
    file is fetched once more from its first byte: then it is the published one, or the
    error stands. A part longer than the file is not taken up (:func:`_transfer`).
    """
    taken_up = partial.is_file() and not partial.is_symlink() and 0 < partial.stat().st_size <= size
    fetch()
    try:
        _verify(partial, digest, name)
    except _Mismatch:
        if not taken_up:
            raise
        report(
            f"  {name}: the part an earlier download left here did not match it; fetching it "
            "again from the first byte"
        )
        fetch()  # _verify removed the part: this transfer starts at byte 0
        _verify(partial, digest, name)


def fetch_cohort(
    out,
    cohort: str = "hcp-ya",
    subjects: Iterable[str] | str | int | None = None,
    modalities: Iterable[str] = ("sc", "fc"),
    force: bool = False,
    fetcher: Callable[[dict, Path, Callable[[str], None]], None] | None = None,
    report: Callable[[str], None] = print,
    accept_terms: bool = False,
) -> list[Path]:
    """Download HCP Young Adult connectomes into ``out`` and verify every file.

    Parameters
    ----------
    out
        Destination directory; created if needed. A file there is refused before
        the terms are asked for.
    cohort
        ``"hcp-ya"``, the 946 HCP Young Adult subjects on UNC Dataverse.
    subjects
        ``None`` for the eleven subjects of the tutorial; subject ids to fetch
        (``sub-100307``, or the bare HCP id ``100307``, as a string or a whole
        number), one or a list, any of the 946; or ``"all"`` for every subject, 85 GB.
    modalities
        ``"sc"``, ``"fc"``, or both. Asking only for a modality the cohort does
        not hold raises ``ValueError``.
    force
        Re-download files that are already present and correct.
    fetcher
        ``fetcher(source, destination, report)`` fetching one file, where ``source``
        names its archive, offset and size. Tests pass their own; with one given, every
        file is fetched by itself, no archive read whole.
    report
        Where progress lines go.
    accept_terms
        Accept the cohort's terms of use (the WU-Minn HCP Consortium Open Access Data
        Use Terms) on this machine before downloading, as :func:`accept_terms` does, and
        say through ``report`` where the acceptance is recorded. A person accepts them
        once, typing I agree at the prompt of ``sbci download hcp-ya`` in a terminal; this
        is for a script that person has authorized, never for an automated assistant acting
        for a person. Where neither has accepted them, :class:`TermsNotAccepted` is raised,
        saying so, before anything is downloaded.

    Returns
    -------
    The paths written or found, in the index's order, SC before FC. A file whose
    digest does not match the index is removed and reported as an error. Beside
    them go ``manifest.csv`` (the subjects with a file here, with sex and age band)
    and ``DATA_USE.txt``, the terms, written before the first file is fetched.
    """
    manifest = load_manifest(cohort)
    if not manifest["subjects"]:
        raise RuntimeError(f"the {cohort} cohort has not been released yet")
    chosen, modalities = _check_request(manifest, subjects, modalities)
    for entry in chosen:
        for record in entry["files"].values():
            if not record.get("archive") or record.get("offset") is None:
                raise RuntimeError(
                    f"the index has no place for {entry['subject']}'s files yet; the cohort "
                    "has not been released"
                )
    out = _check_out(out)  # before the terms are recorded, not after
    _require_terms(manifest, cohort, accept_terms, report)
    out.mkdir(parents=True, exist_ok=True)
    # The terms go beside the files before the first of them comes: written last, they
    # were missing beside the files of a download that failed, or was killed, part way.
    _write_data_use(manifest, out, report)
    release = manifest.get("release", {})
    transfer = None if fetcher else _Dataverse(release, manifest.get("archives", {}), report)
    verified: dict = {}  # each file whose SHA-256 this download checked: whether it matched
    try:
        written = _fetch_files(
            manifest, chosen, out, modalities, force, fetcher, transfer, report, verified
        )
    finally:
        _write_manifest_copy(manifest, out, report, verified)
    return written


def _check_out(out) -> Path:
    """``out`` as the folder to download into, refused where a file stands in its way.

    Checked before the terms are asked for or recorded: a file there was found only
    once they were, as a bare ``[Errno 17]``.
    """
    out = Path(out)
    for place in (out, *out.parents):
        if place.exists():
            if not place.is_dir():
                raise NotADirectoryError(
                    f"{place} is a file, so {out} cannot be a folder to download into"
                    if place != out
                    else f"{out} is a file, not a folder to download into"
                )
            break
    return out


def _fetch_files(manifest, chosen, out, modalities, force, fetcher, transfer, report, verified):
    """Every file asked for, by archive: read whole when all of it is wanted and none is here.

    Each file whose SHA-256 is checked goes into ``verified``: ``True`` once it is the
    index's, present already or fetched, and ``False`` for one present that is not.
    """
    wanted = []  # (entry, modality, record, destination), in the index's order
    for entry in chosen:
        for modality in modalities:
            record = entry["files"].get(modality)
            if record is not None:
                wanted.append((entry, modality, record, out / f"{entry['subject']}_{modality}.h5"))

    def present(record, destination):
        if force or not destination.exists():
            return False
        verified[destination] = sha256_of(destination) == record["sha256"]
        return verified[destination]

    by_archive = {}
    for entry, modality, record, destination in wanted:
        if present(record, destination):
            report(f"  {destination.name}: present and verified")
        else:
            by_archive.setdefault(record["archive"], []).append(
                (entry, modality, record, destination)
            )
    if transfer is not None:
        held = {}
        for entry in manifest["subjects"]:
            for modality, record in entry["files"].items():
                held.setdefault(record["archive"], []).append((entry["subject"], modality))
        for archive, items in list(by_archive.items()):
            if len(items) < len(held.get(archive, ())):
                continue  # only some of it is wanted, or some is here: its files one by one
            size = manifest.get("archives", {}).get(archive, {}).get("bytes", 0)
            report(f"  reading {archive} whole ({int(size) / 1e9:.2f} GB): its {len(items)} files")
            members = {
                f"{modality}/{entry['subject']}_{modality}.h5": (destination, record["sha256"])
                for entry, modality, record, destination in items
            }
            for destination in transfer.stream(archive, members, report):
                verified[destination] = True
            # what the stream did not give, if it broke or ended early, comes by range below
    fetch = fetcher or transfer.fetch
    for items in by_archive.values():
        for entry, modality, record, destination in items:
            if verified.get(destination):
                continue
            report(
                f"  fetching {destination.name} ({int(record['bytes']) / 1e6:.1f} MB, in "
                f"{record['archive']})"
            )
            # Fetched beside the destination and moved onto it once verified: an
            # interrupted download leaves its part, which the next try takes up, and
            # force=True does not truncate a good copy before a byte has arrived.
            partial = destination.with_name(destination.name + ".part")
            with _owned(partial, destination.name):
                if force:
                    partial.unlink(missing_ok=True)
                source = dict(record, subject=entry["subject"], modality=modality)
                _fetch_verified(  # removed if it is wrong
                    lambda source=source, partial=partial: fetch(source, partial, report),
                    partial,
                    int(record["bytes"]),
                    record["sha256"],
                    destination.name,
                    report,
                )
                partial.replace(destination)
            verified[destination] = True
    missing = [d.name for _e, _m, _r, d in wanted if not verified.get(d)]
    if missing:
        raise OSError(f"{len(missing)} file(s) did not come: {missing[:3]}; run the download again")
    return [destination for _e, _m, _r, destination in wanted]


# --- the Laplace-Beltrami basis --------------------------------------------------------------


def basis_dir() -> Path:
    """Where :func:`fetch_basis` puts the basis: ``$SBCI_LBO_DIR``, else ``~/.cache/sbci/lbo``.

    :func:`sbci.smoothing.find_basis` looks in both, so a basis fetched there is found again.
    """
    given = os.environ.get("SBCI_LBO_DIR")
    return Path(given) if given else Path.home() / ".cache" / "sbci" / "lbo"


def fetch_basis(out=None, force: bool = False, report: Callable[[str], None] = print) -> Path:
    """Fetch the SBCI_Toolkit's Laplace-Beltrami basis, for comparisons with the MATLAB; its folder.

    ``smooth()`` does not need it: it builds the grid's own basis
    (:func:`sbci.smoothing.laplace_beltrami_basis`).

    The two files, ``EV_LBO_ds_ico4_L.mat`` and ``EV_LBO_ds_ico4_R.mat``, 50 MB each, come
    from the SBCI group's SBCI_Toolkit on GitHub at commit :data:`BASIS_COMMIT`, and each is
    checked against its SHA-256 (:data:`BASIS_FILES`). Files already there and correct are
    kept, so it can be re-run; a transfer cut part way is taken up where it stopped.

    Parameters
    ----------
    out
        The folder to put them in; by default :func:`basis_dir`, where
        :func:`sbci.smoothing.find_basis` looks.
    force
        Fetch them again even if present and correct.
    report
        Where progress lines go.
    """
    out = basis_dir() if out is None else Path(out)
    try:
        out.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise OSError(f"{out} cannot be made to hold the basis: {error.strerror}") from None
    for name, (size, digest) in BASIS_FILES.items():
        destination = out / name
        if (
            not force
            and destination.is_file()
            and destination.stat().st_size == size
            and sha256_of(destination) == digest
        ):
            continue
        url = BASIS_URL.format(commit=BASIS_COMMIT, name=name)
        report(
            f"  fetching {name} ({size / 1e6:.0f} MB) from SBCI_Toolkit on GitHub, commit "
            f"{BASIS_COMMIT[:7]}, into {out}"
        )
        partial = destination.with_name(name + ".part")
        with _owned(partial, name):
            if force:
                partial.unlink(missing_ok=True)
            _fetch_verified(
                lambda url=url, name=name, size=size, partial=partial: _transfer(
                    lambda first, last: _ranged(url, first, last, name),
                    partial,
                    size,
                    name,
                    url.split("/")[2],
                ),
                partial,
                size,
                digest,
                name,
                report,
            )
            partial.replace(destination)
    return out
