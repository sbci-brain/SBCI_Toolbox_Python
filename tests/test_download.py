"""Fetching the HCP Young Adult connectomes from UNC Dataverse.

The index drives it, digests are checked, re-runs are cheap, and the terms are accepted once.
The transfer is exercised against a repository on this machine, serving tar archives built
here as the deposit builds them: byte ranges through a redirect, whole archives, the
guestbook of Dataverse 6.10, and connections cut part way. Nothing leaves the machine.
"""

import hashlib
import io
import json
import tarfile
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from sbci import download
from sbci.cli import main

#: The real fetch of the basis, which conftest.py replaces in every test with a refusal.
FETCH_BASIS = download.fetch_basis

TERMS = "These files come under the WU-Minn HCP Consortium Open Access Data Use Terms.\n"


def sha(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture(autouse=True)
def config(tmp_path, monkeypatch):
    """Every test keeps what the package remembers in its own folder, never in ~/.config."""
    folder = tmp_path / "config"
    monkeypatch.setenv("SBCI_CONFIG_DIR", str(folder))
    monkeypatch.setattr(download.time, "sleep", lambda seconds: None)
    monkeypatch.setenv("no_proxy", "*")  # straight to the local server, past any proxy set
    return folder


def release(files, tutorial=("sub-A",), server="http://127.0.0.1:1"):
    """An index and its archives for ``files[(subject, modality)] = bytes``.

    The tutorial's subjects go in ``sc_tutorial.tar`` and ``fc_tutorial.tar``, the rest in
    ``sc_01.tar`` and ``fc_01.tar``, written as the deposit writes its archives.
    """
    groups = {}
    for (subject, modality), data in sorted(files.items()):
        label = "tutorial" if subject in tutorial else "01"
        member = f"{modality}/{subject}_{modality}.h5"
        groups.setdefault(f"{modality}_{label}.tar", []).append((member, data))
    blobs, archives, entries = {}, {}, {}
    for number, (name, members) in enumerate(sorted(groups.items())):
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w", format=tarfile.USTAR_FORMAT) as tar:
            for member, data in members:
                info = tarfile.TarInfo(member)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        blob = buffer.getvalue()
        blobs[name] = blob
        archives[name] = {"id": 100 + number, "bytes": len(blob), "sha256": sha(blob)}
        with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
            for info in tar:
                modality, base = info.name.split("/")
                subject = base.split("_")[0]
                entry = entries.setdefault(
                    subject,
                    {
                        "subject": subject,
                        "sex": "F",
                        "age_bin": "26-30",
                        "tutorial": subject in tutorial,
                        "files": {},
                    },
                )
                entry["files"][modality] = {
                    "archive": name,
                    "offset": info.offset_data,
                    "bytes": info.size,
                    "sha256": sha(files[(subject, modality)]),
                }
    manifest = {
        "cohort": "hcp-ya",
        "data_use": TERMS,
        "host": "dataverse",
        "release": {
            "server": server,
            "dataset": "doi:10.5072/FK2/TEST",
            "version": "1.0",
            "citation": "Zhang; Xiang, 2026, Test, https://doi.org/10.5072/FK2/TEST, V1",
        },
        "archives": archives,
        "subjects": [entries[s] for s in sorted(entries)],
    }
    return manifest, blobs


def use(monkeypatch, manifest, accepted=True):
    monkeypatch.setattr(download, "load_manifest", lambda cohort="hcp-ya": manifest)
    if accepted:
        download.accept_terms("hcp-ya")


def local_fetcher(blobs):
    """A fetcher reading the asked bytes straight out of the archives, and the calls made."""
    calls = []

    def fetcher(source, destination, report):
        calls.append((source["subject"], source["modality"]))
        start = int(source["offset"])
        Path(destination).write_bytes(blobs[source["archive"]][start : start + source["bytes"]])

    return fetcher, calls


FILES = {
    ("sub-A", "sc"): b"sc-A" * 300,
    ("sub-A", "fc"): b"fc-A" * 200,
    ("sub-B", "sc"): b"sc-B" * 150,
    ("sub-B", "fc"): b"fc-B" * 100,
}
QUIET = {"report": lambda _: None}
#: With a third subject beside sub-B in its archives, asking for sub-B alone comes as ranges.
MORE = {**FILES, ("sub-C", "sc"): b"sc-C" * 120, ("sub-C", "fc"): b"fc-C" * 80}


# --- choosing, verifying, re-running ------------------------------------------------


def test_fetches_the_tutorial_by_default_verifies_and_skips_on_rerun(tmp_path, monkeypatch):
    manifest, blobs = release(FILES)
    use(monkeypatch, manifest)
    fetcher, calls = local_fetcher(blobs)
    out = tmp_path / "out"
    written = download.fetch_cohort(out, fetcher=fetcher, **QUIET)
    assert [p.name for p in written] == ["sub-A_sc.h5", "sub-A_fc.h5"]  # the tutorial's
    assert (out / "sub-A_sc.h5").read_bytes() == FILES[("sub-A", "sc")]
    assert (out / "manifest.csv").read_text().splitlines() == [
        "subject,sex,age_bin",
        "sub-A,F,26-30",
    ]
    download.fetch_cohort(out, fetcher=fetcher, **QUIET)
    assert len(calls) == 2  # nothing fetched again


def test_any_subject_by_id_and_all_of_them(tmp_path, monkeypatch):
    manifest, blobs = release(FILES)
    use(monkeypatch, manifest)
    fetcher, calls = local_fetcher(blobs)
    out = tmp_path / "out"
    written = download.fetch_cohort(out, subjects="B", fetcher=fetcher, **QUIET)
    assert [p.name for p in written] == ["sub-B_sc.h5", "sub-B_fc.h5"]
    written = download.fetch_cohort(out, subjects="all", fetcher=fetcher, **QUIET)
    assert [p.name for p in written] == ["sub-A_sc.h5", "sub-A_fc.h5", "sub-B_sc.h5", "sub-B_fc.h5"]
    assert calls[2:] == [("sub-A", "sc"), ("sub-A", "fc")]  # sub-B's were here already
    assert (out / "manifest.csv").read_text().splitlines()[1:] == ["sub-A,F,26-30", "sub-B,F,26-30"]


def test_a_second_download_into_the_folder_is_refused_while_the_first_writes(tmp_path, monkeypatch):
    """Two downloads took up one .part between them and blamed the server for the bytes."""
    manifest, blobs = release(FILES)
    use(monkeypatch, manifest)
    fetcher, _ = local_fetcher(blobs)
    partial = tmp_path / "sub-A_sc.h5.part"
    with download._owned(partial, "sub-A_sc.h5"):  # the other download, holding the part
        with pytest.raises(OSError, match="another download is writing sub-A_sc.h5"):
            download.fetch_cohort(
                tmp_path, subjects="A", modalities=("sc",), fetcher=fetcher, **QUIET
            )
        assert (tmp_path / "sub-A_sc.h5.part.lock").exists()  # the refused one left it alone
    assert not (tmp_path / "sub-A_sc.h5.part.lock").exists()  # the holder took it away
    written = download.fetch_cohort(
        tmp_path, subjects="A", modalities=("sc",), fetcher=fetcher, **QUIET
    )
    assert [p.name for p in written] == ["sub-A_sc.h5"]
    assert not list(tmp_path.glob("*.lock")) and not list(tmp_path.glob("*.part"))


def test_a_reader_gone_is_not_an_error_of_info_cohort_download_or_basis(tmp_path, monkeypatch):
    """BrokenPipeError is an OSError, and the commands' handlers printed it as Errno 32."""
    from sbci import cli, cohort

    def gone(*args, **kwargs):
        raise BrokenPipeError(32, "Broken pipe")

    monkeypatch.setattr(cli, "_info", gone)
    monkeypatch.setattr(cohort, "load_cohort", gone)  # the handler imports it when it runs
    monkeypatch.setattr(download, "fetch_cohort", gone)
    monkeypatch.setattr(download, "fetch_basis", gone)
    for argv in (
        ["info", str(tmp_path / "x.h5")],
        ["cohort", str(tmp_path)],
        ["download", "hcp-ya", "--out", str(tmp_path), "--accept-terms"],
        ["basis", "--out", str(tmp_path)],
    ):
        with pytest.raises(BrokenPipeError):  # left to main(), which ends quietly
            cli._command(argv)


def test_a_wrong_digest_is_removed_and_reported(tmp_path, monkeypatch):
    manifest, _ = release(FILES)
    use(monkeypatch, manifest)

    def corrupting(source, destination, report):
        Path(destination).write_bytes(b"bad")

    with pytest.raises(OSError, match="SHA-256"):
        download.fetch_cohort(tmp_path, modalities=("sc",), fetcher=corrupting, **QUIET)
    assert not (tmp_path / "sub-A_sc.h5").exists()
    assert not (tmp_path / "sub-A_sc.h5.part").exists()  # where the bytes actually went


def test_a_present_file_with_a_wrong_digest_is_fetched_again(tmp_path, monkeypatch):
    manifest, blobs = release(FILES)
    use(monkeypatch, manifest)
    fetcher, calls = local_fetcher(blobs)
    (tmp_path / "sub-A_sc.h5").write_bytes(b"stale")
    download.fetch_cohort(tmp_path, modalities=("sc",), fetcher=fetcher, **QUIET)
    assert calls == [("sub-A", "sc")]
    assert (tmp_path / "sub-A_sc.h5").read_bytes() == FILES[("sub-A", "sc")]


def test_bare_hcp_ids_name_the_same_subject_as_strings_or_numbers(tmp_path, monkeypatch):
    manifest, blobs = release({("sub-100307", "sc"): b"x" * 10}, tutorial=("sub-100307",))
    use(monkeypatch, manifest)
    fetcher, _ = local_fetcher(blobs)
    for subjects in (["100307"], ["sub-100307"], "100307", 100307, [100307], ["100307 "]):
        written = download.fetch_cohort(
            tmp_path, subjects=subjects, fetcher=fetcher, force=True, **QUIET
        )
        assert [p.name for p in written] == ["sub-100307_sc.h5"]


def test_subjects_and_modalities_are_checked(tmp_path, monkeypatch):
    manifest, blobs = release(FILES)
    use(monkeypatch, manifest)
    fetcher, _ = local_fetcher(blobs)
    with pytest.raises(ValueError, match="unknown subjects"):
        download.fetch_cohort(tmp_path, subjects=["sub-Z"], fetcher=fetcher, **QUIET)
    with pytest.raises(ValueError, match="got 'dwi'"):
        download.fetch_cohort(tmp_path, modalities="dwi", fetcher=fetcher, **QUIET)


def test_a_single_modality_may_be_a_plain_string(tmp_path, monkeypatch):
    """``modalities="sc"`` is the one modality; read letter by letter it was ``("s", "c")``."""
    manifest, blobs = release(FILES)
    use(monkeypatch, manifest)
    fetcher, calls = local_fetcher(blobs)
    assert [
        p.name for p in download.fetch_cohort(tmp_path, modalities="sc", fetcher=fetcher, **QUIET)
    ] == ["sub-A_sc.h5"]
    assert [
        p.name for p in download.fetch_cohort(tmp_path, modalities="fc", fetcher=fetcher, **QUIET)
    ] == ["sub-A_fc.h5"]
    assert calls == [("sub-A", "sc"), ("sub-A", "fc")]


def test_asking_only_for_what_the_cohort_lacks_says_so(tmp_path, monkeypatch, capsys):
    manifest, _ = release({("sub-A", "sc"): b"sc"})
    use(monkeypatch, manifest)
    out = tmp_path / "hcp-ya"
    with pytest.raises(ValueError, match="hcp-ya cohort has no fc files; it holds sc"):
        download.fetch_cohort(out, modalities=("fc",), **QUIET)
    assert main(["download", "hcp-ya", "--fc-only", "--out", str(out)]) == 1
    assert "has no fc files" in capsys.readouterr().err
    assert not out.exists()  # nothing fetched, not even the directory made


def test_an_index_without_places_is_a_cohort_not_released(tmp_path, monkeypatch, capsys):
    for manifest in (
        {"cohort": "hcp-ya", "subjects": []},
        {"cohort": "hcp-ya", "subjects": [{"subject": "sub-A", "files": {"sc": {"sha256": ""}}}]},
    ):
        use(monkeypatch, manifest, accepted=False)
        with pytest.raises(RuntimeError, match="not been released"):
            download.fetch_cohort(tmp_path, **QUIET)
        assert main(["download", "hcp-ya", "--out", str(tmp_path), "--accept-terms"]) == 1
        assert "not been released" in capsys.readouterr().err


def test_manifest_csv_lists_the_subjects_here_and_leaves_a_table_of_ones_own(tmp_path, monkeypatch):
    manifest, blobs = release(FILES)
    for entry in manifest["subjects"]:
        del entry["sex"], entry["age_bin"]  # a cohort without demographics: subjects alone
    use(monkeypatch, manifest)
    fetcher, _ = local_fetcher(blobs)
    download.fetch_cohort(tmp_path, fetcher=fetcher, **QUIET)
    assert (tmp_path / "manifest.csv").read_text().splitlines() == ["subject", "sub-A"]
    mine = tmp_path / "mine"
    mine.mkdir()
    (mine / "manifest.csv").write_text("subject,score\nsub-B,3\n")
    lines = []
    download.fetch_cohort(mine, subjects="B", fetcher=fetcher, report=lines.append)
    assert (mine / "manifest.csv").read_text() == "subject,score\nsub-B,3\n"
    assert any("did not write" in line for line in lines)


def test_an_interrupted_fetch_leaves_nothing_under_the_name_and_force_keeps_a_good_copy(
    tmp_path, monkeypatch
):
    manifest, blobs = release(FILES)
    use(monkeypatch, manifest)
    fetcher, _ = local_fetcher(blobs)

    def cut_off(source, destination, report):
        Path(destination).write_bytes(b"sc")
        raise ConnectionResetError("connection reset by peer")

    with pytest.raises(ConnectionResetError):
        download.fetch_cohort(tmp_path, modalities=("sc",), fetcher=cut_off, **QUIET)
    assert not (tmp_path / "sub-A_sc.h5").exists()
    download.fetch_cohort(tmp_path, modalities=("sc",), fetcher=fetcher, **QUIET)
    with pytest.raises(ConnectionResetError):
        download.fetch_cohort(tmp_path, modalities=("sc",), force=True, fetcher=cut_off, **QUIET)
    assert (tmp_path / "sub-A_sc.h5").read_bytes() == FILES[("sub-A", "sc")]


# --- the terms ---------------------------------------------------------------------------


def test_downloading_needs_the_terms_accepted_once(tmp_path, monkeypatch, config):
    manifest, blobs = release(FILES)
    use(monkeypatch, manifest, accepted=False)
    fetcher, calls = local_fetcher(blobs)
    with pytest.raises(download.TermsNotAccepted, match="--accept-terms"):
        download.fetch_cohort(tmp_path / "out", fetcher=fetcher, **QUIET)
    assert not calls and not (tmp_path / "out").exists()
    download.fetch_cohort(tmp_path / "out", fetcher=fetcher, accept_terms=True, **QUIET)
    record = json.loads((config / download.TERMS_RECORD).read_text())
    assert record["hcp-ya"]["terms_sha256"] == sha(TERMS.encode())
    assert download.terms_accepted("hcp-ya")
    download.fetch_cohort(tmp_path / "again", fetcher=fetcher, **QUIET)  # not asked again
    notice = (tmp_path / "again" / "DATA_USE.txt").read_text()
    assert (
        notice.startswith(TERMS) and "version 1.0 of the dataset https://doi.org/10.5072" in notice
    )
    assert "Cite it as: Zhang; Xiang, 2026, Test" in notice


def test_new_terms_are_asked_for_again(tmp_path, monkeypatch):
    manifest, blobs = release(FILES)
    use(monkeypatch, manifest)
    assert download.terms_accepted("hcp-ya")
    manifest["data_use"] = TERMS + "A new clause.\n"
    assert not download.terms_accepted("hcp-ya")


class Terminal:
    """A person at a terminal: stdin gives their answer, stderr keeps what they were shown."""

    def __init__(self, answer=""):
        self.answer, self.shown = answer, []

    def isatty(self):
        """A terminal, as far as the command can tell."""
        return True

    def readline(self):
        """The line the person types."""
        return self.answer

    def write(self, text):
        """What the person is shown."""
        self.shown.append(text)
        return len(text)

    def flush(self):
        """Nothing is held back."""


def test_the_command_asks_for_the_terms_in_a_terminal(tmp_path, monkeypatch, capsys):
    manifest, blobs = release(FILES)
    use(monkeypatch, manifest, accepted=False)
    fetcher, calls = local_fetcher(blobs)
    real = download.fetch_cohort
    monkeypatch.setattr(download, "fetch_cohort", lambda *a, **k: real(*a, **k, fetcher=fetcher))
    person = Terminal("no\n")
    monkeypatch.setattr("sys.stdin", person)
    monkeypatch.setattr("sys.stderr", person)
    assert main(["download", "hcp-ya", "--out", str(tmp_path)]) == 1
    assert "not accepted" in "".join(person.shown) and not calls
    person.shown, person.answer = [], " I agree \n"
    assert main(["download", "hcp-ya", "--out", str(tmp_path)]) == 0
    shown = "".join(person.shown)
    assert download.TERMS_URL in shown and "accepted, and recorded" in shown
    person.readline = lambda: pytest.fail("asked twice")
    assert main(["download", "hcp-ya", "--out", str(tmp_path / "again")]) == 0


def test_the_command_outside_a_terminal_needs_the_flag(tmp_path, monkeypatch, capsys):
    manifest, blobs = release(FILES)
    use(monkeypatch, manifest, accepted=False)
    fetcher, calls = local_fetcher(blobs)
    real = download.fetch_cohort
    monkeypatch.setattr(download, "fetch_cohort", lambda *a, **k: real(*a, **k, fetcher=fetcher))

    class Pipe:
        def isatty(self):
            return False

    monkeypatch.setattr("sys.stdin", Pipe())
    assert main(["download", "hcp-ya", "--out", str(tmp_path)]) == 1
    assert "--accept-terms" in capsys.readouterr().err and not calls
    # a wrong id is said first, before any word of the terms
    assert main(["download", "hcp-ya", "--subject", "sub-Q", "--out", str(tmp_path)]) == 1
    assert "unknown subjects" in capsys.readouterr().err
    assert main(["download", "hcp-ya", "--accept-terms", "--out", str(tmp_path)]) == 0
    assert calls == [("sub-A", "sc"), ("sub-A", "fc")]
    assert main(["download", "hcp-ya", "--all", "--sc-only", "--out", str(tmp_path)]) == 0
    assert calls[2:] == [("sub-B", "sc")]


# --- the shipped index -------------------------------------------------------------------


def test_only_the_known_cohorts_have_indexes():
    for unknown in ("hcp-development", "hcp-ya-full", "nonesuch"):
        with pytest.raises(ValueError, match="cohort"):
            download.load_manifest(unknown)
    assert download.load_manifest("hcp-ya")["cohort"] == "hcp-ya"


def test_the_shipped_index_holds_the_946_with_bands_not_ages():
    manifest = download.load_manifest()
    subjects = manifest["subjects"]
    assert manifest["cohort"] == "hcp-ya" and len(subjects) == 946
    assert manifest["release"]["dataset"] == "doi:10.15139/S3/NDAJYX"
    assert manifest["release"]["server"] == "https://dataverse.unc.edu"
    tutorial = [e for e in subjects if e["tutorial"]]
    assert len(tutorial) == 11 and "sub-100307" in {e["subject"] for e in tutorial}
    assert sorted(e["sex"] for e in tutorial) == ["F"] * 6 + ["M"] * 5
    archives = manifest["archives"]
    assert len(archives) == 40 and all(
        a["id"] > 0 and len(a["sha256"]) == 64 for a in archives.values()
    )
    for entry in subjects:
        assert set(entry["files"]) == {"sc", "fc"}  # every subject has both
        assert entry["age_bin"] in ("22-25", "26-30", "31-35", "36+") and "age" not in entry
        for record in entry["files"].values():
            archive = archives[record["archive"]]
            assert record["offset"] % 512 == 0 and record["bytes"] > 0
            assert record["offset"] + record["bytes"] <= archive["bytes"]
            assert len(record["sha256"]) == 64


def test_the_terms_travel_with_the_files():
    shipped = download.load_manifest("hcp-ya")["data_use"]
    assert "wu-minn-hcp-consortium-open-access-data-use-terms" in shipped
    assert "1U54MH091657" in shipped  # the acknowledgment a publication must carry
    assert download.TERMS_URL in download.TERMS_NOTICE


# --- the transfer, against a repository on this machine ----------------------------------


#: The release's guestbook as UNC's demo server lists it (GET /api/guestbooks/19, 26 November
#: 2026; the demo dataset was set up with the release's terms and guestbook): one required
#: question, its words under ``question``, asking for "I agree" to the terms.
UNC_GUESTBOOK = {
    "id": 19,
    "name": "HCP Open Access Data Use Terms",
    "enabled": True,
    "emailRequired": False,
    "nameRequired": False,
    "institutionRequired": False,
    "positionRequired": False,
    "customQuestions": [
        {
            "id": 20,
            "question": (
                'Type "I agree" to confirm that you have read and agree to the WU-Minn HCP '
                "Consortium Open Access Data Use Terms (https://www.humanconnectome.org/study/"
                "hcp-young-adult/document/wu-minn-hcp-consortium-open-access-data-use-terms)."
            ),
            "required": True,
            "displayOrder": 0,
            "type": "text",
            "hidden": False,
        }
    ],
    "createTime": "Thu Oct 15 03:04:58 UTC 2026",
    "dataverseId": 1365,
}
TERMS_QUESTION = UNC_GUESTBOOK["customQuestions"][0]
AGREED = {"guestbookResponse": {"answers": [{"id": 20, "value": "I agree"}]}}


class Repository(BaseHTTPRequestHandler):
    """Dataverse's file access as UNC's answers it: a redirect to the store, which serves ranges.

    With ``guestbook`` set it answers as 6.10 does: 400 until the guestbook's response comes
    in a POST, which returns a signed address.
    """

    blobs: dict = {}
    requests: list = []
    answers: list = []
    redirect = True
    ignore_range = False
    guestbook = None
    refuse_signed = False
    single_use = False  # a signed address serves one request, as an expired one would not
    chunked = False  # bodies in chunks, so a cut inside one raises IncompleteRead
    signatures: list = []
    cut: list = []  # bytes to send before closing, one entry a store request
    busy: list = []  # (status, Retry-After or None) to answer first, one an access GET
    busy_post: list = []  # the same, one entry a POST, answered before it is recorded
    posts: list = []  # every POST that came, recorded or not

    def log_message(self, *args):
        """Keep the test output quiet."""

    def _json(self, payload, status=200):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _busy(self, status, after):
        """Busy, as a server or the proxy before it says so, with or without a Retry-After."""
        body = json.dumps({"status": "ERROR", "message": "Service Unavailable"}).encode()
        self.send_response(status)
        if after is not None:
            self.send_header("Retry-After", after)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _blob(self, file_id):
        return next((b for name, b in self.blobs.items() if self.ids[name] == file_id), None)

    def _serve(self, data):
        wanted = self.headers.get("Range")
        if wanted and not self.ignore_range:
            first, last = (int(v) for v in wanted.removeprefix("bytes=").split("-"))
            body, status = data[first : last + 1], 206
        else:
            body, status = data, 200
        self.send_response(status)
        self.send_header("Content-Type", "application/x-tar")
        if status == 206:
            self.send_header("Content-Range", f"bytes {first}-{last}/{len(data)}")
        if self.chunked:
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            sent = body[: self.cut.pop(0)] if self.cut else body
            self.wfile.write(f"{len(body):x}\r\n".encode() + sent)
            if len(sent) == len(body):
                self.wfile.write(b"\r\n0\r\n\r\n")
            self.wfile.flush()
            self.close_connection = True
            return
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.cut:
            self.wfile.write(body[: self.cut.pop(0)])
            self.wfile.flush()
            self.close_connection = True
            return
        self.wfile.write(body)

    def do_GET(self):
        """A file, a range of it, a redirect, a refusal, or a guestbook."""
        parsed = urllib.parse.urlsplit(self.path)
        query = urllib.parse.parse_qs(parsed.query)
        Repository.requests.append((parsed.path, self.headers.get("Range")))
        if parsed.path.startswith("/api/access/datafile/") and self.busy:
            self._busy(*self.busy.pop(0))
        elif parsed.path.startswith("/api/access/datafile/"):
            file_id = int(parsed.path.rsplit("/", 1)[1])
            signature = query.get("signature", [None])[0]
            if self._blob(file_id) is None:
                self._json({"status": "ERROR", "message": "File not found for given id."}, 404)
            elif self.guestbook and signature is None:
                message = (
                    "You may not download this file without the required Guestbook response "
                    f"for guestbookID {self.guestbook['id']}."
                )
                self._json({"status": "ERROR", "message": message}, 400)
            elif self.guestbook and (self.refuse_signed or signature not in self.signatures):
                self._json({"status": "ERROR", "message": "Bad signed URL"}, 401)
            elif self.redirect:
                if self.single_use and signature:
                    self.signatures.remove(signature)
                self.send_response(302)
                self.send_header("Location", f"/store/{file_id}")
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                self._serve(self._blob(file_id))
        elif parsed.path.startswith("/store/"):
            self._serve(self._blob(int(parsed.path.rsplit("/", 1)[1])))
        elif self.guestbook and parsed.path == f"/api/guestbooks/{self.guestbook['id']}":
            self._json({"status": "OK", "data": self.guestbook})
        else:
            self._json({"status": "ERROR"}, 404)

    def do_POST(self):
        """A guestbook answered: a signed address for the file."""
        parsed = urllib.parse.urlsplit(self.path)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Repository.posts.append(parsed.path)
        if self.busy_post:
            self._busy(*self.busy_post.pop(0))
            return
        Repository.answers.append(body)
        file_id = int(parsed.path.rsplit("/", 1)[1])
        port = self.server.server_address[1]
        Repository.signatures.append(f"s{len(Repository.answers)}")
        signature = Repository.signatures[-1]
        signed = f"http://127.0.0.1:{port}/api/access/datafile/{file_id}?signature={signature}"
        self._json({"status": "OK", "data": {"signedUrl": signed}})


@pytest.fixture
def repository(monkeypatch):
    Repository.requests, Repository.answers, Repository.cut = [], [], []
    Repository.redirect, Repository.ignore_range = True, False
    Repository.guestbook, Repository.refuse_signed = None, False
    Repository.single_use, Repository.signatures, Repository.chunked = False, [], False
    Repository.busy, Repository.busy_post, Repository.posts = [], [], []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Repository)
    threading.Thread(target=httpd.serve_forever, args=(0.05,), daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}"
    manifest, blobs = release(MORE, server=url)
    Repository.blobs = blobs
    Repository.ids = {name: a["id"] for name, a in manifest["archives"].items()}
    use(monkeypatch, manifest)
    yield manifest
    httpd.shutdown()


def test_a_subject_comes_as_byte_ranges_through_the_redirect(tmp_path, repository):
    download.fetch_cohort(tmp_path, subjects="B", **QUIET)
    for modality in ("sc", "fc"):
        assert (tmp_path / f"sub-B_{modality}.h5").read_bytes() == FILES[("sub-B", modality)]
    stored = [(path, wanted) for path, wanted in Repository.requests if path.startswith("/store/")]
    record = repository["subjects"][1]["files"]["sc"]
    first = record["offset"]
    assert (
        f"/store/{Repository.ids['sc_01.tar']}",
        f"bytes={first}-{first + record['bytes'] - 1}",
    ) in stored


def test_the_tutorial_comes_as_whole_archives_split_as_they_pass(tmp_path, repository):
    written = download.fetch_cohort(tmp_path, **QUIET)
    assert [p.read_bytes() for p in written] == [FILES[("sub-A", "sc")], FILES[("sub-A", "fc")]]
    access = [wanted for path, wanted in Repository.requests if path.startswith("/api/access")]
    assert access == [None, None]  # one request an archive, no ranges
    assert not list(tmp_path.glob("*.part"))


def test_a_server_that_sends_all_of_an_archive_is_refused(tmp_path, repository):
    Repository.ignore_range = True
    with pytest.raises(OSError, match="does not serve parts of files"):
        download.fetch_cohort(tmp_path, subjects="B", modalities="sc", **QUIET)
    assert not (tmp_path / "sub-B_sc.h5").exists()


def test_a_cut_transfer_is_taken_up_where_it_stopped(tmp_path, repository):
    Repository.cut = [100, 200]  # two cuts, then the rest
    download.fetch_cohort(tmp_path, subjects="B", modalities="sc", **QUIET)
    assert (tmp_path / "sub-B_sc.h5").read_bytes() == FILES[("sub-B", "sc")]
    ranges = [w for p, w in Repository.requests if p.startswith("/store/")]
    starts = [int(w.removeprefix("bytes=").split("-")[0]) for w in ranges]
    assert starts[1] - starts[0] == 100 and starts[2] - starts[1] == 200


def test_a_cut_that_raises_is_tried_again(tmp_path, repository, capsys):
    """Cut inside a chunk, a response raises IncompleteRead, which is no OSError."""
    Repository.chunked, Repository.cut = True, [100]
    download.fetch_cohort(tmp_path, subjects="B", modalities="sc", **QUIET)
    assert (tmp_path / "sub-B_sc.h5").read_bytes() == FILES[("sub-B", "sc")]
    assert len([p for p, _ in Repository.requests if p.startswith("/store/")]) == 2
    Repository.cut = [100] * download.ATTEMPTS
    assert main(["download", "hcp-ya", "--subject", "B", "--fc-only", "--out", str(tmp_path)]) == 1
    error = capsys.readouterr().err
    assert "broke 4 times" in error and "IncompleteRead" in error and "Traceback" not in error


def test_a_transfer_cut_every_time_is_an_error_and_keeps_its_part(tmp_path, repository, capsys):
    """A cut inside a response is http.client.IncompleteRead, no OSError: never a traceback."""
    Repository.cut = [10] * download.ATTEMPTS
    assert main(["download", "hcp-ya", "--subject", "B", "--sc-only", "--out", str(tmp_path)]) == 1
    assert "run the download again to take up where it stopped" in capsys.readouterr().err
    assert (tmp_path / "sub-B_sc.h5.part").stat().st_size == 10 * download.ATTEMPTS
    assert not (tmp_path / "sub-B_sc.h5").exists()
    download.fetch_cohort(tmp_path, subjects="B", modalities="sc", **QUIET)  # and later, the rest
    assert (tmp_path / "sub-B_sc.h5").read_bytes() == FILES[("sub-B", "sc")]


def test_a_whole_archive_cut_part_way_gives_the_rest_by_range(tmp_path, repository, monkeypatch):
    big = {("sub-A", "sc"): b"a" * 5000, ("sub-C", "sc"): b"c" * 5000}
    server = repository["release"]["server"]
    manifest, blobs = release(big, tutorial=("sub-A", "sub-C"), server=server)
    Repository.blobs = blobs
    Repository.ids = {name: a["id"] for name, a in manifest["archives"].items()}
    use(monkeypatch, manifest)
    Repository.cut = [512 + 5120 + 600]  # the first member and a little of the second
    lines = []
    written = download.fetch_cohort(tmp_path, report=lines.append)
    assert [p.read_bytes() for p in written] == [big[("sub-A", "sc")], big[("sub-C", "sc")]]
    assert any("after 1 of its 2 files; the rest come one by one" in line for line in lines)
    stored = [wanted for path, wanted in Repository.requests if path.startswith("/store/")]
    record = manifest["subjects"][1]["files"]["sc"]
    last = record["offset"] + record["bytes"] - 1
    assert stored[0] is None and stored[-1] == f"bytes={record['offset']}-{last}"
    assert not list(tmp_path.glob("*.part"))


def test_an_archive_that_ends_early_gives_the_rest_by_range(tmp_path, repository, monkeypatch):
    """A response cut cleanly between two files ends the stream without an error."""
    big = {("sub-A", "sc"): b"a" * 5000, ("sub-C", "sc"): b"c" * 5000}
    server = repository["release"]["server"]
    manifest, blobs = release(big, tutorial=("sub-A", "sub-C"), server=server)
    Repository.blobs = blobs
    Repository.ids = {name: a["id"] for name, a in manifest["archives"].items()}
    use(monkeypatch, manifest)
    Repository.cut = [512 + 5120]  # exactly the first member, its header and its blocks
    written = download.fetch_cohort(tmp_path, **QUIET)
    assert [p.read_bytes() for p in written] == [big[("sub-A", "sc")], big[("sub-C", "sc")]]


def test_a_guestbook_is_answered_i_agree_and_the_signed_address_used(tmp_path, repository):
    Repository.guestbook = {"id": 19, "customQuestions": [TERMS_QUESTION, {"id": 21}]}
    download.fetch_cohort(tmp_path, subjects="B", **QUIET)
    assert (tmp_path / "sub-B_fc.h5").read_bytes() == FILES[("sub-B", "fc")]
    assert Repository.answers[0] == {
        "guestbookResponse": {"answers": [{"id": 20, "value": "I agree"}]}
    }


def test_a_guestbook_asking_more_or_a_refused_signature_says_so(tmp_path, repository):
    Repository.guestbook = {"id": 19, "emailRequired": True, "customQuestions": []}
    with pytest.raises(OSError, match="asks each downloader for email"):
        download.fetch_cohort(tmp_path, subjects="B", modalities="sc", **QUIET)
    Repository.guestbook = {"id": 19, "customQuestions": [TERMS_QUESTION]}
    Repository.refuse_signed = True
    with pytest.raises(OSError, match="refused the download address it signed"):
        download.fetch_cohort(tmp_path, subjects="B", modalities="sc", **QUIET)


def test_a_signed_address_that_lapsed_is_signed_anew(tmp_path, repository):
    """The second try of a cut transfer finds its address spent, and asks for another."""
    Repository.guestbook = {"id": 19, "customQuestions": [TERMS_QUESTION]}
    Repository.single_use, Repository.cut = True, [100]
    download.fetch_cohort(tmp_path, subjects="B", modalities="sc", **QUIET)
    assert (tmp_path / "sub-B_sc.h5").read_bytes() == FILES[("sub-B", "sc")]
    assert len(Repository.answers) == 2


def test_a_refusal_by_the_server_is_not_taken_for_a_broken_connection(tmp_path, repository):
    Repository.ids = {name: number + 1000 for name, number in Repository.ids.items()}
    with pytest.raises(OSError, match="answered 404 for sc_01.tar"):
        download.fetch_cohort(tmp_path, subjects="B", modalities="sc", **QUIET)
    assert len(Repository.requests) == 1  # said at once, not tried again


# --- the listing -------------------------------------------------------------------------


def test_the_subjects_are_listed_with_their_sizes_and_nothing_fetched(
    tmp_path, monkeypatch, capsys
):
    manifest, _ = release(MORE)
    use(monkeypatch, manifest, accepted=False)  # a listing needs no terms: nothing comes

    class Pipe:
        def isatty(self):
            return False

    monkeypatch.setattr("sys.stdin", Pipe())
    monkeypatch.chdir(tmp_path)
    assert main(["download", "hcp-ya", "--list"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == ["subject", "sex", "age", "MB"]
    assert lines[1].split() == ["sub-A", "F", "26-30", "0.0", "tutorial"]
    assert lines[2].split() == ["sub-B", "F", "26-30", "0.0"]
    assert lines[-1].startswith("3 subjects, 0.0 GB of sc and fc;") and "--all" in lines[-1]
    assert not list(tmp_path.iterdir())
    assert main(["download", "hcp-ya", "--list", "--fc-only"]) == 0
    assert "GB of fc" in capsys.readouterr().out.splitlines()[-1]
    with pytest.raises(SystemExit):  # one or the other: a listing, or what to fetch
        main(["download", "hcp-ya", "--list", "--all"])


def test_the_listing_of_an_unreleased_cohort_says_so(monkeypatch, capsys):
    use(monkeypatch, {"cohort": "hcp-ya", "subjects": []}, accepted=False)
    assert main(["download", "hcp-ya", "--list"]) == 1
    assert "not been released" in capsys.readouterr().out


def test_the_shipped_listing_has_the_946():
    lines = []
    import contextlib
    import io as text_io

    with contextlib.redirect_stdout(text_io.StringIO()) as printed:
        assert main(["download", "hcp-ya", "--list"]) == 0
    lines = printed.getvalue().splitlines()
    assert len(lines) == 948 and sum(line.endswith("tutorial") for line in lines) == 11
    assert lines[-1].startswith("946 subjects, 85.1 GB of sc and fc")


# --- the Laplace-Beltrami basis ----------------------------------------------------------


class RawFiles(BaseHTTPRequestHandler):
    """Files by name, whole or by byte range, as raw.githubusercontent.com serves them."""

    files: dict = {}
    requests: list = []
    cut: list = []
    ignore_range = False

    def log_message(self, *args):
        """Keep the test output quiet."""

    def do_GET(self):
        """A file, or a range of it; 404 for a file it does not have."""
        name = self.path.rsplit("/", 1)[1]
        wanted = self.headers.get("Range")
        RawFiles.requests.append((self.path, wanted))
        data = self.files.get(name)
        if data is None:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if wanted and not self.ignore_range:
            first, last = (int(v) for v in wanted.removeprefix("bytes=").split("-"))
            body, status = data[first : last + 1], 206
        else:
            body, status = data, 200
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        if status == 206:
            self.send_header("Content-Range", f"bytes {first}-{last}/{len(data)}")
        self.end_headers()
        if self.cut:
            self.wfile.write(body[: self.cut.pop(0)])
            self.wfile.flush()
            self.close_connection = True
            return
        self.wfile.write(body)


BASIS = {"EV_LBO_ds_ico4_L.mat": b"left" * 2000, "EV_LBO_ds_ico4_R.mat": b"right" * 1500}


@pytest.fixture
def raw(monkeypatch):
    """A stand-in for GitHub's raw files, serving a basis of two small files."""
    RawFiles.files, RawFiles.requests, RawFiles.cut = dict(BASIS), [], []
    RawFiles.ignore_range = False
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), RawFiles)
    threading.Thread(target=httpd.serve_forever, args=(0.05,), daemon=True).start()
    port = httpd.server_address[1]
    url = f"http://127.0.0.1:{port}/sbci-brain/SBCI_Toolkit/{{commit}}/concon_estimate/{{name}}"
    monkeypatch.setattr(download, "BASIS_URL", url)
    monkeypatch.setattr(
        download, "BASIS_FILES", {name: (len(data), sha(data)) for name, data in BASIS.items()}
    )
    monkeypatch.setattr(download, "fetch_basis", FETCH_BASIS)
    yield
    httpd.shutdown()


def test_the_basis_is_fetched_at_its_commit_verified_and_kept(tmp_path, raw):
    lines = []
    where = download.fetch_basis(tmp_path / "lbo", report=lines.append)
    assert where == tmp_path / "lbo"
    for name, data in BASIS.items():
        assert (where / name).read_bytes() == data
    assert [path.split("/")[3] for path, _ in RawFiles.requests] == [download.BASIS_COMMIT] * 2
    assert [wanted for _, wanted in RawFiles.requests] == [
        f"bytes=0-{len(data) - 1}" for data in BASIS.values()
    ]
    assert len(lines) == 2 and "commit a558fe8" in lines[0]
    download.fetch_basis(tmp_path / "lbo", report=lines.append)
    assert len(RawFiles.requests) == 2 and len(lines) == 2  # present and correct: kept
    download.fetch_basis(tmp_path / "lbo", force=True, report=lines.append)
    assert len(RawFiles.requests) == 4


def test_a_basis_folder_that_cannot_be_made_is_named(tmp_path, monkeypatch):
    monkeypatch.undo()  # the conftest's stand-in for fetch_basis: the real one fails first
    blocked = tmp_path / "file"
    blocked.write_text("")
    with pytest.raises(OSError, match="cannot be made to hold the basis"):
        download.fetch_basis(blocked / "basis")


def test_a_basis_file_with_another_digest_is_removed(tmp_path, raw, monkeypatch):
    name = "EV_LBO_ds_ico4_R.mat"
    files = dict(download.BASIS_FILES, **{name: (len(BASIS[name]), "0" * 64)})
    monkeypatch.setattr(download, "BASIS_FILES", files)
    with pytest.raises(OSError, match="EV_LBO_ds_ico4_R.mat: SHA-256"):
        download.fetch_basis(tmp_path, report=lambda _: None)
    assert not (tmp_path / name).exists() and not (tmp_path / f"{name}.part").exists()
    assert (tmp_path / "EV_LBO_ds_ico4_L.mat").read_bytes() == BASIS["EV_LBO_ds_ico4_L.mat"]


def test_a_cut_basis_transfer_is_taken_up_and_a_server_without_ranges_refused(tmp_path, raw):
    RawFiles.cut = [1000]
    download.fetch_basis(tmp_path / "a", report=lambda _: None)
    assert RawFiles.requests[1][1] == f"bytes=1000-{len(BASIS['EV_LBO_ds_ico4_L.mat']) - 1}"
    for name, data in BASIS.items():
        assert (tmp_path / "a" / name).read_bytes() == data
    RawFiles.ignore_range, RawFiles.cut = True, [1000]  # the whole file again, when taking up
    with pytest.raises(OSError, match="does not serve parts of files"):
        download.fetch_basis(tmp_path / "b", report=lambda _: None)
    RawFiles.cut = []
    download.fetch_basis(tmp_path / "c", report=lambda _: None)  # a whole file from 0 is fine
    assert (tmp_path / "c" / "EV_LBO_ds_ico4_L.mat").read_bytes() == BASIS["EV_LBO_ds_ico4_L.mat"]


def test_sbci_basis_fetches_and_says_where_find_basis_looks(tmp_path, raw, monkeypatch, capsys):
    monkeypatch.setenv("SBCI_LBO_DIR", str(tmp_path / "lbo"))
    assert main(["basis"]) == 0
    out = capsys.readouterr().out
    assert f"the Laplace-Beltrami basis is in {tmp_path / 'lbo'}" in out
    assert "SBCI_LBO_DIR at" not in out  # where find_basis() looks: nothing more to do
    assert main(["basis", "--out", str(tmp_path / "elsewhere")]) == 0
    assert "find_basis() looks elsewhere: point SBCI_LBO_DIR at" in capsys.readouterr().out
    del RawFiles.files["EV_LBO_ds_ico4_R.mat"]
    assert main(["basis", "--out", str(tmp_path / "third"), "--force"]) == 1
    assert "answered 404 for EV_LBO_ds_ico4_R.mat" in capsys.readouterr().err


def test_the_suite_never_fetches_the_real_basis():
    """conftest.py's guard: outside the tests above, the fetch is refused."""
    with pytest.raises(OSError, match="do not fetch"):
        download.fetch_basis()


# --- PORTING.md item 38 -------------------------------------------------------------------


@pytest.mark.parametrize("text", ["[]", '"accepted"', '{"hcp-ya": "yes"}', "null"])
def test_a_terms_record_of_another_shape_is_terms_not_accepted(monkeypatch, config, text):
    """JSON, but not an object of objects: it escaped as an AttributeError or a TypeError."""
    manifest, _ = release(FILES)
    use(monkeypatch, manifest, accepted=False)
    config.mkdir()
    (config / download.TERMS_RECORD).write_text(text)
    assert not download.terms_accepted("hcp-ya")
    download.accept_terms("hcp-ya")
    assert download.terms_accepted("hcp-ya")


def test_a_download_that_fails_part_way_leaves_the_terms_beside_its_files(tmp_path, monkeypatch):
    """DATA_USE.txt was written once every file had come, so a failure left files without it."""
    manifest, blobs = release(FILES)
    use(monkeypatch, manifest)
    fetcher, calls = local_fetcher(blobs)

    def second_fails(source, destination, report):
        if calls:
            raise ConnectionResetError("connection reset by peer")
        fetcher(source, destination, report)

    with pytest.raises(ConnectionResetError):
        download.fetch_cohort(tmp_path, fetcher=second_fails, **QUIET)
    assert (tmp_path / "sub-A_sc.h5").exists() and not (tmp_path / "sub-A_fc.h5").exists()
    assert (tmp_path / "DATA_USE.txt").read_text().startswith(TERMS)


def test_manifest_csv_lists_a_subject_only_for_a_file_the_index_knows(tmp_path, monkeypatch):
    """A file of a subject's name was enough: an empty one, or a stale one being replaced."""
    manifest, blobs = release(MORE)
    use(monkeypatch, manifest)
    fetcher, _ = local_fetcher(blobs)
    download.fetch_cohort(tmp_path, modalities="sc", fetcher=fetcher, **QUIET)  # sub-A
    (tmp_path / "sub-B_sc.h5").write_bytes(b"")
    stale = tmp_path / "sub-C_sc.h5"
    stale.write_bytes(bytes(len(MORE[("sub-C", "sc")])))  # the size the index gives, not its bytes

    def cut_off(source, destination, report):
        raise ConnectionResetError("connection reset by peer")

    with pytest.raises(ConnectionResetError):
        download.fetch_cohort(tmp_path, subjects="C", modalities="sc", fetcher=cut_off, **QUIET)
    assert stale.exists()
    assert (tmp_path / "manifest.csv").read_text().splitlines()[1:] == ["sub-A,F,26-30"]


def test_one_id_may_be_any_whole_number_and_a_fraction_is_refused(tmp_path, monkeypatch):
    """np.int64(100307) and 100307.0 raised TypeErrors; [100307.0] named sub-100307.0 unknown."""
    import numpy as np

    manifest, blobs = release({("sub-100307", "sc"): b"x" * 10}, tutorial=("sub-100307",))
    use(monkeypatch, manifest)
    fetcher, _ = local_fetcher(blobs)
    for subjects in (np.int64(100307), 100307.0, [100307.0], [np.float32(100307)], "SUB-100307"):
        written = download.fetch_cohort(tmp_path, subjects=subjects, fetcher=fetcher, **QUIET)
        assert [p.name for p in written] == ["sub-100307_sc.h5"]
    for subjects in (100307.5, [np.float64(100307.5)], float("nan")):
        with pytest.raises(ValueError, match="a subject id is a name or a whole number"):
            download.fetch_cohort(tmp_path, subjects=subjects, fetcher=fetcher, **QUIET)


def test_a_listing_whose_reader_stops_reading_ends_quietly():
    """Piped into head -3, sbci download hcp-ya --list ended in a BrokenPipeError traceback.

    The pipe's reading end is closed before the command starts, as head's is
    once it has its three lines.
    """
    import os
    import subprocess
    import sys

    reader, writer = os.pipe()
    os.close(reader)
    try:
        done = subprocess.run(
            [sys.executable, "-c", "import sys; from sbci.cli import main; sys.exit(main())"]
            + ["download", "hcp-ya", "--list"],
            stdout=writer,
            stderr=subprocess.PIPE,
            timeout=300,
        )
    finally:
        os.close(writer)
    assert done.returncode == 1
    assert b"Traceback" not in done.stderr and b"BrokenPipeError" not in done.stderr


def test_an_out_that_is_a_file_is_refused_before_the_terms(tmp_path, monkeypatch, config, capsys):
    """--out naming a file recorded the terms, then failed with a bare [Errno 17]."""
    manifest, blobs = release(FILES)
    use(monkeypatch, manifest, accepted=False)
    fetcher, calls = local_fetcher(blobs)
    taken = tmp_path / "hcp-ya"
    taken.write_text("a file")

    class Terminal:
        def isatty(self):
            return True

    monkeypatch.setattr("sys.stdin", Terminal())
    monkeypatch.setattr("builtins.input", lambda prompt="": pytest.fail("the terms were asked for"))
    for out in (taken, taken / "inside"):
        with pytest.raises(NotADirectoryError, match="hcp-ya is a file"):
            download.fetch_cohort(out, fetcher=fetcher, accept_terms=True, **QUIET)
        for flags in ([], ["--accept-terms"]):
            assert main(["download", "hcp-ya", "--out", str(out), *flags]) == 1
            assert "hcp-ya is a file" in capsys.readouterr().err
    assert not calls and not (config / download.TERMS_RECORD).exists()
    assert taken.read_text() == "a file"


# --- the review of 23 November 2026 -------------------------------------------------


def test_the_guestbook_as_unc_lists_it_is_answered_in_its_own_words(tmp_path, repository):
    """UNC's guestbook gives its question's words as ``question``, in a sentence (A6-03)."""
    assert download.GUESTBOOK_QUESTION == TERMS_QUESTION["question"]
    Repository.guestbook = UNC_GUESTBOOK
    download.fetch_cohort(tmp_path, subjects="B", modalities="sc", **QUIET)
    assert (tmp_path / "sub-B_sc.h5").read_bytes() == FILES[("sub-B", "sc")]
    assert Repository.answers == [AGREED]


def test_a_guestbook_question_other_than_the_terms_is_refused_not_answered(tmp_path, repository):
    """Every required question was answered "I agree", whatever it asked (A6-03)."""
    research = {"id": 21, "question": "Describe the research you will use these data for"}
    restricted = {"id": 22, "question": "Have you been approved for HCP Restricted Data?"}
    for asked in (research, restricted):
        question = dict(asked, required=True, type="textarea", displayOrder=1, hidden=False)
        Repository.guestbook = dict(UNC_GUESTBOOK, customQuestions=[TERMS_QUESTION, question])
        with pytest.raises(OSError, match="is not the question sbci answers") as raised:
            download.fetch_cohort(tmp_path, subjects="B", modalities="sc", **QUIET)
        assert asked["question"] in str(raised.value) and "browser" in str(raised.value)
    # nor is the terms question cut short, or one whose words cannot be read
    for words in ('Type "I agree"', None):
        Repository.guestbook = dict(
            UNC_GUESTBOOK, customQuestions=[dict(TERMS_QUESTION, question=words)]
        )
        with pytest.raises(OSError, match="is not the question sbci answers"):
            download.fetch_cohort(tmp_path, subjects="B", modalities="sc", **QUIET)
    assert Repository.answers == [] and not (tmp_path / "sub-B_sc.h5").exists()
    # its words in another case, spacing or quote marks are the same question
    curly = TERMS_QUESTION["question"].replace('"', "\u201c", 1).replace('"', "\u201d", 1)
    reworded = "  " + curly.upper().replace(" ", "   ").rstrip(".") + " "
    Repository.guestbook = dict(
        UNC_GUESTBOOK, customQuestions=[dict(TERMS_QUESTION, question=reworded)]
    )
    download.fetch_cohort(tmp_path, subjects="B", modalities="sc", **QUIET)
    assert Repository.answers == [AGREED]
    # and the index may give the question other words
    repository["release"]["guestbook_question"] = "I accept the HCP terms"
    asked = dict(TERMS_QUESTION, question="I accept the HCP terms.")
    Repository.guestbook = dict(UNC_GUESTBOOK, customQuestions=[asked])
    download.fetch_cohort(tmp_path / "again", subjects="B", modalities="sc", **QUIET)
    assert (tmp_path / "again" / "sub-B_sc.h5").read_bytes() == FILES[("sub-B", "sc")]


def test_a_filesystem_without_locks_warns_and_goes_on(tmp_path, repository, monkeypatch):
    """ENOLCK from flock was taken for another download's lock: none could succeed (A6-04)."""
    import errno
    import fcntl
    import os

    real = fcntl.flock

    def no_locks(handle, operation):
        raise OSError(errno.ENOLCK, os.strerror(errno.ENOLCK))

    monkeypatch.setattr(fcntl, "flock", no_locks)
    with pytest.warns(RuntimeWarning, match="keeps no file locks"):
        written = download.fetch_cohort(tmp_path, subjects="B", **QUIET)
    assert [p.read_bytes() for p in written] == [FILES[("sub-B", m)] for m in ("sc", "fc")]
    assert not list(tmp_path.glob("*.lock"))

    def broken(handle, operation):
        raise OSError(errno.EIO, os.strerror(errno.EIO))

    monkeypatch.setattr(fcntl, "flock", broken)
    with pytest.raises(OSError, match="could not be locked") as raised:
        download.fetch_cohort(tmp_path / "eio", subjects="B", **QUIET)
    assert "another download" not in str(raised.value)
    monkeypatch.setattr(fcntl, "flock", real)
    held = tmp_path / "held"  # a lock really held is still another download's
    held.mkdir()
    with download._owned(held / "sub-B_sc.h5.part", "sub-B_sc.h5"):
        with pytest.raises(OSError, match="another download is writing sub-B_sc.h5"):
            download.fetch_cohort(tmp_path / "held", subjects="B", modalities="sc", **QUIET)


def test_nothing_is_written_through_a_link_planted_in_the_folder(tmp_path, repository):
    """The .part, DATA_USE.txt and the lock followed links: bytes went outside (A6-16)."""
    victim = tmp_path / "victim.txt"
    victim.write_text("my notes\n" * 10)
    out = tmp_path / "out"
    out.mkdir()
    for planted in ("DATA_USE.txt", "sub-B_sc.h5.part", "sub-B_sc.h5.part.lock"):
        (out / planted).symlink_to(victim)
        before = len(Repository.requests)
        with pytest.raises(OSError, match=f"{planted} is a symbolic link"):
            download.fetch_cohort(out, subjects="B", modalities="sc", **QUIET)
        assert victim.read_text() == "my notes\n" * 10
        assert len(Repository.requests) == before  # refused before anything was asked for
        (out / planted).unlink()
    (out / "manifest.csv").unlink(missing_ok=True)  # written by the refused runs
    (out / "manifest.csv").symlink_to(victim)  # a link where the table goes is left alone
    (out / "sub-B_fc.h5").symlink_to(victim)  # a link where a file goes is replaced, not written
    download.fetch_cohort(out, subjects="B", **QUIET)
    assert victim.read_text() == "my notes\n" * 10
    assert (out / "manifest.csv").is_symlink()
    assert not (out / "sub-B_fc.h5").is_symlink()
    assert (out / "sub-B_fc.h5").read_bytes() == FILES[("sub-B", "fc")]
    copy = tmp_path / "copy"  # a link to a good copy, as a lab's, is read and kept
    copy.mkdir()
    (copy / "sub-B_sc.h5").symlink_to(out / "sub-B_sc.h5")
    before = len(Repository.requests)
    download.fetch_cohort(copy, subjects="B", modalities="sc", **QUIET)
    assert (copy / "sub-B_sc.h5").is_symlink() and len(Repository.requests) == before


def test_a_link_put_there_between_the_look_and_the_open_is_refused(tmp_path, monkeypatch):
    """O_NOFOLLOW makes the open itself refuse a link the look did not see (A6-16)."""
    import os

    if not hasattr(os, "O_NOFOLLOW"):
        pytest.skip("no O_NOFOLLOW on this system")
    victim = tmp_path / "victim.txt"
    victim.write_text("my notes\n")
    link = tmp_path / "sub-B_sc.h5.part"
    link.symlink_to(victim)
    looks, real = [], download._no_link

    def the_first_look_sees_nothing(path):
        looks.append(path)
        if len(looks) > 1:
            real(path)

    monkeypatch.setattr(download, "_no_link", the_first_look_sees_nothing)
    with pytest.raises(OSError, match="is a symbolic link"):
        download._open_writable(link, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
    assert victim.read_text() == "my notes\n" and len(looks) == 2


def test_what_the_download_writes_keeps_the_mode_open_gives(tmp_path):
    """Made with 0o644 whatever the umask, a shared folder's files lost the group's write."""
    import os

    old = os.umask(0o002)
    try:
        download._write_text(tmp_path / "DATA_USE.txt", "terms\n")
        with open(tmp_path / "plain.txt", "w", encoding="utf-8") as handle:
            handle.write("terms\n")
    finally:
        os.umask(old)
    for name in ("DATA_USE.txt", "plain.txt"):
        assert (tmp_path / name).stat().st_mode & 0o777 == 0o664
    assert (tmp_path / "DATA_USE.txt").read_bytes() == (tmp_path / "plain.txt").read_bytes()


def test_a_lock_let_go_and_removed_is_not_taken_by_two_downloads(tmp_path, monkeypatch):
    """A let go, then removed the sidecar: B locked the old file, C a new one (A6-10)."""
    import fcntl

    partial = tmp_path / "sub-X_sc.h5.part"
    first = download._owned(partial, "sub-X_sc.h5")  # A
    first.__enter__()
    real, calls = fcntl.flock, []

    def as_the_first_lets_go(handle, operation):
        # B opened the sidecar while A held it, and asks for the lock as A lets go
        if not calls:
            first.__exit__(None, None, None)
        calls.append(handle)
        return real(handle, operation)

    monkeypatch.setattr(fcntl, "flock", as_the_first_lets_go)
    with download._owned(partial, "sub-X_sc.h5"):  # B
        assert len(calls) == 2  # its first lock was on a sidecar gone: taken again
        monkeypatch.setattr(fcntl, "flock", real)
        with pytest.raises(OSError, match="another download is writing sub-X_sc.h5"):
            with download._owned(partial, "sub-X_sc.h5"):  # C, while B holds the part
                pass
    assert not partial.with_name(partial.name + ".lock").exists()


def test_without_locks_a_download_removes_only_its_own_sidecar(tmp_path, monkeypatch):
    """With no locks to take, a download that ended removed the next one's sidecar (A6-10)."""
    import errno
    import fcntl
    import os

    def no_locks(handle, operation):
        raise OSError(errno.ENOLCK, os.strerror(errno.ENOLCK))

    monkeypatch.setattr(fcntl, "flock", no_locks)
    partial = tmp_path / "sub-X_sc.h5.part"
    lock = partial.with_name(partial.name + ".lock")
    a, b, d = (download._owned(partial, "sub-X_sc.h5") for _ in range(3))
    with pytest.warns(RuntimeWarning, match="keeps no file locks"):
        a.__enter__()
    b.__enter__()  # no lock to refuse it: the warning said to run one at a time
    a.__exit__(None, None, None)  # its sidecar, still under the name, goes
    assert not lock.exists()
    d.__enter__()  # a new sidecar
    b.__exit__(None, None, None)  # not B's: left for D
    assert lock.exists()
    d.__exit__(None, None, None)
    assert not lock.exists()


def test_a_busy_server_is_asked_again_after_its_retry_after(tmp_path, repository, monkeypatch):
    """One 503 ended an 85 GB run; 429, 500, 502, 503 and 504 are asked again (A6-08)."""
    pauses = []
    monkeypatch.setattr(download.time, "sleep", pauses.append)
    Repository.busy = [
        (503, None),
        (429, "7"),
        (503, "100000"),
        (502, "Wed, 21 Oct 2015 07:28:00 GMT"),
    ]
    download.fetch_cohort(tmp_path, subjects="B", modalities="sc", **QUIET)
    assert (tmp_path / "sub-B_sc.h5").read_bytes() == FILES[("sub-B", "sc")]
    assert pauses == [2.0, 7.0, download.LONGEST_PAUSE, 0.0]  # 2, 4 ..., or its own, bounded
    Repository.busy = [(503, None)] * download.BUSY_TRIES
    with pytest.raises(OSError, match="answered 503 for fc_01.tar 5 times, so it is busy"):
        download.fetch_cohort(tmp_path, subjects="B", modalities="fc", **QUIET)
    Repository.busy = [(404, None)]  # not busy: said at once
    pauses.clear()
    with pytest.raises(OSError, match="answered 404 for fc_01.tar"):
        download.fetch_cohort(tmp_path, subjects="B", modalities="fc", **QUIET)
    assert pauses == []


def test_a_guestbook_answer_is_posted_again_only_where_it_was_not_taken(
    tmp_path, repository, monkeypatch
):
    """Dataverse records an answer when it is posted: a POST is asked again on 429 and 503."""
    pauses = []
    monkeypatch.setattr(download.time, "sleep", pauses.append)
    Repository.guestbook = UNC_GUESTBOOK
    Repository.busy_post = [(503, "1"), (429, None)]
    download.fetch_cohort(tmp_path, subjects="B", modalities="sc", **QUIET)
    assert (tmp_path / "sub-B_sc.h5").read_bytes() == FILES[("sub-B", "sc")]
    assert len(Repository.posts) == 3 and Repository.answers == [AGREED]
    assert pauses == [1.0, 4.0]
    for status in (500, 502, 504):  # the answer may have been recorded: not posted again
        Repository.posts, Repository.busy_post = [], [(status, None)]
        with pytest.raises(OSError, match=f"answered {status}"):
            download.fetch_cohort(tmp_path / str(status), subjects="B", modalities="sc", **QUIET)
        assert len(Repository.posts) == 1


def test_the_pause_is_the_retry_after_in_seconds_or_as_a_date():
    """RFC 9110 gives Retry-After as seconds or an HTTP date, in any of its three forms."""
    from datetime import datetime, timedelta, timezone
    from email.message import Message
    from email.utils import format_datetime
    from urllib.error import HTTPError

    def busy(after):
        headers = Message()
        if after is not None:
            headers["Retry-After"] = after
        return HTTPError("http://127.0.0.1:1/x", 503, "Service Unavailable", headers, None)

    soon = datetime.now(timezone.utc) + timedelta(seconds=30)
    assert download._pause(busy("7"), 1) == 7.0
    assert download._pause(busy(None), 3) == 8.0
    assert download._pause(busy("100000"), 1) == download.LONGEST_PAUSE
    for date in (
        format_datetime(soon, usegmt=True),  # IMF-fixdate
        soon.strftime("%A, %d-%b-%y %H:%M:%S GMT"),  # the obsolete RFC 850 form
        soon.strftime("%a %b %d %H:%M:%S %Y"),  # asctime's, which carries no zone: UTC
    ):
        assert 25 < download._pause(busy(date), 1) <= 30
    assert download._pause(busy("Wed, 21 Oct 2015 07:28:00 GMT"), 1) == 0.0  # gone by
    for odd in ("\u00b2", "soon", "-5", "1.5", "Wed, 32 Oct 2015 07:28:00 GMT"):
        assert download._pause(busy(odd), 2) == 4.0  # neither seconds nor a date


def test_a_server_that_cannot_be_reached_is_said_so(tmp_path, repository, monkeypatch):
    """A refused connection read "the connection broke 4 times while ... was sending" (A6-14)."""
    import socket

    pauses = []
    monkeypatch.setattr(download.time, "sleep", pauses.append)
    with socket.socket() as probe:  # a port with nothing listening
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    repository["release"]["server"] = f"http://127.0.0.1:{port}"
    for subjects in (None, "B"):  # read whole first, and by range
        lines = []
        with pytest.raises(OSError, match=f"could not reach http://127.0.0.1:{port}: the conn"):
            download.fetch_cohort(tmp_path, subjects=subjects, report=lines.append)
        assert pauses == [2, 4, 6]  # a server restarting refuses too: tried again
        assert not any("broke" in line for line in lines)
        pauses.clear()


def test_what_will_not_mend_in_seconds_is_said_at_once(tmp_path, repository, monkeypatch):
    """A certificate that does not verify, or a name that does not exist, is not retried."""
    import socket
    import ssl
    from urllib.error import URLError

    pauses = []
    monkeypatch.setattr(download.time, "sleep", pauses.append)
    certificate = ssl.SSLCertVerificationError(1, "certificate verify failed")
    unknown = socket.gaierror(socket.EAI_NONAME, "nodename nor servname provided, or not known")
    for reason, said in ((certificate, "its certificate"), (unknown, "its name could not")):

        def refuse(request, timeout, reason=reason):
            raise URLError(reason)

        monkeypatch.setattr(download, "_urlopen", refuse)
        for subjects in (None, "B"):
            with pytest.raises(OSError, match=f"could not reach http.*: {said}"):
                download.fetch_cohort(tmp_path, subjects=subjects, **QUIET)
    assert pauses == []
    later = socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution")
    assert download._unreachable(URLError(later)) == (
        "its name could not be resolved (Temporary failure in name resolution)",
        False,  # the resolver's "try again": tried again
    )
    assert download._unreachable(ConnectionResetError(54, "reset")) is None  # a break


def test_a_part_another_transfer_left_is_fetched_again_from_its_first_byte(tmp_path, repository):
    """It was taken up, failed its SHA-256, and the error blamed the published file (A6-15)."""
    record = repository["subjects"][1]["files"]["sc"]
    for stale in (b"Z" * 100, b"Z" * record["bytes"]):  # cut short, or as long as the file
        (tmp_path / "sub-B_sc.h5.part").write_bytes(stale)
        Repository.requests, lines = [], []
        download.fetch_cohort(tmp_path, subjects="B", modalities="sc", report=lines.append)
        assert (tmp_path / "sub-B_sc.h5").read_bytes() == FILES[("sub-B", "sc")]
        assert any("fetching it again from the first byte" in line for line in lines)
        ranges = [w for p, w in Repository.requests if p.startswith("/store/")]
        assert ranges[-1].startswith(f"bytes={record['offset']}-")  # the file from byte 0
        assert len(ranges) == (2 if len(stale) < record["bytes"] else 1)  # the part taken up
        (tmp_path / "sub-B_sc.h5").unlink()
    # a part of the file itself is taken up once, and nothing more is asked
    (tmp_path / "sub-B_fc.h5.part").write_bytes(FILES[("sub-B", "fc")][:150])
    Repository.requests = []
    download.fetch_cohort(tmp_path, subjects="B", modalities="fc", **QUIET)
    assert len([p for p, _ in Repository.requests if p.startswith("/store/")]) == 1
    # a published file that has changed is fetched once without a part, twice with one
    name = "sc_01.tar"
    blob = bytearray(Repository.blobs[name])
    blob[record["offset"]] ^= 0xFF
    Repository.blobs = dict(Repository.blobs, **{name: bytes(blob)})
    for part in (False, True):
        if part:
            (tmp_path / "sub-B_sc.h5.part").write_bytes(b"Z" * 100)
        Repository.requests = []
        with pytest.raises(OSError, match="does not match"):
            download.fetch_cohort(tmp_path, subjects="B", modalities="sc", **QUIET)
        assert len([p for p, _ in Repository.requests if p.startswith("/store/")]) == 1 + part
        assert not (tmp_path / "sub-B_sc.h5.part").exists()


def test_a_stale_part_of_the_basis_is_fetched_again_too(tmp_path, raw):
    """fetch_basis takes up a part as fetch_cohort does, and so is fetched again (A6-15)."""
    name = "EV_LBO_ds_ico4_L.mat"
    (tmp_path / f"{name}.part").write_bytes(b"Z" * 100)
    lines = []
    download.fetch_basis(tmp_path, report=lines.append)
    assert (tmp_path / name).read_bytes() == BASIS[name]
    assert any("fetching it again from the first byte" in line for line in lines)
    assert [w for _, w in RawFiles.requests][:2] == [
        f"bytes=100-{len(BASIS[name]) - 1}",
        f"bytes=0-{len(BASIS[name]) - 1}",
    ]


def test_a_wanted_member_that_is_no_file_comes_by_range(tmp_path, repository, monkeypatch):
    """Served as a directory, it raised AttributeError: 'NoneType' has no 'read' (A6-11)."""
    server = repository["release"]["server"]
    manifest, blobs = release(FILES, server=server)
    name = "sc_tutorial.tar"
    blob = bytearray(blobs[name])
    with tarfile.open(fileobj=io.BytesIO(bytes(blob))) as tar:
        header = tar.getmember("sc/sub-A_sc.h5").offset
    blob[header + 156 : header + 157] = tarfile.DIRTYPE  # the header says directory
    blob[header + 148 : header + 156] = b" " * 8
    blob[header + 148 : header + 156] = b"%06o\0 " % sum(blob[header : header + 512])
    Repository.blobs = dict(blobs, **{name: bytes(blob)})  # the bytes at the offset unchanged
    Repository.ids = {n: a["id"] for n, a in manifest["archives"].items()}
    use(monkeypatch, manifest)
    lines = []
    written = download.fetch_cohort(tmp_path, report=lines.append)
    assert written[0].read_bytes() == FILES[("sub-A", "sc")]
    assert any("is not a regular file; it comes by range" in line for line in lines)
    first = manifest["subjects"][0]["files"]["sc"]["offset"]
    asked = [w for p, w in Repository.requests if p == f"/store/{Repository.ids[name]}"]
    assert asked == [None, f"bytes={first}-{first + len(FILES[('sub-A', 'sc')]) - 1}"]


def test_the_refusal_says_where_to_read_the_terms_and_where_they_are_kept(
    tmp_path, monkeypatch, config, capsys
):
    """The command's refusal said "having read them", not where, nor where they are kept (B1-02)."""
    manifest, blobs = release(FILES)
    use(monkeypatch, manifest, accepted=False)
    fetcher, calls = local_fetcher(blobs)

    class Pipe:
        def isatty(self):
            return False

    monkeypatch.setattr("sys.stdin", Pipe())
    assert main(["download", "hcp-ya", "--out", str(tmp_path / "out")]) == 1
    said = " ".join(capsys.readouterr().err.split())
    with pytest.raises(download.TermsNotAccepted) as raised:
        download.fetch_cohort(tmp_path / "out", fetcher=fetcher, **QUIET)
    for refusal in (said, " ".join(str(raised.value).split())):
        assert f"({download.TERMS_URL})" in refusal  # where to read them
        assert f"recorded in {config / download.TERMS_RECORD}" in refusal  # where they go
        assert "run `sbci download hcp-ya` yourself in a terminal" in refusal  # the command
    assert not calls and not (tmp_path / "out").exists()
    assert not (config / download.TERMS_RECORD).exists()


def test_a_person_accepts_the_terms_and_an_assistant_stops_and_asks(
    tmp_path, monkeypatch, config, capsys
):
    """Both refusals ended "or, having read them, pass --accept-terms", which an agent does (F1).

    The command's refusal without a terminal, fetch_cohort's TermsNotAccepted and the
    prompt itself now say that a person accepts the terms, at the prompt in a terminal;
    that a script the person has authorized may pass the switch, each its own; and that an
    automated assistant stops and asks the person.
    """
    manifest, blobs = release(FILES)
    use(monkeypatch, manifest, accepted=False)
    fetcher, calls = local_fetcher(blobs)

    class Pipe:
        def isatty(self):
            return False

    monkeypatch.setattr("sys.stdin", Pipe())
    assert main(["download", "hcp-ya", "--out", str(tmp_path / "out")]) == 1
    said = " ".join(capsys.readouterr().err.split())
    with pytest.raises(download.TermsNotAccepted) as raised:
        download.fetch_cohort(tmp_path / "out", fetcher=fetcher, **QUIET)
    python = " ".join(str(raised.value).split())
    for refusal, switch in ((said, "--accept-terms"), (python, "accept_terms=True")):
        assert "A person must accept them once on this machine" in refusal
        assert "run `sbci download hcp-ya` yourself in a terminal" in refusal
        assert f"A script that person has authorized may pass {switch}" in refusal
        assert refusal.endswith("An automated assistant must stop here and ask the person.")
        assert "having read them" not in refusal
    assert not calls and not (tmp_path / "out").exists()
    person = Terminal("no\n")  # at a terminal, the prompt says it too, above the question
    monkeypatch.setattr("sys.stdin", person)
    monkeypatch.setattr("sys.stderr", person)
    assert main(["download", "hcp-ya", "--out", str(tmp_path / "out")]) == 1
    seen = " ".join("".join(person.shown).split())
    told = "A person accepts these terms, once on this machine; an automated assistant must stop"
    assert told in seen and seen.index(told) < seen.index('Type "I agree"')
    assert not calls and not (config / download.TERMS_RECORD).exists()


def test_the_terms_are_shown_on_stderr_so_a_redirected_output_hides_nothing(
    tmp_path, monkeypatch, config, capsys
):
    """With `> log.txt` the terms went to the file and the person typed blind (A6-09)."""
    manifest, _ = release(FILES)
    use(monkeypatch, manifest, accepted=False)
    person = Terminal("no\n")
    monkeypatch.setattr("sys.stdin", person)
    monkeypatch.setattr("sys.stderr", person)
    assert main(["download", "hcp-ya", "--out", str(tmp_path)]) == 1
    seen = "".join(person.shown)
    assert download.TERMS_URL in seen and 'Type "I agree"' in seen
    assert capsys.readouterr().out == ""  # nothing of the terms in the redirected output
    assert not (config / download.TERMS_RECORD).exists()


def test_no_answer_is_taken_where_the_terms_would_go_unseen(tmp_path, monkeypatch, config, capsys):
    """A terminal on stdin but stderr sent elsewhere: the question is not asked at all (A6-09)."""
    manifest, _ = release(FILES)
    use(monkeypatch, manifest, accepted=False)
    person = Terminal("I agree\n")
    person.readline = lambda: pytest.fail("asked with the terms out of sight")
    monkeypatch.setattr("sys.stdin", person)  # stderr stays captured: no terminal
    assert main(["download", "hcp-ya", "--out", str(tmp_path)]) == 1
    printed = capsys.readouterr()
    assert "without redirecting standard error" in printed.err and printed.out == ""
    assert not person.shown and not (config / download.TERMS_RECORD).exists()


def test_the_record_is_of_the_words_shown_and_says_how_and_where(
    tmp_path, monkeypatch, config, capsys
):
    """The digest covered words never shown; --accept-terms recorded without a word (A6-21)."""
    manifest, blobs = release(FILES)
    use(monkeypatch, manifest, accepted=False)
    fetcher, _ = local_fetcher(blobs)
    real = download.fetch_cohort
    monkeypatch.setattr(download, "fetch_cohort", lambda *a, **k: real(*a, **k, fetcher=fetcher))
    person = Terminal("I agree\n")
    monkeypatch.setattr("sys.stdin", person)
    monkeypatch.setattr("sys.stderr", person)
    assert main(["download", "hcp-ya", "--out", str(tmp_path / "a")]) == 0
    seen = "".join(person.shown)
    shown = seen.split(download.TERMS_RULE + "\n")[1]  # the words between the rules
    assert shown == download.terms_text("hcp-ya") == TERMS
    entry = json.loads((config / download.TERMS_RECORD).read_text())["hcp-ya"]
    assert entry["terms_sha256"] == sha(shown.encode())
    assert entry["how"] == 'typed "I agree" at the prompt of sbci download'
    record = config / download.TERMS_RECORD
    assert seen.index(f"records the acceptance in {record}") < seen.index('Type "I agree"')
    # a script's acceptance says where it went, and how
    monkeypatch.setenv("SBCI_CONFIG_DIR", str(tmp_path / "script-config"))
    lines = []
    real(tmp_path / "b", fetcher=fetcher, accept_terms=True, report=lines.append)
    record = tmp_path / "script-config" / download.TERMS_RECORD
    assert any("recorded as accepted on this machine" in x and str(record) in x for x in lines)
    assert json.loads(record.read_text())["hcp-ya"]["how"] == "accept_terms=True (--accept-terms)"


def test_a_record_written_before_how_was_kept_still_stands(tmp_path, monkeypatch, config):
    """The digest is of the same words as before: an earlier acceptance still stands (A6-21)."""
    manifest, _ = release(FILES)
    use(monkeypatch, manifest, accepted=False)
    config.mkdir()
    old = {"terms_sha256": sha(TERMS.encode()), "accepted": "2026-10-15T13:00:00+00:00"}
    (config / download.TERMS_RECORD).write_text(json.dumps({"hcp-ya": old}))
    assert download.terms_accepted("hcp-ya")
    download.accept_terms("hcp-ya")  # accepted again, by the function, as a script may
    entry = json.loads((config / download.TERMS_RECORD).read_text())["hcp-ya"]
    assert entry["terms_sha256"] == old["terms_sha256"] and entry["how"] == "accept_terms()"
