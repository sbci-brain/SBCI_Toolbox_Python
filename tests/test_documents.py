"""The user pages, checked as code: no code block on them accepts the HCP's terms (F1).

The user pages are what a user reads to work with the package: README.md, USAGE.md,
VERIFICATION.md, docs/RESULTS.md, docs/figures/README.md and the READMEs of notebooks/,
scripts/ and tools/. The development record (PORTING.md, BLUEPRINT.md, SPEC_QUESTIONS.md,
docs/review-*.md) says what was done and decided, and is not read here.

A person accepts the HCP's data use terms, at the prompt of ``sbci download hcp-ya`` in a
terminal. A code block is copied and run as it stands, by a person or by an automated
assistant, so none may accept them for whoever runs it: no ``accept_terms=True``, no
``--accept-terms``, no call of ``accept_terms()``. Prose may describe the switch, and who
it is for.

Nothing runs and nothing reaches the network; the module takes a fraction of a second.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

USER_PAGES = (
    "README.md",
    "USAGE.md",
    "VERIFICATION.md",
    "docs/RESULTS.md",
    "docs/figures/README.md",
    "notebooks/README.md",
    "scripts/README.md",
    "tools/README.md",
)

#: What accepts the HCP's terms in code: the switch, in Python or on a command line, or a call.
ACCEPTS_TERMS = re.compile(r"accept_terms\s*=\s*True|--accept-terms|\baccept_terms\(")


def _page(name: str) -> str:
    path = ROOT / name
    if not path.is_file():
        pytest.skip(f"no {name} beside the tests")
    return path.read_text(encoding="utf-8")


def code_blocks(text: str) -> list[tuple[str, int, list[str]]]:
    """Every fenced code block: ``(language, line number of the fence, lines)``."""
    blocks, lines, i = [], text.splitlines(), 0
    while i < len(lines):
        opening = re.match(r"^\s*(`{3,}|~{3,})\s*([\w+-]*)", lines[i])
        if not opening:
            i += 1
            continue
        fence, language, start = opening.group(1), opening.group(2).lower(), i + 1
        body, i = [], i + 1
        while i < len(lines) and not re.match(rf"^\s*{re.escape(fence)}\s*$", lines[i]):
            body.append(lines[i])
            i += 1
        blocks.append((language, start, body))
        i += 1
    return blocks


def terms_accepted_in_blocks(text: str) -> list[str]:
    """The lines of the page's code blocks that accept the terms, with their line numbers."""
    found = []
    for _, start, body in code_blocks(text):
        for offset, line in enumerate(body):
            if ACCEPTS_TERMS.search(line):
                found.append(f"line {start + 1 + offset}: {line.strip()}")
    return found


@pytest.mark.parametrize("name", USER_PAGES)
def test_no_code_block_accepts_the_hcp_terms(name):
    """The README's quick start and VERIFICATION's cohort check accepted them (F1)."""
    found = terms_accepted_in_blocks(_page(name))
    assert not found, f"{name}: a person accepts the terms at a terminal:\n" + "\n".join(found)


def test_the_reader_finds_what_accepts_and_what_does_not():
    """The reader sees through fences and prose alike, and finds each form of acceptance."""
    page = "\n".join(
        [
            "Prose may name `--accept-terms` and `accept_terms=True`.",
            "```bash",
            "sbci download hcp-ya --out hcp-ya",
            "sbci download hcp-ya --accept-terms",
            "```",
            "~~~python",
            "fetch_cohort(out='hcp-ya', accept_terms = True)",
            "sbci.download.accept_terms('hcp-ya')",
            "fetch_cohort(out='hcp-ya')",
            "~~~",
        ]
    )
    assert terms_accepted_in_blocks(page) == [
        "line 4: sbci download hcp-ya --accept-terms",
        "line 7: fetch_cohort(out='hcp-ya', accept_terms = True)",
        "line 8: sbci.download.accept_terms('hcp-ya')",
    ]
