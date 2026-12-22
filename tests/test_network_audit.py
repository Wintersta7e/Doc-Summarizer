# SPDX-License-Identifier: MIT
"""The offline promise: no flow the user did not say yes to opens a connection.

Each flow runs with every connect and name lookup refused and logged, while a
download server, a proxy and a token are all configured, so a stray transfer
has somewhere to go and shows up as an attempt.

The transfer itself has one home: ``acquisition`` is the only module that
imports a network client, and every connection a download opens is its own.
"""

from __future__ import annotations

import ast
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from docsummarizer import cli
from docsummarizer.acquisition import AcquisitionCancelledError, download, partial_path
from tests import render_fakes
from tests.acquisition_fakes import (
    FakeHub,
    count_connections,
    entry_for,
    payload,
    refuse_connections,
)
from tests.cli_support import (
    FakeFactory,
    fake_native,
    fake_report,
    present_verified,
    run_cli,
    synthetic_catalog,
)
from tests.test_acquisition_transfer import _fetch, _files, _ignore, _part_has, _use

if TYPE_CHECKING:
    from collections.abc import Iterator

_LOG = logging.getLogger(__name__)
_DOC = "notes.txt"
_SRC = Path(__file__).resolve().parents[1] / "src"
_MIB = 1024 * 1024

# The modules a program opens a connection with.
_NETWORK_CLIENTS = (
    "http.client",
    "httpx",
    "huggingface_hub",
    "requests",
    "socket",
    "urllib.request",
)

# Where a stray request would go: a closed loopback port, through a proxy, signed.
_NETWORK_ENV = (
    ("HF_ENDPOINT", "http://127.0.0.1:9"),
    ("HTTPS_PROXY", "http://127.0.0.1:9"),
    ("HF_TOKEN", "test-token"),
)


def test_no_click_flows_open_no_socket(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The CLI opens no connection without the model, off a console or told no, nor with it.

    Catches the CLI downloading the model without asking first.
    """
    entry, data = synthetic_catalog(monkeypatch, tmp_path)
    _ = fake_native(monkeypatch, fake_report(gpu=False), chat_format=render_fakes)
    _ = FakeFactory().install(monkeypatch)
    doc = tmp_path / _DOC
    _ = doc.write_text("some text", encoding="utf-8")
    for name, value in _NETWORK_ENV:
        monkeypatch.setenv(name, value)
    attempts = refuse_connections(monkeypatch)
    flows: dict[str, tuple[int | str | None, int]] = {}

    def flow(name: str, answers: list[str] | None) -> None:
        before = len(attempts)
        result = run_cli([str(doc)], stdin_lines=answers, tty=answers is not None)
        flows[name] = (result.code, len(attempts) - before)
        _LOG.info("%s: exit %s, %d connections", name, *flows[name])

    flow("CLI, model missing, no console", None)
    flow("CLI, model missing, answered no", ["n\n"])
    _ = present_verified(entry, data)
    flow("CLI, model present", None)

    # Equal to all three rows, so a run that skipped a flow, or all of them, fails too.
    assert flows == {
        "CLI, model missing, no console": (cli.EXIT_UNAVAILABLE, 0),
        "CLI, model missing, answered no": (cli.EXIT_UNAVAILABLE, 0),
        "CLI, model present": (cli.EXIT_OK, 0),
    }, attempts


def _imported(tree: ast.Module) -> Iterator[str]:
    """Every dotted name an import statement of ``tree`` could load, at any depth."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            yield node.module
            yield from (f"{node.module}.{alias.name}" for alias in node.names)


def _imports_a_client(source: str) -> bool:
    return any(
        name == client or name.startswith(f"{client}.")
        for name in _imported(ast.parse(source))
        for client in _NETWORK_CLIENTS
    )


@pytest.mark.parametrize(
    ("statement", "expected"),
    [
        ("import httpx", True),
        ("import urllib.request", True),
        ("from huggingface_hub import hf_hub_download", True),
        ("from requests.adapters import HTTPAdapter", True),
        ("from urllib import request", True),
        ("from http import client", True),
        ("def fetch():\n    import socket", True),
        ("from http import HTTPStatus", False),
        ("from urllib.parse import urlsplit", False),
        ("import socketserver", False),
    ],
)
def test_client_scan_reads_every_import_form(statement: str, *, expected: bool) -> None:
    """A client counts however it is imported; its harmless neighbours do not."""
    assert _imports_a_client(statement) is expected


def test_one_module_imports_a_network_client() -> None:
    """Catches a second module that could reach the network without the transfer's checks."""
    files = sorted((_SRC / "docsummarizer").rglob("*.py"))
    importers = [
        path.relative_to(_SRC).as_posix()
        for path in files
        if _imports_a_client(path.read_text(encoding="utf-8"))
    ]
    _LOG.info("files scanned: %d", len(files))
    _LOG.info("client importers: %s", importers)
    assert files
    assert importers == ["docsummarizer/acquisition.py"]


def test_connections_belong_to_acquisition(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A stopped, a resumed and a redirected download connect from ``acquisition`` alone.

    Catches a connection opened by any other module of the package, or by a
    library on a thread of its own.
    """
    data = payload(8 * _MIB)
    entry = entry_for(data)
    resumed, redirected = tmp_path / "resumed", tmp_path / "redirected"
    resumed.mkdir()
    redirected.mkdir()
    connections = count_connections(monkeypatch)
    with FakeHub(_files(data, entry)) as hub:
        hub.stall_at = 3 * _MIB
        _use(monkeypatch, hub)
        stop = _part_has(partial_path(entry, resumed), 3 * _MIB)
        with pytest.raises(AcquisitionCancelledError):
            _ = download(entry, resumed, on_progress=_ignore, should_cancel=stop)
        hub.release()
        _ = _fetch(entry, resumed)
        ranges = [headers.get("range") for _path, headers in hub.requests]
    with FakeHub(_files(data, entry)) as hub:
        hub.etag = entry.sha256
        _use(monkeypatch, hub)
        _ = _fetch(entry, redirected)
        paths = [path for path, _headers in hub.requests]

    for address, owner in connections:
        _LOG.info("connection to %s from %s", address, owner or "outside the package")
    assert ranges == [None, f"bytes={3 * _MIB}-"]
    assert len(paths) == 2
    assert connections
    assert {owner for _address, owner in connections} == {"docsummarizer.acquisition"}
