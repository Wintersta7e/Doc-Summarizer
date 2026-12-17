# SPDX-License-Identifier: MIT
"""The offline promise: no flow the user did not say yes to opens a connection.

Each flow runs with every connect and name lookup refused and logged, while a
download server, a proxy and a token are all configured, so a stray transfer
has somewhere to go and shows up as an attempt.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from docsummarizer import cli
from tests import render_fakes
from tests.acquisition_fakes import refuse_connections
from tests.cli_support import (
    FakeFactory,
    fake_native,
    fake_report,
    present_verified,
    run_cli,
    synthetic_catalog,
)

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

_LOG = logging.getLogger(__name__)
_DOC = "notes.txt"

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
    _ = (tmp_path / _DOC).write_text("some text", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    for name, value in _NETWORK_ENV:
        monkeypatch.setenv(name, value)
    attempts = refuse_connections(monkeypatch)
    flows: dict[str, tuple[int | str | None, int]] = {}

    def flow(name: str, answers: list[str] | None) -> None:
        before = len(attempts)
        result = run_cli([_DOC], stdin_lines=answers, tty=answers is not None)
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
