# SPDX-License-Identifier: MIT
"""Tests for how the CLI gets its model: the saved choice, consent, and --download-only.

Each run goes through ``cli.main`` with a synthetic catalog. A download is
served by a loopback ``FakeHub`` that ``HF_ENDPOINT`` points at; every run that
must not download refuses every connection, so a wrong branch is seen as a
connection attempt and never reaches a real server.
"""

from __future__ import annotations

import errno
import json
import logging
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, NoReturn, cast

import pytest

from docsummarizer import acquisition, cli, model_files, model_manager
from docsummarizer.acquisition import AcquisitionError
from docsummarizer.paths import app_data_dir
from docsummarizer.settings import settings_path
from tests import render_fakes
from tests.acquisition_fakes import (
    FakeHub,
    count_connections,
    entry_for,
    hub_path,
    payload,
    refuse_connections,
)
from tests.cli_support import (
    FakeFactory,
    fake_native,
    fake_report,
    present_verified,
    run_cli,
    start_driver,
    synthetic_catalog,
    transfer_model,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from typing import IO

    from docsummarizer.acquisition import ErrorKind
    from docsummarizer.model_manager import ModelConfig, ModelRecord
    from tests.cli_support import CliResult

_LOG = logging.getLogger(__name__)
_DOC = "doc.txt"
_YES = ["y\n"]
_PROMPT_END = "[y/N]"
# The fake model's summary of the test document, which its rendering ends with.
_SUMMARY = "summary of some text"


@dataclass(frozen=True)
class _Setup:
    """The catalog's default entry, its file's bytes, the models folder, the factory, the document.

    The document's path is absolute: the working folder stays where it is,
    because the render check's child process starts there.
    """

    entry: ModelConfig
    data: bytes
    models: Path
    factory: FakeFactory
    doc: str

    @property
    def path(self) -> Path:
        """Where the default entry's file goes."""
        return self.models / self.entry.filename

    def status(self) -> str:
        """The default entry's file status, from its stat and sidecar."""
        return acquisition.file_status(self.models, self.entry, self.path)


# A second catalog entry, listed but never present unless a test puts it there.
_OTHER = entry_for(
    payload(64), id="other-test-model", name="Other test model", filename="other-test-model.gguf"
)


def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Setup:
    """Two catalog entries, the second the default; a CPU machine; a document to summarize."""
    entry, data = synthetic_catalog(monkeypatch, tmp_path)
    monkeypatch.setattr(model_manager, "CATALOG", (_OTHER, entry))
    _ = fake_native(monkeypatch, fake_report(gpu=False), chat_format=render_fakes)
    factory = FakeFactory().install(monkeypatch)
    doc = tmp_path / _DOC
    _ = doc.write_text("some text", encoding="utf-8")
    return _Setup(entry, data, model_files.resolve_models_dir(None), factory, str(doc))


def _no_network(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Refuse every connection, the download server a loopback port; return the attempts."""
    monkeypatch.setenv("HF_ENDPOINT", "http://127.0.0.1:9")
    return refuse_connections(monkeypatch)


def _hub(setup: _Setup, monkeypatch: pytest.MonkeyPatch, *script: int) -> FakeHub:
    """A hub serving the default entry's bytes, answering ``script``'s statuses first.

    ``HF_ENDPOINT`` points at it; enter it to start serving.
    """
    hub = FakeHub({f"{setup.entry.repo_id}/{setup.entry.filename}": setup.data})
    hub.script = list(script)
    monkeypatch.setenv("HF_ENDPOINT", hub.url)
    return hub


def _count(monkeypatch: pytest.MonkeyPatch, name: str, real: Callable[..., object]) -> list[object]:
    """Count the calls of ``acquisition.<name>``, which still runs; return the call list."""
    calls: list[object] = []

    def counted(*args: object, **kwargs: object) -> object:
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(acquisition, name, counted)
    return calls


def _save(**fields: object) -> None:
    """Write a settings file holding ``fields``."""
    _ = settings_path().write_text(json.dumps(fields), encoding="utf-8")


def _paths(hub: FakeHub) -> list[str]:
    return [path for path, _headers in hub.requests]


def test_missing_model_off_tty_exits_3(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With no console to ask on, a missing model is never downloaded: exit 3 and a hint.

    Catches the transfer started unasked (a connection attempt).
    """
    setup = _setup(tmp_path, monkeypatch)
    attempts = _no_network(monkeypatch)

    result = run_cli([setup.doc])

    _LOG.info("stderr=%r attempts=%s", result.stderr, attempts)
    assert result.code == cli.EXIT_UNAVAILABLE
    assert attempts == []
    assert "docsummarizer-cli --download-only" in result.stderr
    assert str(setup.models) in result.stderr
    assert setup.factory.calls == []


def test_tty_answer_n_exits_3(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Answering no at the prompt downloads nothing; the prompt is on stderr."""
    setup = _setup(tmp_path, monkeypatch)
    attempts = _no_network(monkeypatch)

    result = run_cli([setup.doc], stdin_lines=["n\n"], tty=True)

    assert result.code == cli.EXIT_UNAVAILABLE
    assert attempts == []
    assert result.stdout == ""
    assert _PROMPT_END in result.stderr
    assert setup.factory.calls == []


def test_tty_answer_y_downloads_then_summarizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Answering yes downloads the file once, then summarizes with it.

    The prompt names the model, the bytes to fetch and the host.
    """
    setup = _setup(tmp_path, monkeypatch)
    _ = count_connections(monkeypatch)
    with _hub(setup, monkeypatch) as hub:
        result = run_cli([setup.doc], stdin_lines=["Yes\n"], tty=True)

    prompt = next(line for line in result.stderr.splitlines() if _PROMPT_END in line)
    _LOG.info("prompt=%r requests=%s", prompt, _paths(hub))
    assert result.code == cli.EXIT_OK, result.stderr
    assert _paths(hub) == [hub_path(setup.entry)]
    assert [key for key, _plan, _n_ctx in setup.factory.calls] == [setup.entry.id]
    assert result.stdout.endswith(f"{_SUMMARY}\n")
    assert setup.status() == "verified"
    assert setup.entry.name in prompt
    assert f"{setup.entry.size_bytes / 10**9:.1f} GB ({setup.entry.size_bytes:,} bytes)" in prompt
    assert "127.0.0.1" in prompt
    assert "one-time" in prompt


def test_download_only_verifies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--download-only fetches the default model and leaves it verified, with progress."""
    setup = _setup(tmp_path, monkeypatch)
    with _hub(setup, monkeypatch):
        result = run_cli(["--download-only"])

    _LOG.info("stderr=%r", result.stderr)
    assert result.code == cli.EXIT_OK, result.stderr
    assert setup.status() == "verified"
    assert "100%" in result.stderr
    assert "\r" not in result.stderr
    assert result.stdout == ""


def test_download_only_on_verified_file_hashes_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--download-only on a verified file hashes it in full once, offline."""
    setup = _setup(tmp_path, monkeypatch)
    _ = present_verified(setup.entry, setup.data)
    attempts = _no_network(monkeypatch)
    verifies = _count(monkeypatch, "verify", acquisition.verify)

    result = run_cli(["--download-only"])

    assert result.code == cli.EXIT_OK, result.stderr
    assert len(verifies) == 1
    assert attempts == []


def test_download_only_server_403_exits_1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A refused download leaves --download-only without a verified file: exit 1."""
    setup = _setup(tmp_path, monkeypatch)
    with _hub(setup, monkeypatch, 403):
        result = run_cli(["--download-only"])

    assert result.code == cli.EXIT_FAILED
    assert setup.status() != "verified"
    assert "Traceback" not in result.stderr


def test_transfer_failure_after_consent_exits_3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A transfer that fails after a yes is a model the run cannot have: exit 3."""
    setup = _setup(tmp_path, monkeypatch)
    with _hub(setup, monkeypatch, 403):
        result = run_cli([setup.doc], stdin_lines=_YES, tty=True)

    assert result.code == cli.EXIT_UNAVAILABLE
    assert setup.factory.calls == []


_CONNECTION_ROWS: tuple[tuple[ErrorKind, str], ...] = (
    ("tls", "clock"),
    ("tls", "unverified"),
    ("unreachable", ""),
)


def test_connection_failure_wording(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each connection failure has its own line; the two that block a download offer the file.

    Catches one generic line for every kind, and the manual route (the URL,
    the size and the checksum) missing from the unverified or unreachable line.
    """
    setup = _setup(tmp_path, monkeypatch)
    attempts = _no_network(monkeypatch)
    url = acquisition.download_url(setup.entry)
    fields = {
        "folder": setup.models,
        "host": acquisition.download_host(),
        "sha256": setup.entry.sha256,
        "size": f"{setup.entry.size_bytes:,}",
        "url": url,
    }
    shown: dict[tuple[str, str], str] = {}
    for kind, reason in _CONNECTION_ROWS:

        def fail(
            *_args: object, kind: ErrorKind = kind, reason: str = reason, **_kw: object
        ) -> NoReturn:
            raise AcquisitionError(kind, reason)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(acquisition, "download", fail)
            run = run_cli([setup.doc], stdin_lines=_YES, tty=True)
            only = run_cli(["--download-only"])
        line = "Error: " + cli._TRANSFER_LINES[kind, reason].format(**fields)
        shown[kind, reason] = line
        _LOG.info("row %s/%s: %r", kind, reason, line)
        for result, code in ((run, cli.EXIT_UNAVAILABLE), (only, cli.EXIT_FAILED)):
            assert result.code == code, (kind, reason, result.stderr)
            assert result.stderr.splitlines().count(line) == 1, (line, result.stderr)
            assert "Traceback" not in result.stderr
            assert "inspect" not in result.stderr.lower()

    _LOG.info("rows=%d", len(shown))
    assert len(shown) == len(_CONNECTION_ROWS)
    assert len(set(shown.values())) == len(shown)
    assert "date or time" in shown["tls", "clock"]
    for key in (("tls", "unverified"), ("unreachable", "")):
        assert url in shown[key]
        assert setup.entry.sha256 in shown[key]
        assert "-m" in shown[key]
    assert attempts == []


def test_every_transfer_failure_has_its_own_line() -> None:
    """Every failure a download can raise has a distinct line naming its cause.

    Catches a kind left without a line (a KeyError at run time) and two
    kinds sharing one line.
    """
    lines = cli._TRANSFER_LINES
    expected = {(kind, "") for kind in acquisition.ERROR_KINDS if kind != "tls"}
    expected |= {("tls", "clock"), ("tls", "unverified")}
    _LOG.info("lines=%d", len(lines))
    assert set(lines) == expected
    assert len(set(lines.values())) == len(lines)
    assert not [text for text in lines.values() if "inspect" in text.lower()]


def test_offline_mode_never_prompts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Offline mode on a console says why and exits 3 without asking."""
    setup = _setup(tmp_path, monkeypatch)
    attempts = _no_network(monkeypatch)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    result = run_cli([setup.doc], stdin_lines=_YES, tty=True)

    assert result.code == cli.EXIT_UNAVAILABLE
    assert _PROMPT_END not in result.stderr
    assert "HF_HUB_OFFLINE" in result.stderr
    assert attempts == []


def test_damaged_file_is_repaired_after_consent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A same-size file with the wrong bytes is checked, then replaced after a yes."""
    setup = _setup(tmp_path, monkeypatch)
    _ = setup.path.write_bytes(bytes(len(setup.data)))
    swaps = _count(monkeypatch, "swap_in", acquisition.swap_in)
    _ = count_connections(monkeypatch)
    with _hub(setup, monkeypatch):
        result = run_cli([setup.doc], stdin_lines=_YES, tty=True)

    lines = result.stderr.splitlines()
    checking = [i for i, line in enumerate(lines) if line.startswith("Checking ")]
    asked = [i for i, line in enumerate(lines) if _PROMPT_END in line]
    _LOG.info("stderr=%r", result.stderr)
    assert result.code == cli.EXIT_OK, result.stderr
    assert len(checking) == 1
    assert len(asked) == 1
    assert checking[0] < asked[0]
    assert len(swaps) == 1
    assert setup.status() == "verified"
    assert setup.path.read_bytes() == setup.data


@pytest.mark.parametrize("tty", [False, True], ids=["off a console", "on a console"])
def test_a_damaged_model_is_called_damaged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, tty: bool
) -> None:
    """Catches a damaged file that is in the folder reported as never downloaded."""
    setup = _setup(tmp_path, monkeypatch)
    _ = setup.path.write_bytes(setup.data + b"x")
    attempts = _no_network(monkeypatch)

    result = run_cli([setup.doc], stdin_lines=["n\n"], tty=tty)

    _LOG.info("stderr=%r", result.stderr)
    assert result.code == cli.EXIT_UNAVAILABLE
    assert f"{setup.entry.name} is damaged and must be downloaded again" in result.stderr
    assert "is not downloaded" not in result.stderr
    assert attempts == []


@pytest.mark.parametrize("download_only", [False, True], ids=["run", "download-only"])
def test_a_saved_models_folder_that_is_gone_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, download_only: bool
) -> None:
    """Catches a download offered into a folder that is not there, such as an unplugged drive's."""
    setup = _setup(tmp_path, monkeypatch)
    gone = tmp_path / "unplugged" / "models"
    _save(models_dir=str(gone))
    attempts = _no_network(monkeypatch)

    argv = ["--download-only"] if download_only else [setup.doc]
    result = run_cli(argv, stdin_lines=_YES, tty=True)

    _LOG.info("stderr=%r", result.stderr)
    assert result.code == (cli.EXIT_FAILED if download_only else cli.EXIT_UNAVAILABLE)
    assert f"the saved models folder {gone} is not there" in result.stderr
    assert str(settings_path()) in result.stderr
    assert _PROMPT_END not in result.stderr
    assert not gone.exists()
    assert attempts == []


@pytest.mark.parametrize("download_only", [False, True], ids=["run", "download-only"])
def test_a_model_file_that_cannot_be_read_is_said_in_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, download_only: bool
) -> None:
    """Catches a denied model file ending the run in a traceback at its first check."""
    setup = _setup(tmp_path, monkeypatch)
    _ = setup.path.write_bytes(setup.data)

    def denied(*_args: object, **_kwargs: object) -> NoReturn:
        raise PermissionError(errno.EACCES, "denied", str(setup.path))

    monkeypatch.setattr(acquisition, "_hash_file", denied)

    result = run_cli(["--download-only"] if download_only else [setup.doc])

    _LOG.info("stderr=%r", result.stderr)
    assert result.code == (cli.EXIT_FAILED if download_only else cli.EXIT_UNAVAILABLE)
    assert f"Error: could not read {setup.path}: denied" in result.stderr


def test_a_checked_model_that_cannot_be_read_is_not_called_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches "model file missing" for a file that is there and denied."""
    setup = _setup(tmp_path, monkeypatch)
    _ = present_verified(setup.entry, setup.data)
    real = model_manager.build_model_record

    def denied(path: Path, config: ModelConfig | None) -> ModelRecord:
        if path == setup.path:
            raise PermissionError(errno.EACCES, "denied")
        return real(path, config)

    monkeypatch.setattr(model_files, "build_model_record", denied)

    result = run_cli([setup.doc])

    assert result.code == cli.EXIT_FAILED
    assert f"Error loading model: {setup.path} could not be read" in result.stderr


def test_a_models_folder_that_cannot_be_listed_is_said_in_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches a denied models folder ending the list in a traceback."""
    setup = _setup(tmp_path, monkeypatch)

    def denied(*_args: object, **_kwargs: object) -> NoReturn:
        raise PermissionError(errno.EACCES, "denied", str(setup.models))

    monkeypatch.setattr(model_files, "list_models", denied)

    result = run_cli(["--list-models"])

    assert result.code == cli.EXIT_FAILED
    assert result.stderr == f"Error: could not read {setup.models}: denied\n"


@pytest.mark.parametrize("tty", [False, True], ids=["off a console", "on a console"])
def test_a_retry_wait_is_shown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, tty: bool
) -> None:
    """A dropped download says it waits and for how long: once per wait, or counting down.

    Catches thirty silent seconds under an unmoving percentage, and a shorter
    line redrawn over a longer one with the end of the old one still showing.
    """
    setup = _setup(tmp_path, monkeypatch)
    total = setup.entry.size_bytes

    def download(
        entry: ModelConfig,
        models_dir: Path,
        *,
        on_progress: Callable[[acquisition.TransferProgress], None],
        should_cancel: Callable[[], bool],
    ) -> Path:
        assert not should_cancel()
        on_progress(acquisition.TransferProgress(total // 2, total, 0.0, None))
        for left in (2.0, 1.0):
            on_progress(acquisition.TransferProgress(total // 2, total, 0.0, None, 2, left))
        for left in (4.0, 3.0):
            on_progress(acquisition.TransferProgress(total // 2, total, 0.0, None, 3, left))
        path = models_dir / entry.filename
        _ = path.write_bytes(setup.data)
        assert acquisition.verify(entry, path, models_dir) == "verified"
        return path

    monkeypatch.setattr(acquisition, "download", download)

    result = run_cli(["--download-only"], tty=tty)

    _LOG.info("stderr=%r", result.stderr)
    assert result.code == cli.EXIT_OK, result.stderr
    wait = "Download interrupted; trying again in {} s"
    shown = [left for left in (2, 1, 4, 3) if wait.format(left) in result.stderr]
    assert shown == ([2, 1, 4, 3] if tty else [2, 4])
    if tty:
        drawn = result.stderr.split("\r")
        widths = [len(line) for line in drawn if line.startswith("Download")]
        assert widths == sorted(widths)


def test_fresh_machine_targets_default_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No settings and an empty folder: the default entry is the one named and fetched."""
    setup = _setup(tmp_path, monkeypatch)
    with pytest.MonkeyPatch.context() as mp:
        attempts = _no_network(mp)
        plain = run_cli([setup.doc])
    with _hub(setup, monkeypatch) as hub:
        fetched = run_cli(["--download-only"])

    assert plain.code == cli.EXIT_UNAVAILABLE
    assert setup.entry.name in plain.stderr
    assert _OTHER.name not in plain.stderr
    assert attempts == []
    assert fetched.code == cli.EXIT_OK, fetched.stderr
    assert _paths(hub) == [hub_path(setup.entry)]
    assert setup.status() == "verified"


def test_saved_model_is_never_substituted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A saved model that is gone exits 3; the present catalog file is never loaded instead.

    Only a saved choice of none loads the present file.
    """
    setup = _setup(tmp_path, monkeypatch)
    _ = present_verified(setup.entry, setup.data)
    attempts = _no_network(monkeypatch)
    gone = str(tmp_path / "gone-model.gguf")
    results: dict[str, CliResult] = {}
    for saved in (gone, "no-such-model", _OTHER.id):
        _save(active_model=saved)
        results[saved] = run_cli([setup.doc])
    _save(active_model=None)
    unset = run_cli([setup.doc])

    _LOG.info("stderr per saved model: %s", {k: r.stderr for k, r in results.items()})
    for saved, result in results.items():
        assert result.code == cli.EXIT_UNAVAILABLE, (saved, result.stderr)
    for saved in (gone, "no-such-model"):
        assert saved in results[saved].stderr
        assert "--list-models" in results[saved].stderr
        assert "-m" in results[saved].stderr
    assert "--download-only" in results[_OTHER.id].stderr
    assert unset.code == cli.EXIT_OK, unset.stderr
    assert [key for key, _plan, _n_ctx in setup.factory.calls] == [setup.entry.id]
    assert attempts == []


def test_download_only_ends_ready_without_a_usable_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A key file that cannot sign leaves no record; the run still knows what it hashed."""
    setup = _setup(tmp_path, monkeypatch)
    _ = (app_data_dir("config") / "verification-key").write_bytes(b"")
    with _hub(setup, monkeypatch):
        result = run_cli(["--download-only"])
    _LOG.info("exit %d: %s", result.code, result.stderr)
    assert result.code == cli.EXIT_OK, result.stderr
    assert setup.path.read_bytes() == setup.data
    assert not acquisition.sidecar_path(setup.path).exists()


# A hash block small enough that the test file takes several.
_SMALL_BLOCK = 128


def test_unchecked_catalog_file_is_backfilled_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A catalog file from before sidecars is hashed once, then trusted from its record.

    An interrupted hash exits 130 and records nothing.
    """
    setup = _setup(tmp_path, monkeypatch)
    _ = setup.path.write_bytes(setup.data)
    _save(n_threads=4, use_gpu=True, appearance="System", output_language="auto")
    attempts = _no_network(monkeypatch)
    verifies = _count(monkeypatch, "verify", acquisition.verify)

    first = run_cli([setup.doc])
    sidecar = acquisition.read_sidecar(setup.path)
    first_hashes = len(verifies)
    second = run_cli([setup.doc])

    acquisition.sidecar_path(setup.path).unlink()
    blocks = 0

    def report(_throttle: object, done: int, *, force: bool = False) -> None:
        nonlocal blocks
        blocks += not force
        if done > _SMALL_BLOCK:
            raise KeyboardInterrupt

    monkeypatch.setattr(acquisition, "_HASH_BLOCK", _SMALL_BLOCK)
    monkeypatch.setattr(acquisition._ProgressThrottle, "report", report)
    interrupted = run_cli([setup.doc])

    checking = [line for line in first.stderr.splitlines() if line.startswith("Checking ")]
    _LOG.info(
        "status before=unchecked sidecar=%s interrupted status=%s blocks=%d",
        sidecar,
        setup.status(),
        blocks,
    )
    assert len(setup.data) > 2 * _SMALL_BLOCK
    assert first.code == cli.EXIT_OK, first.stderr
    # The file may come from another computer, so no guess at where it came from.
    assert checking == [
        f"Checking {setup.entry.name} once: this installation has not checked the file yet"
    ]
    assert sidecar is not None
    assert sidecar.source == "existing"
    assert first_hashes == 1
    assert second.code == cli.EXIT_OK, second.stderr
    assert len(verifies) == first_hashes + 1  # only the interrupted run hashed again
    assert len(setup.factory.calls) == 2
    assert interrupted.code == cli.EXIT_INTERRUPTED
    assert blocks == 2
    assert acquisition.read_sidecar(setup.path) is None
    assert attempts == []


# How long a child may take to write its first bytes, and to exit after Ctrl-C.
_FIRST_BYTES_SECONDS = 10.0
_PAUSE_SECONDS = 3.0


@pytest.mark.skipif(sys.platform == "win32", reason="a child's Ctrl-C needs a console there")
def test_ctrl_c_during_real_transfer_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl-C pauses a real download against a stalled server; the same command resumes it.

    The child's download stalls after its first bytes. Catches a download that
    ignores the cancel flag (the child waits on the stalled server), a part
    removed or emptied on the way out, and a resume that starts over.
    """
    entry, data = transfer_model()
    models = model_files.resolve_models_dir(None)
    part = acquisition.partial_path(entry, models)
    hub = FakeHub({f"{entry.repo_id}/{entry.filename}": data})
    hub.stall_at = 64 * 1024
    hub.throttle = 0.01
    with hub, start_driver("download", tmp_path, env={"HF_ENDPOINT": hub.url}) as child:
        deadline = time.monotonic() + _FIRST_BYTES_SECONDS
        while not (part.is_file() and part.stat().st_size) and time.monotonic() < deadline:
            time.sleep(0.05)
        child.send_signal(signal.SIGINT)
        sent = time.monotonic()
        try:
            code = child.wait(timeout=_FIRST_BYTES_SECONDS)
        except subprocess.TimeoutExpired:
            child.kill()
            code = None
        elapsed = time.monotonic() - sent
        stderr = cast("IO[str]", child.stderr).read()
        hub.release()
        paused_size = part.stat().st_size if part.is_file() else 0

        monkeypatch.setattr(model_manager, "CATALOG", (entry,))
        monkeypatch.setattr(model_manager, "DEFAULT_MODEL_ID", entry.id)
        monkeypatch.setenv("HF_ENDPOINT", hub.url)
        connections = count_connections(monkeypatch)
        resumed = run_cli(["--download-only"])

    _LOG.info("paused stderr=%r elapsed=%.3f part=%d", stderr, elapsed, paused_size)
    assert code == cli.EXIT_INTERRUPTED, stderr
    assert elapsed <= _PAUSE_SECONDS
    assert 0 < paused_size < len(data)
    assert f"({paused_size:,} of {len(data):,} bytes); run the same command to resume" in stderr
    assert resumed.code == cli.EXIT_OK, resumed.stderr
    assert connections != []
    assert hub.requests[-1][1]["range"] == f"bytes={paused_size}-"
    assert acquisition.file_status(models, entry, models / entry.filename) == "verified"
