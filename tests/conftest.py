# SPDX-License-Identifier: MIT
"""Shared pytest fixtures.

The big concern is that the production code derives its log/model
directories from real OS env vars (LOCALAPPDATA, XDG_DATA_HOME) and
falls back to the user's home folder. Tests must never write to those
real locations — `_isolated_app_dirs` redirects them to tmp_path
automatically for every test.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
from typing import TYPE_CHECKING, NoReturn

import pytest
from hypothesis import settings

from docsummarizer import hardware, native
from tests import render_fakes
from tests.fake_llama import FakeLlamaPackage, chat_handler_from
from tests.network_guard import block_network

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

# Property tests: `ci` is the default, deterministic so a red run reproduces;
# `pytest --hypothesis-profile=fuzz` runs the long weekly profile.
settings.register_profile("ci", derandomize=True, deadline=None, max_examples=200, database=None)
settings.register_profile("fuzz", deadline=None, max_examples=10_000)
settings.load_profile("ci")

# Skip the Qt UI tests where PySide6 isn't installed (keeps a minimal env green).
_HAS_QT = importlib.util.find_spec("PySide6") is not None
if not _HAS_QT:
    collect_ignore_glob = [
        "test_ui_*.py",
        "test_qml_screens.py",
        "test_e2e_flow.py",
        "test_smoke.py",
        "test_accessibility.py",
        "test_visual.py",
    ]
else:
    # Before any test creates the process's Qt app: Windows PySide6 ships no
    # font folder, and offscreen Qt's warning about it would fail whichever
    # test first starts Qt and asserts no warnings, depending on the order.
    from docsummarizer.ui.fonts import use_bundled_font_dir

    use_bundled_font_dir()

    # The bridge's model-folder fixtures; they need the bridge, so Qt.
    pytest_plugins = ["tests.acquisition_support"]

# Qt UI tests run headless: offscreen platform + software Qt Quick backend so no
# display or GPU/GL is required.
_ = os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_ = os.environ.setdefault("QT_QUICK_BACKEND", "software")


@pytest.fixture(autouse=True, scope="session")
def _no_outside_network() -> Iterator[None]:
    """Refuse every connection that would leave this machine, for the whole session.

    Session-wide, not per test: a download thread a test leaves running
    outlives that test's own patches, and once sent a real request to the
    model hub that way. Loopback stays open for the local test servers.
    """
    with pytest.MonkeyPatch.context() as patch:
        block_network(patch)
        yield


@pytest.fixture(autouse=True, scope="session")
def _no_audit_hook() -> Iterator[None]:
    """Refuse an audit hook in the test process; a test that needs one starts a child.

    No hook can be removed again. On Python 3.11 ``sys.settrace`` calls the
    hooks while it holds a process-wide "being installed" flag; a hook written
    in Python lets another thread in there, and a thread that starts under
    coverage then dies on the flag, in whatever test runs next.
    """

    def refuse(_hook: object) -> NoReturn:
        msg = "an audit hook stays for the whole test session: install it in a child process"
        raise RuntimeError(msg)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sys, "addaudithook", refuse)
        yield


@pytest.fixture(autouse=True)
def _isolated_app_dirs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Redirect platform app-data locations to a per-test tmp dir.

    Covers Linux (XDG_DATA_HOME), Windows (LOCALAPPDATA), and macOS
    (~/Library/Application Support — by remapping HOME). Yields the
    base tmp dir so tests can inspect what was written.

    Also shields tests from the machine's hub settings: HF_HUB_OFFLINE and
    HF_ENDPOINT are removed, so a developer's offline mode or mirror cannot
    change what a download test sees.
    """
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    for name in ("HF_HUB_OFFLINE", "HF_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


@pytest.fixture(autouse=True)
def _reset_logger_singleton() -> Iterator[None]:
    """Detach the app logger's handlers between tests.

    The named logger is a process-wide singleton; without detaching its
    handlers, the first test creates a file handler pointing at one
    tmp_path and every subsequent test inherits it (pointing at a
    now-deleted tmp dir).
    """
    # Detach any existing handlers from the named logger so re-init is clean.
    named = logging.getLogger("DocSummarizer")
    for handler in list(named.handlers):
        handler.close()
        named.removeHandler(handler)
    yield
    named = logging.getLogger("DocSummarizer")
    for handler in list(named.handlers):
        handler.close()
        named.removeHandler(handler)


@pytest.fixture(autouse=True)
def _fresh_process_state() -> Iterator[None]:
    """Forget the library selection and the hardware facts around each test.

    Both are cached per process, a failure included: a test that reached the
    real selector would otherwise decide the library for every later test.
    """
    native._reset_native_state()
    hardware._reset_process_state()
    yield
    native._reset_native_state()
    hardware._reset_process_state()


@pytest.fixture(autouse=True)
def _no_adapter_counter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read no adapter counter unless a test hands one in.

    On Windows the real counter is a live query of the host's cards: it finds
    none matching a fake GPU and logs its fallback, a line a test did not ask for.
    """
    monkeypatch.setattr(hardware, "windows_adapter_usage", lambda: None)


# The machine every bridge reads at start-up unless a test patches its probe:
# a CPU library set and no GPU.
_CPU_REPORT = hardware.HardwareReport(
    cpu_logical=8,
    cpu_physical=4,
    cpu_performance=4,
    ram_total=16 * 2**30,
    ram_available=8 * 2**30,
    lib_set="cpu",
    lib_reason="test",
    gpus=(),
)


@pytest.fixture(autouse=True)
def _fixed_hardware_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every bridge a fixed CPU machine instead of the real library selection.

    The real probe loads the native library and caches a failure for the
    process; the tests of the probe itself put it back.
    """
    if _HAS_QT:
        monkeypatch.setattr("docsummarizer.ui.bridge._native_report", lambda: _CPU_REPORT)


@pytest.fixture(autouse=True)
def _no_render_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check no chat template at a bridge's model check unless a test asks for it.

    The real seam loads the ``llama_cpp`` runtime: the real library selection,
    which caches its outcome for the process, or a real library where one is
    installed.
    """
    if _HAS_QT:
        monkeypatch.setattr("docsummarizer.ui.bridge._chat_format", lambda: None)


@pytest.fixture
def fake_llama(monkeypatch: pytest.MonkeyPatch) -> FakeLlamaPackage:
    """A fresh stand-in ``llama_cpp``, the package the selector hands the summarizer.

    Its chat-format library is ``tests.render_fakes``, given for this test the
    one function only the parent process calls: the handler builder.
    """
    package = FakeLlamaPackage()
    monkeypatch.setitem(sys.modules, "llama_cpp", package)
    monkeypatch.setattr(native, "load_llama_cpp", lambda: package)
    monkeypatch.setattr(
        render_fakes, "chat_formatter_to_chat_completion_handler", chat_handler_from, raising=False
    )
    return package
