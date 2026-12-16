# SPDX-License-Identifier: MIT
"""A process that dies inside the Vulkan probe window, then the user's re-arm."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import TYPE_CHECKING, Final

import pytest

from docsummarizer import hardware, native
from docsummarizer.native import LLAMA_LIB_NAME, NATIVE_SET_ENV
from docsummarizer.paths import app_data_dir

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

_CRASH_EXIT: Final = 3
# A child launch: the real selector over a staged root, with every native seam
# faked. In "crash" mode the process exits inside the GPU enumeration, the way a
# driver fault inside the Vulkan probe ends it. The child prints its own pid
# first: on Windows a venv's python.exe is a launcher whose pid is not the
# interpreter's that writes the sentinel.
_CHILD: Final = f"""
import json, os, sys
from pathlib import Path
from types import SimpleNamespace

from docsummarizer import native

print(os.getpid(), flush=True)


def count(lib_dir):
    if sys.argv[1] == "crash":
        os._exit({_CRASH_EXIT})
    return 1


native._cpu_features = lambda: (True, True)
native._installed_version = lambda: "0.3.35"
native._load_library = lambda path: None
native._import_llama_cpp = lambda: SimpleNamespace(
    __version__="0.3.35", __file__=None, llama_supports_gpu_offload=lambda: True
)
native._count_gpu_devices = count
native._loaded_module_paths = lambda: [Path(os.environ["LLAMA_CPP_LIB_PATH"]) / "libggml.so.0"]
selection = native.select_native(Path(sys.argv[2]))
print(json.dumps([selection.set, selection.reason]))
"""


@pytest.fixture(autouse=True)
def _fresh_state() -> Iterator[None]:
    yield
    native._reset_native_state()
    hardware._reset_process_state()


def _staged_root(tmp_path: Path) -> Path:
    root = tmp_path / "native"
    for name in ("lib_vulkan", "lib"):
        (root / name).mkdir(parents=True)
        (root / name / LLAMA_LIB_NAME).touch()
    _ = (root / "native-version.txt").write_text("0.3.35\n", "utf-8")
    return root


def _launch(script: Path, mode: str, root: Path, expect: int) -> tuple[int, str]:
    """One child launch, inheriting the test's app data: its interpreter's pid and output."""
    env = {
        name: value
        for name, value in os.environ.items()
        if name not in {NATIVE_SET_ENV, "LLAMA_CPP_LIB_PATH"}
    }
    with subprocess.Popen(
        [sys.executable, str(script), mode, str(root)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    ) as child:
        out, err = child.communicate(timeout=120)
    assert child.returncode == expect, err
    pid, _, rest = out.partition("\n")
    return int(pid), rest.strip()


def test_crash_in_probe_window_then_rearm(tmp_path: Path) -> None:
    """Only a real process exit proves the sentinel outlives the crash.

    Catches a sentinel written after the GPU enumeration (the second launch
    takes Vulkan again) and a re-arm that deletes nothing (the third launch
    stays on the CPU set).
    """
    root = _staged_root(tmp_path)
    script = tmp_path / "child.py"
    _ = script.write_text(_CHILD, "utf-8")
    config = app_data_dir("config")

    pid, _ = _launch(script, "crash", root, _CRASH_EXIT)
    assert [path.name for path in config.glob("native-probe-*.pending")] == [
        f"native-probe-{pid}.pending"
    ]

    _, out = _launch(script, "run", root, 0)
    assert json.loads(out) == ["cpu", "vulkan-probe-crashed"]

    report = hardware.HardwareReport(
        cpu_logical=1,
        cpu_physical=1,
        cpu_performance=1,
        ram_total=0,
        ram_available=0,
        lib_set="",
        lib_reason="",
        gpus=(),
    )
    _ = hardware.resume_gpu(report, rearm=native.rearm_vulkan_probe)
    assert not list(config.glob("native-probe-*.pending"))

    _, out = _launch(script, "run", root, 0)
    assert json.loads(out) == ["vulkan", "vulkan"]
