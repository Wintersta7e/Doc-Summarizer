# SPDX-License-Identifier: MIT
"""Tests for how the CLI plans and builds its model, and what it says about the plan.

Each run goes through ``cli.main`` on a fake machine (``fake_native``): the
library selection and the hardware report are the test's, the factory is a
``FakeFactory``, and the catalog is one synthetic entry present on disk. The
plan itself is ``hardware.plan_compute``'s, never a stand-in.
"""

from __future__ import annotations

import json
import logging
import sys
import typing
from dataclasses import replace
from typing import TYPE_CHECKING, NoReturn

import pytest

from docsummarizer import __version__, cli, hardware, model_manager, native
from docsummarizer.paths import app_data_dir
from docsummarizer.settings import settings_path
from tests import render_fakes
from tests.acquisition_fakes import refuse_connections
from tests.cli_support import (
    Counters,
    FakeFactory,
    fake_native,
    fake_report,
    present_verified,
    run_cli,
    settings_bytes,
    synthetic_catalog,
)
from tests.gguf_writer import write_model_gguf

if TYPE_CHECKING:
    from pathlib import Path

    from docsummarizer.hardware import HardwareReport

_DOC = "doc.txt"
_BANNED = ("gpu", "graphics")
# The CPU plan of the fake machine: its four performance cores.
_CPU_LINE = "Model plan: CPU, 4 threads"
# The model's own context, and the memory ceiling a test imposes below it.
_MODEL_CTX = 16384
_CEILING = 6144
# Free RAM below any model's estimate.
_SCARCE_RAM = 1
# The one load failure the CLI cannot meet (it never names a staged root): the generic sentence.
_UNWORDED = native.ERROR_STAGED_VERSION_MISMATCH


def _ready(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **changes: object) -> str:
    """The synthetic model present and verified; the absolute path of a document to summarize.

    Every connection is refused: no run here may download a model. The working
    folder stays where it is: the render check's child process starts there.
    """
    _ = refuse_connections(monkeypatch)
    entry, data = synthetic_catalog(monkeypatch, tmp_path, **changes)
    _ = present_verified(entry, data)
    doc = tmp_path / _DOC
    _ = doc.write_text("some text", encoding="utf-8")
    return str(doc)


def _run_on(
    doc: str, report: HardwareReport, *argv: str, factory: FakeFactory | None = None
) -> tuple[int | str | None, str, str, FakeFactory]:
    """Summarize `doc` on `report`; return the code, stdout, stderr and the factory."""
    with pytest.MonkeyPatch.context() as mp:
        _ = fake_native(mp, report, chat_format=render_fakes)
        built = (factory or FakeFactory()).install(mp)
        result = run_cli([doc, *argv])
    return result.code, result.stdout, result.stderr, built


def _mentions_the_card(text: str) -> bool:
    return any(word in text.lower() for word in _BANNED)


def test_cli_plan_line_names_loaded_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The plan line says the plan the model was built with, never the flag.

    Catches the label taken from the flag or the request ("GPU" whenever
    offload was asked for), "GPU" printed on a CPU plan, and a reason line
    that prints the plan's raw code or the library's reason.
    """
    doc = _ready(tmp_path, monkeypatch)
    cases = [fake_report(gpu=False, lib_reason=reason) for reason in native.LIB_REASONS]
    cases.append(fake_report(gpu=False, lib_set=native.SET_VULKAN, lib_reason=native.REASON_VULKAN))
    expected = [hardware.REASON_GPU_RUNTIME_UNAVAILABLE] * len(native.LIB_REASONS)
    expected.append(hardware.REASON_NO_DISCRETE_GPU)
    with caplog.at_level(logging.INFO, logger="DocSummarizer"):
        for report, reason in zip(cases, expected, strict=True):
            code, out, err, built = _run_on(doc, report)
            ((_key, plan, _n_ctx),) = built.calls
            assert code == cli.EXIT_OK, err
            assert (plan.device, plan.reason) == (None, reason)
            assert _CPU_LINE in err.splitlines(), err
            assert not _mentions_the_card(out + err), (report.lib_reason, err)

        code, out, err, built = _run_on(doc, fake_report(gpu=True))
    ((_key, plan, _n_ctx),) = built.calls
    line = f"Model plan: Example Card 1234, {plan.layers_on_gpu}/{plan.layers_total} layers"
    _ = sys.stdout.write(f"cases={len(cases)} gpu line={line!r}\n")
    assert cases
    assert code == cli.EXIT_OK, err
    assert plan.device is not None
    assert line in err.splitlines(), err
    assert "GPU offload enabled" not in caplog.text


def test_reason_lines_never_name_the_card() -> None:
    """Every CPU-plan reason has a line, and none names the card or claims an offload.

    Catches a reason the automatic mode can reach left without a line (a
    KeyError at run time), and a line that reads as accelerated.
    """
    lines = cli._REASON_LINES
    reachable = set(hardware.PLAN_REASONS) - {
        hardware.REASON_USER_OFF,
        hardware.REASON_GPU_PARTIAL,
        hardware.REASON_GPU_FULL,
    }
    _ = sys.stdout.write(f"keys={len(lines)}\n")
    assert lines
    assert set(lines) == reachable
    assert [text for text in lines.values() if _mentions_the_card(text)] == []
    assert [text for text in lines.values() if "offload" in text.lower()] == []


def test_gpu_flag_fails_without_a_gpu_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`--gpu` on a machine that cannot offload exits 1 saying why in words, and builds nothing.

    Catches `--gpu` falling back to the CPU, or failing after a build.
    """
    doc = _ready(tmp_path, monkeypatch)

    code, out, err, built = _run_on(doc, fake_report(gpu=False), "--gpu")

    naming = [line for line in err.splitlines() if "accelerated runtime is not available" in line]
    _ = sys.stdout.write(f"stderr={err!r}\n")
    assert code == cli.EXIT_FAILED
    assert len(naming) == 1, err
    assert hardware.REASON_GPU_RUNTIME_UNAVAILABLE not in err
    assert built.calls == []
    assert out == ""


def test_no_gpu_flag_plans_the_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`--no-gpu` on a machine with a card builds on the CPU, with no reason line."""
    doc = _ready(tmp_path, monkeypatch)

    code, _out, err, built = _run_on(doc, fake_report(gpu=True), "--no-gpu")

    ((_key, plan, _n_ctx),) = built.calls
    assert code == cli.EXIT_OK, err
    assert (plan.device, plan.reason) == (None, hardware.REASON_USER_OFF)
    assert _CPU_LINE in err.splitlines()
    assert not set(cli._REASON_LINES.values()) & set(err.splitlines())


def test_failed_gpu_build_says_why_before_the_cpu_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A GPU build that fails falls back, and the reason line comes before the CPU plan line.

    Catches the failure's own text printed as the reason (it names the card's
    error, not the plan), and the plan line of the failed GPU plan left last.
    """
    doc = _ready(tmp_path, monkeypatch)

    code, _out, err, built = _run_on(
        doc, fake_report(gpu=True), factory=FakeFactory(fail_on_gpu=True)
    )

    lines = err.splitlines()
    _ = sys.stdout.write(f"stderr={err!r}\n")
    assert code == cli.EXIT_OK, err
    assert [plan.device is None for _key, plan, _n_ctx in built.calls] == [False, True]
    assert built.calls[1][1].reason == hardware.REASON_FALLBACK_LOAD
    reason = lines.index(cli._REASON_LINES[hardware.REASON_FALLBACK_LOAD])
    assert reason < lines.index(_CPU_LINE)
    assert "device lost" not in err


def _suspend_guard() -> Path:
    """Record a crash inside a GPU call for this version; return the guard file."""
    guard = app_data_dir("config") / "gpu-guard.json"
    _ = guard.write_text(
        json.dumps({"suspended_for": __version__, "device": "Example Card 1234"}),
        encoding="utf-8",
    )
    return guard


def test_cli_under_suspended_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A suspended crash guard refuses `--gpu` and turns an automatic plan to the CPU.

    Catches the CLI building on the card while the guard holds it off, and a
    run that rewrites the guard's record.
    """
    doc = _ready(tmp_path, monkeypatch)
    guard = _suspend_guard()
    before = guard.read_bytes()

    required = _run_on(doc, fake_report(gpu=True), "--gpu")
    automatic = _run_on(doc, fake_report(gpu=True))

    naming = [
        line
        for line in required[2].splitlines()
        if "after an unexpected exit" in line and "Config screen" in line
    ]
    _ = sys.stdout.write(f"--gpu stderr={required[2]!r}\nauto stderr={automatic[2]!r}\n")
    assert required[0] == cli.EXIT_FAILED
    assert len(naming) == 1, required[2]
    assert hardware.REASON_GUARD_SUSPENDED not in required[2] + automatic[2]
    assert required[3].calls == []
    assert automatic[0] == cli.EXIT_OK, automatic[2]
    ((_key, plan, _n_ctx),) = automatic[3].calls
    assert (plan.device, plan.reason) == (None, hardware.REASON_GUARD_SUSPENDED)
    assert cli._REASON_LINES[hardware.REASON_GUARD_SUSPENDED] in automatic[2].splitlines()
    assert guard.read_bytes() == before


def test_cli_selects_native_before_any_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The library is selected, then the machine read, then the model built.

    Catches a selection made after the build (the order reads otherwise), and
    an engine that fails to load reported with a traceback or after a build.
    """
    doc = _ready(tmp_path, monkeypatch)
    with pytest.MonkeyPatch.context() as mp:
        order = fake_native(mp, fake_report(gpu=False), chat_format=render_fakes)
        built = FakeFactory(order=order).install(mp)
        result = run_cli([doc])
    _ = sys.stdout.write(f"order={order}\n")
    assert result.code == cli.EXIT_OK, result.stderr
    assert order == ["select_native", "detect_hardware", "factory"]
    assert len(built.calls) == 1

    def no_engine() -> NoReturn:
        raise native.NativeLoadError(native.ERROR_IMPORT_FAILED)

    counters = Counters.install(monkeypatch)
    monkeypatch.setattr(native, "select_native", no_engine)
    failed = run_cli([doc])

    naming = [line for line in failed.stderr.splitlines() if "could not be loaded" in line]
    assert failed.code == cli.EXIT_FAILED
    assert len(naming) == 1, failed.stderr
    assert counters.constructions == 0
    assert "Traceback" not in failed.stderr


def test_engine_load_failure_is_said_in_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An engine that fails to load is explained in a sentence, never by its reason code.

    Catches the raw `NativeLoadError.reason` printed ("could not be loaded
    (import-failed)"), one generic line for every reason, and a reason the
    table lacks printed as its code instead of the generic sentence.
    """
    doc = _ready(tmp_path, monkeypatch)
    reasons: tuple[native.NativeLoadReason, ...] = typing.get_args(native.NativeLoadReason)
    codes = (*reasons, *native.LIB_REASONS)
    lines: dict[str, str] = {}
    for reason in reasons:

        def no_engine(reason: native.NativeLoadReason = reason) -> NoReturn:
            raise native.NativeLoadError(reason)

        counters = Counters.install(monkeypatch)
        monkeypatch.setattr(native, "select_native", no_engine)
        failed = run_cli([doc])
        (line,) = [line for line in failed.stderr.splitlines() if "could not be loaded" in line]
        lines[reason] = line
        assert failed.code == cli.EXIT_FAILED, failed.stderr
        assert counters.constructions == 0
        assert not [code for code in codes if code in failed.stderr], failed.stderr
    _ = sys.stdout.write(f"lines={lines}\n")
    assert "SSE4.2" in lines[native.ERROR_CPU_LACKS_SSE42]
    assert "not installed or is damaged" in lines[native.ERROR_IMPORT_FAILED]
    assert "accelerated" in lines[native.ERROR_VULKAN_IMPORT_FAILED]
    assert len(set(lines.values())) == len(lines), lines
    assert cli.ENGINE_FAILED_LINE in lines[_UNWORDED]


def test_cli_load_path_passes_resolved_n_ctx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The model's context is capped by the memory ceiling, and the build is told the ceiling.

    Catches an n_ctx taken from the catalog alone: 16384 where the ceiling is 6144.
    """
    doc = _ready(tmp_path, monkeypatch, n_ctx=_MODEL_CTX)
    seen: list[int] = []
    built_lines: list[str] = []
    for ceiling in (_CEILING, None):
        caplog.clear()
        with pytest.MonkeyPatch.context() as mp, caplog.at_level(logging.INFO, "DocSummarizer"):

            def capped(_facts: object, _budget: int, cap: int | None = ceiling) -> int | None:
                return cap

            mp.setattr(hardware, "max_ctx", capped)
            code, _out, err, built = _run_on(doc, fake_report(gpu=False))
        assert code == cli.EXIT_OK, err
        seen += [n_ctx for _key, _plan, n_ctx in built.calls]
        built_lines += [r.getMessage() for r in caplog.records if "Model built" in r.getMessage()]
    _ = sys.stdout.write(f"n_ctx={seen} builds={built_lines}\n")
    assert seen == [_CEILING, _MODEL_CTX]
    assert len(built_lines) == len(seen)
    assert f"ceiling {_CEILING}" in built_lines[0]
    assert "ceiling none" in built_lines[1]


def test_model_flag_reaches_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`-m` decides the record built: a catalog id, a model file, or a refusal before any build.

    Catches `-m` ignored for the saved or default model, and a file whose
    template opens a reasoning block reaching the build.
    """
    doc = _ready(tmp_path, monkeypatch)
    entry = model_manager.CATALOG[0]
    local = write_model_gguf(tmp_path / "local.gguf", chat_template="shape:ok")
    opens = write_model_gguf(tmp_path / "opens.gguf", chat_template="shape:open-after-kwarg")
    saved = json.dumps({"gpu_mode": "auto"}).encode()
    _ = settings_path().write_bytes(saved)

    keys: list[str] = []
    for value in (entry.id, str(local.absolute())):
        code, _out, err, built = _run_on(doc, fake_report(gpu=False), "-m", value)
        assert code == cli.EXIT_OK, err
        keys += [key for key, _plan, _n_ctx in built.calls]
        assert settings_bytes() == saved
    refused = _run_on(doc, fake_report(gpu=False), "-m", str(opens))
    _ = sys.stdout.write(f"records={keys} refused={refused[2]!r}\n")
    assert keys == [entry.id, str(local.absolute())]
    assert refused[0] == cli.EXIT_USAGE
    assert refused[3].calls == []
    assert settings_bytes() == saved


def test_ram_warning_never_refuses_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A plan that needs more RAM than is free warns once, with both figures, and runs.

    Catches a RAM shortfall that refuses the run, or one that prints nothing.
    """
    doc = _ready(tmp_path, monkeypatch)
    scarce = replace(fake_report(gpu=False), ram_available=_SCARCE_RAM)

    code, _out, err, built = _run_on(doc, scarce, "-o", str(tmp_path / "out.txt"))

    ((_key, plan, _n_ctx),) = built.calls
    need = f"{plan.ram_need:,}"
    warned = [line for line in err.splitlines() if need in line]
    _ = sys.stdout.write(f"ram_need={plan.ram_need} warned={warned}\n")
    assert plan.ram_need > _SCARCE_RAM
    assert len(warned) == 1, err
    assert f" {_SCARCE_RAM:,} bytes" in warned[0]
    assert (tmp_path / "out.txt").is_file()
    assert code == cli.EXIT_OK


def test_inference_gpu_failure_falls_back_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A device lost while summarizing reruns that input on the CPU under auto, never under --gpu.

    Catches the retry dropped (auto's input fails), a CPU build under --gpu,
    a later input started after --gpu's failure, a rebuild for a decode code
    that is not a device loss, and the reason line printed after the plan line.
    """
    doc = _ready(tmp_path, monkeypatch)
    card = fake_report(gpu=True)

    code, out, err, auto = _run_on(doc, card, factory=FakeFactory(decode_code=-3))
    lines = err.splitlines()
    plans = [plan for _key, plan, _n_ctx in auto.calls]
    _ = sys.stdout.write(f"auto stderr={err!r}\n")
    assert code == cli.EXIT_OK, err
    assert [plan.device is None for plan in plans] == [False, True]
    assert plans[1].reason == hardware.REASON_FALLBACK_INFERENCE
    assert "summary of some text" in out
    assert lines.index(cli._REASON_LINES[hardware.REASON_FALLBACK_INFERENCE]) < lines.index(
        _CPU_LINE
    )
    assert auto.closed == len(plans)

    folder = tmp_path / "in"
    folder.mkdir()
    for name in ("a.txt", "b.txt"):
        _ = (folder / name).write_text("some text", encoding="utf-8")
    with pytest.MonkeyPatch.context() as mp:
        _ = fake_native(mp, card, chat_format=render_fakes)
        required = FakeFactory(decode_code=-3).install(mp)
        result = run_cli([str(folder), "--gpu"])
    assert result.code == cli.EXIT_FAILED, result.stderr
    assert [plan.device is None for _key, plan, _n_ctx in required.calls] == [False]
    assert len(required.requests) == 1

    for decode_code in (2, 1, -1):
        code, _out, err, other = _run_on(doc, card, factory=FakeFactory(decode_code=decode_code))
        assert code == cli.EXIT_FAILED, (decode_code, err)
        assert len(other.calls) == 1, decode_code
