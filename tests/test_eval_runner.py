# SPDX-License-Identifier: MIT
"""Tests for the evaluation runner under ``scripts/eval``.

Everything here runs without a model: the case matrix, its budgets and the
package's configuration are checked as data, and the runner against fakes.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import hashlib
import importlib.util
import itertools
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import tomllib
import types
from argparse import Namespace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple, NoReturn, cast

import pytest
from typing_extensions import override

import docsummarizer
from docsummarizer import hardware, language, model_manager, native, paths, provenance
from docsummarizer.gguf import inspect_gguf
from docsummarizer.model_manager import (
    SUMMARY_TYPE_BRIEF,
    SUMMARY_TYPE_DETAILED,
    SUMMARY_TYPES,
    Summarizer,
)
from eval import cases, metrics, run
from tests import render_fakes
from tests.fake_llama import (
    AbortCallback,
    FakeHandler,
    FakeLlama,
    FakeLlamaPackage,
    chat_handler_from,
    make_facts,
    shell,
)
from tests.gguf_writer import write_model_gguf
from tests.test_eval_metrics import _REWORDED
from tests.test_gguf import _qwen35_hybrid

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from typing import TypeAlias

    from docsummarizer.gguf import GgufFacts
    from docsummarizer.hardware import ComputePlan
    from docsummarizer.model_manager import (
        CreateChatCompletionResponse,
        CreateChatCompletionStreamResponse,
        ModelRecord,
    )
    from docsummarizer.non_thinking import Formatter

    # A fake's answer to the messages and options of one completion.
    _Respond: TypeAlias = Callable[[Sequence[Mapping[str, str]], Mapping[str, object]], str]
    _Machine: TypeAlias = Literal["clear", "contended", "unknown"]

_LOG = logging.getLogger(__name__)

_REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _fresh_native() -> Iterator[None]:
    """Each test starts as a fresh process would: no library set selected yet."""
    native._reset_native_state()
    hardware._reset_process_state()
    run._NATIVE_RUN.selection = None
    yield
    native._reset_native_state()
    hardware._reset_process_state()
    run._NATIVE_RUN.selection = None


class _GrammarStandIn:
    """``llama_cpp.LlamaGrammar`` as the runner builds it: like the real one, it keeps the text."""

    def __init__(self, text: str) -> None:
        self.text: str = text

    @classmethod
    def from_string(cls, grammar: str, *, verbose: bool = True) -> _GrammarStandIn:
        assert not verbose
        return cls(grammar)


def _fake_llama(
    monkeypatch: pytest.MonkeyPatch,
    chat_format: object = render_fakes,
    package: types.ModuleType | None = None,
) -> types.ModuleType:
    """A ``llama_cpp`` the app's selector loads as installed, with what the runner reads of it.

    ``package`` is the module to dress as installed; a bare module by default.
    """
    pkg = types.ModuleType("llama_cpp") if package is None else package
    pkg.__spec__ = importlib.util.spec_from_loader("llama_cpp", loader=None)
    pkg.__file__ = str(Path("fake-site", "llama_cpp", "__init__.py"))
    monkeypatch.setattr(pkg, "__version__", "0.3.35", raising=False)
    monkeypatch.setattr(pkg, "llama_supports_gpu_offload", lambda: False, raising=False)
    monkeypatch.setattr(pkg, "llama_chat_format", chat_format, raising=False)
    monkeypatch.setattr(pkg, "LlamaGrammar", _GrammarStandIn, raising=False)
    monkeypatch.setitem(sys.modules, "llama_cpp", pkg)
    return pkg


def test_tier_matrices_match_the_spec() -> None:
    """The tiers hold exactly the cases the evaluation procedure names, in order."""
    for name, tier in cases.TIERS.items():
        _LOG.info("tier %s: %s cases", name, len(tier))

    smoke = cases.TIERS["smoke"]
    assert len(smoke) == 18
    auto_docs = ("zh-lit-s", "zh-mix-s", "de-lit-s", "en-lit-s", "zh-lit-m")
    auto = [
        cases.Case(doc, summary_type, "auto")
        for doc in auto_docs
        for summary_type in (SUMMARY_TYPE_BRIEF, SUMMARY_TYPE_DETAILED)
    ]
    explicit = [
        cases.Case("de-lit-s", SUMMARY_TYPE_DETAILED, "Spanish"),
        cases.Case("zh-lit-s", SUMMARY_TYPE_DETAILED, "German"),
        cases.Case("en-lit-s", SUMMARY_TYPE_DETAILED, "Chinese"),
        cases.Case("en-lit-s", SUMMARY_TYPE_DETAILED, "Traditional Chinese"),
    ]
    stop = [cases.Case("stop-prompt", SUMMARY_TYPE_DETAILED, "auto", stop=True)]
    m12a = [
        cases.Case("zh-lit-s", SUMMARY_TYPE_BRIEF, "auto", m12a=True),
        cases.Case("zh-lit-s", SUMMARY_TYPE_DETAILED, "auto", m12a=True),
        cases.Case("zh-lit-m", SUMMARY_TYPE_DETAILED, "auto", m12a=True),
    ]
    assert list(smoke) == auto + explicit + stop + m12a

    lang = cases.TIERS["lang"]
    assert len(lang) == 37
    lang_auto = {
        (case.doc, case.summary_type, case.split)
        for case in lang
        if case.language == "auto" and case.doc in cases.LANGUAGE_SET_IDS
    }
    assert lang_auto == {
        (doc, summary_type, split)
        for doc in cases.LANGUAGE_SET_IDS
        for summary_type in SUMMARY_TYPES
        for split in (False, True)
    }
    assert len(cases.LANGUAGE_SET_IDS) == 6
    assert cases.Case("zht-lit-s", SUMMARY_TYPE_DETAILED, "German") in lang

    full = cases.TIERS["full"]
    assert set(smoke) | set(lang) <= set(full)
    corpus_auto = {
        cases.Case(doc, summary_type, "auto")
        for doc in cases.CORPUS_IDS
        for summary_type in SUMMARY_TYPES
    }
    assert len(corpus_auto) == 33
    assert corpus_auto <= set(full)

    for name, tier in cases.TIERS.items():
        ids = [case.id for case in tier]
        assert len(ids) == len(set(ids)), name
        # The Stop case writes its own input, so no manifest has to hold it.
        assert all((case.doc in cases.DOCUMENTS) != case.stop for case in tier), name
        assert all(case.summary_type in SUMMARY_TYPES for case in tier), name
        assert set(cases.TIER_TYPES[name]) >= {case.summary_type for case in tier}, name

    assert cases.Case("zh-lit-s", "brief", "auto").id == "zh-lit-s/brief/auto"
    split_id = cases.Case("fr-lit-s", "detailed", "auto", split=True).id
    assert split_id == "fr-lit-s/detailed/auto@split"
    m12a_id = cases.Case("zh-lit-m", "detailed", "auto", m12a=True).id
    assert m12a_id == "zh-lit-m/detailed/auto#m12a"
    assert stop[0].id == "stop-prompt"


def test_split_documents_exceed_the_split_budget() -> None:
    """Every document of a split case is longer than one part at ``SPLIT_N_CTX``.

    Catches a split context whose budget a ~2-3k-token document fits in one
    part, so the split pass measures nothing multi-part.
    """
    shell = _shell(object(), cases.SPLIT_N_CTX)
    singles = {
        summary_type: shell._input_budget(
            "B1" if summary_type == SUMMARY_TYPE_BRIEF else "J1", summary_type, 3
        )
        for summary_type in SUMMARY_TYPES
    }
    _LOG.info("single-pass budgets at %s: %s", cases.SPLIT_N_CTX, singles)

    split_docs = sorted({case.doc for case in cases.TIERS["lang"] if case.split})
    budget = max(singles.values())
    for doc in split_docs:
        margin = cases.DOCUMENTS[doc].tokens - budget
        _LOG.info("%s: margin %s", doc, margin)
        assert margin > 0, doc
    _LOG.info("documents checked: %s", len(split_docs))
    assert split_docs
    assert cases.SPLIT_N_CTX == 4096


def test_no_real_path_in_harness_files() -> None:
    """No harness file names a real machine's paths."""
    needles = ["/" + "mnt/", "C:" + "\\", "/" + "home/", "\\" + "Users" + "\\"]
    files = sorted(
        [*(_REPO / "scripts" / "eval").glob("*.py"), *(_REPO / "tests").glob("test_eval_*.py")]
    )
    hits: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        hits.extend(f"{path.name}: {needle}" for needle in needles if needle in text)
    _LOG.info("files scanned: %s; hits: %s", len(files), hits)
    assert files
    assert hits == []


def test_language_classifier_is_a_core_dependency() -> None:
    """The language classifier is a core dependency, declared once.

    Catches the classifier kept in a temporary extra that a later change must
    delete.
    """
    config = tomllib.loads((_REPO / "pyproject.toml").read_text(encoding="utf-8"))
    project = cast("dict[str, object]", config["project"])
    dependencies = cast("list[str]", project["dependencies"])
    matched = [
        entry
        for entry in dependencies
        if re.split(r"[<>=!~ \[]", entry, maxsplit=1)[0] == "py3langid"
    ]
    _LOG.info("core entry: %s", matched)
    assert "eval" not in cast("dict[str, object]", project.get("optional-dependencies", {}))
    assert len(matched) == 1
    assert (_REPO / "typings" / "py3langid" / "langid.pyi").is_file()


def test_gated_set_is_derived(tmp_path: Path) -> None:
    """The files whose change needs a measured run follow the pipeline's imports.

    Catches a hand-listed set (roots only), so a newly imported module escapes
    the gate.
    """
    package = Path(docsummarizer.__file__).parent
    real = run.derive_gated(package)
    _LOG.info(
        "gated files: %s %s; missing roots: %s", len(real.files), real.files, real.missing_roots
    )
    assert len(real.files) > 0
    assert {"model_manager.py", "provenance.py"} <= set(real.files)
    assert not set(run.NOT_GATED) & set(real.files)
    for root in ("native.py", "hardware.py"):
        if not (package / root).exists():
            assert root in real.missing_roots

    synthetic = tmp_path / "pkg"
    synthetic.mkdir()
    _ = (synthetic / "model_manager.py").write_text(
        "from . import logger\n\n\ndef load():\n    from .extra import x\n\n    return x\n",
        encoding="utf-8",
    )
    _ = (synthetic / "extra.py").write_text("x = 1\n", encoding="utf-8")
    _ = (synthetic / "logger.py").write_text("", encoding="utf-8")
    _ = (synthetic / "provenance.py").write_text("", encoding="utf-8")
    gated = run.derive_gated(synthetic)
    _LOG.info("synthetic gated: %s", gated.files)
    assert "extra.py" in gated.files
    assert "logger.py" not in gated.files
    assert gated.missing_roots == ("native.py", "hardware.py")

    before = run.gated_hash(synthetic, gated.files)
    _ = (synthetic / "extra.py").write_text("x = 2\n", encoding="utf-8")
    after_extra = run.gated_hash(synthetic, gated.files)
    assert after_extra != before
    _ = (synthetic / "logger.py").write_text("y = 1\n", encoding="utf-8")
    assert run.gated_hash(synthetic, run.derive_gated(synthetic).files) == after_extra


def test_the_gated_walk_parses_a_file_again_only_when_it_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when every run parses the package anew: seconds each over a copy full of mutants."""
    root = tmp_path / "model_manager.py"
    _ = root.write_text("from . import first_seen\n", encoding="utf-8")
    for name in ("first_seen.py", "seen_later.py"):
        _ = (tmp_path / name).write_text(f"# {name}\n", encoding="utf-8")
    parsed: list[str] = []
    real_parse = ast.parse

    def counted(source: str, filename: str) -> ast.Module:
        parsed.append(filename)
        return real_parse(source, filename)

    # Undone before the asserts: pytest parses with it too, to print a failure.
    with monkeypatch.context() as counting:
        counting.setattr(ast, "parse", counted)
        first, again = run.derive_gated(tmp_path), run.derive_gated(tmp_path)
        _ = root.write_text("from . import seen_later\n", encoding="utf-8")
        changed = run.derive_gated(tmp_path)

    assert first == again
    assert first.files == ("first_seen.py", "model_manager.py")
    assert changed.files == ("model_manager.py", "seen_later.py")
    assert parsed == ["model_manager.py", "first_seen.py", "model_manager.py", "seen_later.py"]


class _Times(NamedTuple):
    user: float
    system: float


class _Map(NamedTuple):
    path: str


_OWN_PID = 999


class _FakeProcess:
    """A process as ``psutil`` reports it, with an invented executable name."""

    def __init__(
        self, pid: int, exe: str, cpu: float, maps: tuple[str, ...] = (), *, denied: bool = False
    ) -> None:
        self.pid: int = pid
        self._exe: str = exe
        self._cpu: float = cpu
        self._maps: tuple[str, ...] = maps
        self._denied: bool = denied

    def memory_maps(self) -> list[_Map]:
        import psutil

        if self._denied:
            raise psutil.AccessDenied
        return [_Map(path) for path in self._maps]

    def exe(self) -> str:
        return self._exe

    def cpu_times(self) -> _Times:
        return _Times(self._cpu / 2, self._cpu / 2)


def _processes(*, at_end: bool, only: tuple[int, ...] | None = None) -> list[_FakeProcess]:
    table = [
        (101, "/usr/bin/inkwell-mapper", (2.0, 7.5), ("/x/libllama.so",), False),
        (102, "/opt/x/quill-llama-runner", (0.0, 5.0), (), False),
        (103, "/usr/bin/tallow-idle", (3.0, 3.0), ("/x/libggml-base.so",), False),
        (104, "/usr/bin/sealed-box", (1.0, 1.0), (), True),
        (105, "/usr/bin/kettle-clean", (0.0, 50.0), ("/x/libc.so",), False),
        (_OWN_PID, "/usr/bin/python3", (0.0, 60.0), ("/x/libggml.so",), False),
    ]
    return [
        _FakeProcess(pid, exe, cpu[1] if at_end else cpu[0], maps, denied=denied)
        for pid, exe, cpu, maps, denied in table
        if only is None or pid in only
    ]


def test_contention_counts_llama_maps_and_access_denied() -> None:
    """A model process marks a run only when it used the CPU during that run.

    Catches a presence count (an idle match marks the run), and ``unknown``
    counted toward contention.
    """
    start = run.take_snapshot(_processes(at_end=False), _OWN_PID, host_processes=None)
    end = run.take_snapshot(_processes(at_end=True), _OWN_PID, host_processes=None)
    result = run.count_contention(start, end)
    _LOG.info("full table: %s", result)
    assert result.local.count == 2
    assert result.local.unknown == 1
    assert set(result.local.busy) == {"inkwell-mapper", "quill-llama-runner"}
    assert result.local.idle == ("tallow-idle",)
    assert _OWN_PID not in end.local
    assert result.host is None
    assert result.contended

    idle_only = (103, 104)
    start = run.take_snapshot(
        _processes(at_end=False, only=idle_only), _OWN_PID, host_processes=None
    )
    end = run.take_snapshot(_processes(at_end=True, only=idle_only), _OWN_PID, host_processes=None)
    quiet = run.count_contention(start, end)
    _LOG.info(
        "idle only: count=%s unknown=%s idle=%s",
        quiet.local.count,
        quiet.local.unknown,
        quiet.local.idle,
    )
    assert quiet.local.count == 0
    assert quiet.local.unknown == 1
    assert quiet.local.idle == ("tallow-idle",)
    assert not quiet.contended


def _host_table(cpu_seconds: str) -> str:
    """The host's process table as the Windows query prints it: a header, then rows.

    The last row is a protected process, whose CPU cell is empty.
    """
    return (
        '"Id","ProcessName","CPU"\n'
        f'"4242","orchard-llama-host","{cpu_seconds}"\n'
        '"5151","ledger-sync","2.5"\n'
        '"6363","sealed-llama-guard",\n'
    )


def test_host_process_table_reads_float_seconds() -> None:
    """CPU is float seconds; the header and an empty CPU cell are skipped.

    Catches a parser still reading an ``H:MM:SS`` clock, which reads no row
    of the host's table, so the host side counts nothing.
    """
    parsed = run.parse_host_processes(_host_table("2.25"))
    _LOG.info("parsed host table: %s", parsed)
    assert parsed == {4242: ("orchard-llama-host", 2.25)}


def test_contention_counts_host_side(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Windows side of a WSL run is counted by the same CPU rule.

    Catches the host side left out, so a busy model process on the Windows
    side of a WSL run goes uncounted.
    """
    start = run.take_snapshot([], _OWN_PID, host_processes=lambda: _host_table("2.0"))
    assert start.host_state == "ok"

    busy = run.count_contention(
        start, run.take_snapshot([], _OWN_PID, host_processes=lambda: _host_table("7.25"))
    )
    _LOG.info("(a) host advanced 5 s: %s", busy.host)
    assert busy.host is not None
    assert busy.host.count == 1
    assert busy.contended

    idle = run.count_contention(
        start, run.take_snapshot([], _OWN_PID, host_processes=lambda: _host_table("2.0"))
    )
    _LOG.info("(b) host idle: %s", idle.host)
    assert idle.host is not None
    assert idle.host.count == 0
    assert idle.host.idle == ("orchard-llama-host",)
    assert not idle.contended

    blind = run.take_snapshot([], _OWN_PID, host_processes=lambda: None)
    unknown = run.count_contention(blind, blind)
    _LOG.info("(c) no interop: host_state=%s host=%s", blind.host_state, unknown.host)
    assert blind.host_state == "unknown"
    assert unknown.host is not None
    assert unknown.host.count is None
    assert not unknown.contended

    def refuse() -> NoReturn:
        pytest.fail("host process table read off WSL")

    monkeypatch.setattr(run, "under_wsl", lambda: False)
    monkeypatch.setattr(run, "read_host_processes", refuse)
    off_wsl = run.snapshot_now()
    _LOG.info("(d) off WSL: host_state=%s", off_wsl.host_state)
    assert off_wsl.host_state == "n/a"
    assert run.count_contention(off_wsl, off_wsl).host is None


def test_bootstrap_points_app_data_at_the_eval_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """App data and the imported package both come from the eval dir's run.

    Catches a module-level ``from eval import cases``, which resolves
    ``docsummarizer`` before ``bootstrap()`` runs.
    """
    monkeypatch.setattr(sys, "path", list(sys.path))
    app_data = tmp_path / "appdata"
    run.bootstrap(app_data)
    assert paths.app_data_dir("logs").is_relative_to(app_data)
    assert Path(docsummarizer.__file__).resolve().is_relative_to(_REPO / "src")

    tree = ast.parse((_REPO / "scripts" / "eval" / "run.py").read_text(encoding="utf-8"))
    banned = {"eval", "cases", "metrics", "docsummarizer"}
    counted = 0
    hits: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.If) and ast.unparse(node.test) == "TYPE_CHECKING":
            continue
        if isinstance(node, ast.Import):
            counted += 1
            hits += [a.name for a in node.names if a.name.split(".")[0] in banned]
        elif isinstance(node, ast.ImportFrom):
            counted += 1
            module = node.module or ""
            if node.level or module.split(".")[0] in banned:
                hits.append("." * node.level + module)
    _LOG.info("module-level imports counted: %s; banned: %s", counted, hits)
    assert counted > 0
    assert hits == []


def _write_manifest(eval_dir: Path, docs: Sequence[Mapping[str, object]]) -> Path:
    corpus = eval_dir / "corpus"
    corpus.mkdir(parents=True, exist_ok=True)
    manifest = corpus / "manifest.json"
    _ = manifest.write_text(json.dumps({"documents": docs}), encoding="utf-8")
    return manifest


def _manifest_entry(eval_dir: Path, doc_id: str, text: str, **fields: object) -> dict[str, object]:
    corpus = eval_dir / "corpus"
    corpus.mkdir(parents=True, exist_ok=True)
    _ = (corpus / f"{doc_id}.txt").write_text(text, encoding="utf-8")
    entry: dict[str, object] = {
        "id": doc_id,
        "file": f"{doc_id}.txt",
        "label": cases.DOCUMENTS[doc_id].label,
        "source": "project-written",
        "licence": "project",
        "tokens": len(text) // 3,
        "parts": 1,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }
    entry.update(fields)
    return entry


def test_manifest_absent_unreadable_and_mismatch(tmp_path: Path) -> None:
    def refused(eval_dir: Path, *, verify: bool = False) -> str:
        def attempt() -> None:
            documents = run.load_manifest(eval_dir)
            if verify:
                run.verify_documents(documents.values())

        with pytest.raises(run.ManifestError) as caught:
            attempt()
        _LOG.info("refused: %s", caught.value)
        return str(caught.value)

    assert "absent" in refused(tmp_path / "none")

    as_dir = tmp_path / "as-dir"
    (as_dir / "corpus" / "manifest.json").mkdir(parents=True)
    assert "unreadable" in refused(as_dir)

    bad_json = tmp_path / "bad-json"
    (bad_json / "corpus").mkdir(parents=True)
    _ = (bad_json / "corpus" / "manifest.json").write_text("{not json", encoding="utf-8")
    assert "unreadable" in refused(bad_json)

    text = "Die Bäckerei im Dorf öffnet jeden Morgen um fünf Uhr."
    missing = tmp_path / "missing"
    entry = _manifest_entry(missing, "de-lit-s", text)
    _ = _write_manifest(missing, [entry])
    (missing / "corpus" / "de-lit-s.txt").unlink()
    assert "absent: de-lit-s" in refused(missing, verify=True)

    changed = tmp_path / "changed"
    _ = _write_manifest(changed, [_manifest_entry(changed, "de-lit-s", text, sha256="0" * 64)])
    assert "sha256: de-lit-s" in refused(changed, verify=True)

    relabelled = tmp_path / "relabelled"
    _ = _write_manifest(relabelled, [_manifest_entry(relabelled, "de-lit-s", text, label="fr")])
    assert "label: de-lit-s" in refused(relabelled)

    no_script = tmp_path / "no-script"
    _ = _write_manifest(
        no_script, [_manifest_entry(no_script, "zh-lit-s", "村里的面包店每天清晨开门。")]
    )
    assert "script: zh-lit-s" in refused(no_script)

    good = tmp_path / "good"
    _ = _write_manifest(good, [_manifest_entry(good, "de-lit-s", text)])
    documents = run.load_manifest(good)
    run.verify_documents(documents.values())
    assert documents["de-lit-s"].label == "de"
    assert len(run.corpus_hash(documents.values())) == 64


def test_git_state_distinguishes_missing_git(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    no_repo = run.git_state(tmp_path)
    _LOG.info("not a repo: %s", no_repo)
    assert no_repo.commit is None
    assert no_repo.error
    assert "not a git repository" in no_repo.error

    def no_tool(_name: str) -> None:
        return None

    monkeypatch.setattr(shutil, "which", no_tool)
    no_git = run.git_state(tmp_path)
    _LOG.info("no git: %s", no_git)
    assert no_git.commit is None
    assert no_git.error == "git not found"


# --------------------------------------------------------------------------- #
# The case loop, against a fake model
# --------------------------------------------------------------------------- #

_DOC_MARKER = "Document:\n"
_POOL_MARKER = "\n\nPoints:\n"
_SINGLE_TEXT = (
    "The river ferry leaves the wooden pier at six every morning. "
    "Its captain checks the ropes and the engine before anyone boards. "
    "Students ride it to the school on the far bank."
)
_MULTI_TEXT = " ".join(
    f"In week {i} the school garden grew beans, carrots and tall yellow sunflowers."
    for i in range(120)
)
_LONG_RESPONSE = "\n  " + ("The ferry crosses the river twice an hour. " * 120)[:5000] + "  \n"
_PROSE = "The village bakery opens early every morning and sells fresh bread to everyone."


def _document_of(messages: Sequence[Mapping[str, str]]) -> str:
    user = messages[-1]["content"]
    body = user.split(_DOC_MARKER, 1)[-1]
    return body.rsplit("\n\n", 1)[0]


def _default_respond(messages: Sequence[Mapping[str, str]], kwargs: Mapping[str, object]) -> str:
    """Valid Detailed/Structured JSON when asked for JSON, else prose.

    Consolidation gets ids and a conclusion, never a point: a real one writes no quote.
    """
    if "response_format" in kwargs and _POOL_MARKER in messages[-1]["content"]:
        ids = {name: [0] for name in ("PURPOSE", "METHOD", "RESULTS")}
        lead = "A ferry serves the village and its school every single day."
        return json.dumps({"lead": lead, "select": [0], "sections": ids, "conclusions": [lead]})
    if "response_format" in kwargs:
        sentences = provenance.split_sentences(_document_of(messages))
        doc = _document_of(messages)
        quote = doc[sentences[0][0] : sentences[0][1]] if sentences else ""
        point = {"text": "The ferry runs every morning across the river.", "quote": quote}
        sections = {name: [point] for name in model_manager._STRUCTURED_SECTIONS}
        lead = "A ferry serves the village and its school every single day."
        return json.dumps({"lead": lead, "points": [point], "sections": sections})
    if _SINGLE_TEXT in messages[-1]["content"]:
        return _LONG_RESPONSE
    return _PROSE


def _completion(text: str, finish: str = "stop") -> CreateChatCompletionResponse:
    return {
        "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": finish}]
    }


def _stopped(_messages: Sequence[Mapping[str, str]], _kwargs: Mapping[str, object]) -> str:
    return "stop"


class _EvalLLM:
    """A model stand-in: records ``reset`` and every completion in ``events``.

    It has no ``set_seed``: a request carries its seed on each completion, so a
    runner that seeds the model itself fails here.
    """

    def __init__(self, respond: _Respond | None = None) -> None:
        self.events: list[tuple[str]] = []
        self.completions: int = 0
        self.respond: _Respond = respond or _default_respond
        self.finish: _Respond = _stopped  # each completion's finish_reason
        self.built: list[int] = []  # the n_ctx of each summarizer built around this fake

    def tokenize(self, text: bytes, **_options: bool) -> list[int]:
        return [0] * (len(text) // 3)

    def reset(self) -> None:
        self.events.append(("reset",))

    def create_chat_completion(
        self, *, messages: Sequence[Mapping[str, str]], stream: bool = False, **kwargs: object
    ) -> CreateChatCompletionResponse | Iterator[CreateChatCompletionStreamResponse]:
        self.completions += 1
        self.events.append(("call",))
        text = self.respond(messages, kwargs)
        finish = self.finish(messages, kwargs)
        if stream:
            return self._stream(text, finish)
        return _completion(text, finish)

    def _stream(self, text: str, finish: str) -> Iterator[CreateChatCompletionStreamResponse]:
        half = len(text) // 2
        for piece in (text[:half], text[half:]):
            yield {"choices": [{"delta": {"content": piece}, "finish_reason": None}]}
        yield {"choices": [{"delta": {}, "finish_reason": finish}]}


def _shell(fake: object, n_ctx: int, llama: object | None = None) -> Summarizer:
    """A Summarizer around ``fake`` without running ``__init__`` (no llama-cpp needed)."""
    return shell(fake, n_ctx, llama=llama)


def _built(summarizer: Summarizer) -> run.RunnerModel:
    """The runner's load site's answer for ``summarizer``: its own plan, no fallback."""
    loaded = hardware.Loaded(summarizer=summarizer, plan=summarizer.plan, fallback_reason=None)
    return run.RunnerModel(loaded, 0.0, ())


@pytest.fixture
def eval_llm(monkeypatch: pytest.MonkeyPatch) -> _EvalLLM:
    """Every ``build_summarizer`` returns a shell around one shared fake, at the asked context."""
    fake = _EvalLLM()
    _ = _fake_llama(monkeypatch)

    def build(build: run.ModelBuild, *, n_ctx: int | None = None) -> run.RunnerModel:
        size = n_ctx or build.n_ctx or model_manager.DEFAULT_MODEL.n_ctx
        fake.built.append(size)
        return _built(_shell(fake, size))

    monkeypatch.setattr(run, "build_summarizer", build)
    monkeypatch.setattr(run, "snapshot_now", _empty_snapshot)
    monkeypatch.setattr(sys, "path", list(sys.path))
    return fake


def _empty_snapshot() -> run.ContentionSnapshot:
    return run.ContentionSnapshot({}, 0, None, "n/a")


def test_case_loop_captures_every_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every completion of every case run is kept in full, before any clean-up.

    Catches capturing the post-processed return of ``_complete``, or only the
    final call, and a runner that resets the model beside the request's own
    seed-0 reset.
    """

    def refuse(*_args: object, **_kwargs: object) -> NoReturn:
        pytest.fail("socket")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    snapshots: list[int] = []

    def counted() -> run.ContentionSnapshot:
        snapshots.append(1)
        return _empty_snapshot()

    monkeypatch.setattr(run, "snapshot_now", counted)

    fake = _EvalLLM()
    summarizer = _shell(fake, 4096)
    specs = [
        run.RunSpec(cases.Case(doc, summary_type, "auto"), 0)
        for doc in ("single", "multi")
        for summary_type in SUMMARY_TYPES
    ]
    texts = {"single": _SINGLE_TEXT, "multi": _MULTI_TEXT}
    targets = {spec.case.id: metrics.Target("en", None) for spec in specs}
    runs = run.run_cases(summarizer, specs, texts, targets)

    # The request's own seed-0 reset, right before its first call, is a case's only one.
    segments: list[list[tuple[str]]] = []
    for event in fake.events:
        if event == ("reset",):
            segments.append([])
        segments[-1].append(event)
    assert len(segments) == len(specs)
    for case_run, segment in zip(runs, segments, strict=True):
        made = sum(1 for event in segment if event == ("call",))
        _LOG.info(
            "%s: captured %s, made %s, parts %s",
            case_run.case,
            len(case_run.calls),
            made,
            case_run.parts,
        )
        assert segment[:2] == [("reset",), ("call",)]
        assert len(case_run.calls) == made
        assert case_run.error is None
        assert case_run.repetition == 0
        assert case_run.contention["contended"] is False
        assert case_run.contended is False
    total = sum(len(case_run.calls) for case_run in runs)
    _LOG.info("captured %s calls, the fake made %s", total, fake.completions)
    assert total == fake.completions
    assert len(snapshots) == 2 * len(specs)

    contents = [call.content for case_run in runs for call in case_run.calls]
    assert _LONG_RESPONSE in contents
    assert all(case_run.parts > 1 for case_run in runs if case_run.case.startswith("multi/"))
    assert all(case_run.parts == 1 for case_run in runs if case_run.case.startswith("single/"))


def test_capture_records_kwargs_and_result_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each JSON call's line keeps the schema it was sent; the result keeps its part counts.

    Catches a call line written without its keyword arguments, which leaves M5
    no schema to check, or a result line without the part counts M6 sums.
    """
    monkeypatch.setattr(run, "snapshot_now", _empty_snapshot)
    spec = run.RunSpec(cases.Case("multi", SUMMARY_TYPE_DETAILED, "auto"), 0)
    targets = {spec.case.id: metrics.Target("en", None)}
    [case_run] = run.run_cases(_shell(_EvalLLM(), 4096), [spec], {"multi": _MULTI_TEXT}, targets)
    lines = run._call_lines(0, case_run)
    forms = [
        cast("dict[str, object]", line["kwargs"]["response_format"])
        for line in lines
        if "response_format" in line["kwargs"]
    ]
    result = run._case_run_line(0, case_run)["result"]
    _LOG.info(
        "calls captured: %s, json calls: %s, parts: %s", len(lines), len(forms), case_run.parts
    )
    assert case_run.parts > 1
    assert forms
    assert all(form["type"] == "json_object" and "schema" in form for form in forms)
    assert result is not None
    assert result.get("parts_total") == case_run.parts
    m5 = case_run.metrics["M5"]
    assert m5 is not None
    assert m5["calls"] == len(forms)
    assert case_run.metrics["M6"] is not None


def test_case_run_records_document_size(monkeypatch: pytest.MonkeyPatch) -> None:
    """A case run keeps the length its citations index and the tokens its count was read from.

    Catches the stripped length stored as ``document_chars`` (offsets index the
    text as passed) or a token count of the unstripped text.
    """
    monkeypatch.setattr(run, "snapshot_now", _empty_snapshot)
    text = "\n\n   " + _SINGLE_TEXT + "\n"
    spec = run.RunSpec(cases.Case("single", SUMMARY_TYPE_DETAILED, "auto"), 0)
    targets = {spec.case.id: metrics.Target("en", None)}
    [case_run] = run.run_cases(_shell(_EvalLLM(), 4096), [spec], {"single": text}, targets)
    line = run._case_run_line(0, case_run)
    _LOG.info("chars %s, tokens %s", line["document_chars"], line["document_tokens"])
    assert line["document_chars"] == len(text)
    assert line["document_tokens"] == len(_SINGLE_TEXT.encode()) // 3
    m10 = case_run.metrics["M10"]
    assert m10 is not None
    assert m10["target"] == [model_manager.detailed_point_count(len(_SINGLE_TEXT) // 3)]


class _WarmingLLM(_EvalLLM):
    """``_EvalLLM`` with the raw completion a GPU build's warm-up runs, which it can fail."""

    def __init__(self) -> None:
        super().__init__()
        self.fail_warm_up: bool = False

    def create_completion(self, prompt: list[int], max_tokens: int) -> dict[str, object]:
        del prompt, max_tokens
        if self.fail_warm_up:
            msg = "warm-up failed"
            raise RuntimeError(msg)
        return {}


_CARD = hardware.GpuDevice(
    index=1,
    name="Vulkan0",
    description="Test GPU A",
    kind=hardware.KIND_DISCRETE,
    vram_total=8 * 2**30,
    vram_free=7 * 2**30,
    device_id=None,
)


def _machine(*gpus: hardware.GpuDevice) -> hardware.HardwareReport:
    """Eight logical CPUs and 32 GiB, with ``gpus`` on a Vulkan set, else a CPU set."""
    return hardware.HardwareReport(
        cpu_logical=8,
        cpu_physical=4,
        cpu_performance=4,
        ram_total=32 * 2**30,
        ram_available=16 * 2**30,
        lib_set="vulkan" if gpus else "cpu",
        lib_reason="test",
        gpus=gpus,
    )


def _app_load(
    monkeypatch: pytest.MonkeyPatch, report: hardware.HardwareReport, fake: _EvalLLM
) -> list[tuple[ComputePlan, int]]:
    """The runner's real load site on a fake machine, model header and factory.

    Returns the factory's calls, ``(plan, n_ctx)`` each, as they happen.
    """
    _ = _fake_llama(monkeypatch)
    facts = make_facts()

    def detect(**_options: object) -> hardware.HardwareReport:
        return report

    def inspect(_path: Path) -> GgufFacts:
        return facts

    calls: list[tuple[ComputePlan, int]] = []

    def factory(_record: ModelRecord, plan: ComputePlan, n_ctx: int) -> Summarizer:
        calls.append((plan, n_ctx))
        return shell(fake, n_ctx, plan=plan)

    monkeypatch.setattr(hardware, "detect_hardware", detect)
    monkeypatch.setattr(hardware, "_ram_available", lambda: report.ram_available)
    monkeypatch.setattr(model_manager, "inspect_gguf", inspect)
    monkeypatch.setattr(model_manager, "summarizer_factory", factory)
    monkeypatch.setattr(run, "snapshot_now", _empty_snapshot)
    monkeypatch.setattr(sys, "path", list(sys.path))
    return calls


def _one_case_argv(eval_dir: Path, model: Path, *flags: str) -> list[str]:
    tier = ["--tier", "smoke", "--case", "zh-lit-m", "--model", str(model)]
    return ["--eval-dir", str(eval_dir), *tier, *flags]


def test_runner_builds_through_build_summarizer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A tier run's model comes from the app's builder, on the app's plan or the overrides on it.

    Catches a runner that constructs ``Summarizer`` itself (factory calls 0),
    one that ignores an override, and an override that falls back to the CPU
    in silence.
    """
    report = _machine(_CARD)
    fake = _WarmingLLM()
    calls = _app_load(monkeypatch, report, fake)
    expected = hardware.plan_compute(
        report,
        make_facts(),
        n_ctx=model_manager.LOCAL_N_CTX,
        request="auto",
        threads=None,
        guard_suspended=False,
        session_fallback=None,
    )
    model = _gguf(tmp_path)

    def tier(name: str, *flags: str) -> tuple[list[ComputePlan], dict[str, object]]:
        calls.clear()
        eval_dir = _corpus(tmp_path / name, ("zh-lit-m",))
        code = run.main(_one_case_argv(eval_dir, model, *flags))
        out = capsys.readouterr().out
        _LOG.info("%s %s -> %s\n%s\nfactory calls: %s", name, flags, code, out, calls)
        assert code == 0, f"factory calls: {len(calls)}"
        assert {n_ctx for _, n_ctx in calls} == {model_manager.LOCAL_N_CTX}
        builds = cast("list[dict[str, object]]", _results(eval_dir)[0]["builds"])
        assert len(builds) == 1
        return [plan for plan, _ in calls], {**_results(eval_dir)[0], **builds[0]}

    plans, header = tier("auto")
    assert len(plans) == 1, f"factory calls: {len(plans)}"
    assert dataclasses.asdict(plans[0]) == dataclasses.asdict(expected)
    assert expected.device == _CARD
    assert header["plan"] == dataclasses.asdict(expected)
    assert (header["backend"], header["overrides"], header["fallback_reason"]) == (
        "gpu:Test GPU A",
        [],
        None,
    )

    plans, header = tier("override", "--threads", "3", "--n-gpu-layers", "5")
    got = plans[0]
    assert (got.n_threads, got.n_threads_batch, got.n_gpu_layers, got.layers_on_gpu) == (3, 3, 5, 5)
    assert got.device == _CARD
    assert (header["threads"], header["n_gpu_layers"]) == (3, 5)
    assert header["overrides"] == ["threads", "n_gpu_layers"]

    plans, header = tier("off", "--n-gpu-layers", "0")
    assert (plans[0].device, plans[0].reason, header["backend"]) == (None, "user_off", "cpu")

    fake.fail_warm_up = True
    plans, header = tier("fallback")
    assert [plan.device for plan in plans] == [_CARD, None]
    assert (plans[1].reason, header["fallback_reason"]) == (
        "fallback_load",
        "RuntimeError: warm-up failed",
    )
    calls.clear()
    eval_dir = _corpus(tmp_path / "no-fallback", ("zh-lit-m",))
    with pytest.raises(RuntimeError, match="warm-up failed"):
        _ = run.main(_one_case_argv(eval_dir, model, "--threads", "3"))
    assert [plan.device for plan, _ in calls] == [_CARD]


def test_runner_refuses_gpu_layers_on_a_cpu_plan(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--n-gpu-layers N`` where the app plans the CPU is refused, naming the plan's reason.

    Catches an override that builds a device-less plan with layers set: a load
    the app never makes, with no crash guard and no warm-up.
    """
    calls = _app_load(monkeypatch, _machine(), _WarmingLLM())
    eval_dir = _corpus(tmp_path / "eval", ("zh-lit-m",))
    code = run.main(_one_case_argv(eval_dir, _gguf(tmp_path), "--n-gpu-layers", "5"))
    out = capsys.readouterr().out
    _LOG.info("%s\nfactory calls: %s", out, calls)
    assert code == 2
    assert "refused: --n-gpu-layers 5" in out
    assert "(gpu_runtime_unavailable)" in out
    assert calls == []


def test_harness_constructs_no_summarizer_directly() -> None:
    """No harness file calls ``Summarizer`` or loads a full ``Llama``: models come from the app.

    The one exempt call is the budget check's tokenizer-only
    ``Llama(vocab_only=True)``, which loads no weights. Catches a runner that
    builds its model by hand, outside the plan users get.
    """
    files = sorted((_REPO / "scripts" / "eval").glob("*.py"))
    hits: list[str] = []
    exempt: list[str] = []
    for path in files:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.id if isinstance(func, ast.Name) else None
            if isinstance(func, ast.Attribute):
                name = func.attr
            if name not in {"Summarizer", "Llama"}:
                continue
            vocab_only = any(
                keyword.arg == "vocab_only"
                and isinstance(keyword.value, ast.Constant)
                and keyword.value.value is True
                for keyword in node.keywords
            )
            (exempt if name == "Llama" and vocab_only else hits).append(
                f"{path.name}:{node.lineno}"
            )
    _LOG.info("files scanned: %s, exempt: %s, hits: %s", len(files), exempt, hits)
    assert files
    assert hits == []
    assert len(exempt) == 1


def test_case_runs_sample_at_their_own_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every completion of a case run carries the run's seed; only a seed-0 run starts cold.

    Catches: the runner calling the summarizer without the run's seed, so every
    ``--seeds`` run samples at seed 0; and a runner that resets before a later
    seed, which then measures a cold rerun no user gets.
    """
    monkeypatch.setattr(run, "snapshot_now", _empty_snapshot)
    fake = _EvalLLM()
    specs = [run.RunSpec(cases.Case("multi", "brief", "auto"), seed) for seed in (0, 2)]
    texts = {"multi": _MULTI_TEXT}
    targets = {spec.case.id: metrics.Target("en", None) for spec in specs}
    runs = run.run_cases(_shell(fake, 4096), specs, texts, targets)
    seeds = [{call.kwargs.get("seed") for call in case_run.calls} for case_run in runs]
    _LOG.info("seeds sent per run: %s; events: %s", seeds, fake.events)
    assert seeds == [{0}, {2}]
    assert all(len(case_run.calls) > 1 for case_run in runs)
    calls = [[("call",)] * len(case_run.calls) for case_run in runs]
    assert fake.events == [("reset",), *calls[0], *calls[1]]


_EN_UNITS = (
    "The village bakery opens every morning at five o'clock. "
    "The baker first heats the oven and then kneads the dough."
)
_DE_UNITS = (
    "Die Bäckerei im Dorf öffnet jeden Morgen um fünf Uhr. "
    "Der Bäcker heizt zuerst den Ofen und knetet dann den Teig."
)


def _call(
    seq: int, content: str, finish: str = "stop", *, json_call: bool = False
) -> run.CallRecord:
    kwargs: dict[str, object] = {"response_format": {"type": "json_object"}} if json_call else {}
    return run.CallRecord(
        seq,
        [],
        kwargs,
        stream=False,
        content=content,
        finish_reason=finish,
        usage=None,
        perf=None,
        error=None,
    )


def test_score_case_run_scores_every_call() -> None:
    brief = cases.Case("de-lit-s", SUMMARY_TYPE_BRIEF, "auto")
    result = model_manager.StructuredSummary(
        SUMMARY_TYPE_BRIEF,
        _DE_UNITS,
        [],
        None,
        _DE_UNITS,
        parts_total=1,
        parts_failed=0,
        cut_short=False,
        degraded_reason=None,
    )
    calls = [_call(0, _EN_UNITS), _call(1, _DE_UNITS, finish="length"), _call(2, "")]
    asked = run.ScoringInput(brief, _DE_UNITS, metrics.Target("de", None), 2)
    scored = run.score_case_run(asked, result, calls)
    _LOG.info("brief: %s", scored)
    assert scored["M2"]["passed"] is False
    assert {off["call"] for off in scored["M2"]["off_target"]} == {0}
    assert scored["M1"]["violations"] == 1
    assert scored["M1"]["failed_calls"] == [2]
    assert scored["M4"]["violations"] == 1
    assert scored["M4"]["truncated_calls"] == [1]
    assert scored["M7"] is None
    assert scored["cell"] == ["de", "prose", "multi"]

    document = "Die Fähre fährt jeden Morgen um sechs Uhr über den Fluss. Sie ist sehr alt."
    quote = "Die Fähre fährt jeden Morgen um sechs Uhr über den Fluss."
    point_text = "Die Fähre fährt jeden Morgen früh über den breiten Fluss."
    payload = {"lead": _DE_UNITS, "points": [{"text": point_text, "quote": quote}]}
    span = provenance.SourceSpan(0, len(quote), quote, 1.0)
    detailed_result = model_manager.StructuredSummary(
        SUMMARY_TYPE_DETAILED,
        _DE_UNITS,
        [model_manager.SummaryPoint(point_text, span)],
        None,
        "rendered text is never scored",
        parts_total=1,
        parts_failed=0,
        cut_short=False,
        degraded_reason=None,
    )
    detailed = cases.Case("de-lit-s", SUMMARY_TYPE_DETAILED, "auto")
    json_calls = [
        _call(0, "not json", json_call=True),
        _call(1, json.dumps(payload), json_call=True),
    ]
    asked = run.ScoringInput(detailed, document, metrics.Target("de", None), 1)
    scored = run.score_case_run(asked, detailed_result, json_calls)
    _LOG.info("detailed: %s", scored)
    assert scored["M2"]["unparsed_calls"] == 1
    assert scored["M2"]["passed"] is True
    m7 = scored["M7"]
    assert m7 is not None
    assert m7["points"] == 1
    assert m7["cited"] == 1
    assert m7["verbatim"] == 1
    assert scored["cell"] == ["de", "json", "single"]


def test_m2_reads_the_conclusions_a_consolidation_writes() -> None:
    """A consolidation's conclusions are plain strings, and in the wrong language they count.

    Catches a reader that knows only the shapes holding points.
    """
    case = cases.Case("en-lit-l", "structured", "auto")
    asked = run.ScoringInput(case, _EN_UNITS, metrics.Target("en", None), 3)
    answer = {"sections": {"PURPOSE": [0]}, "conclusions": [_DE_UNITS, 7]}
    wrong = run.score_case_run(asked, None, [_call(0, json.dumps(answer), json_call=True)])["M2"]
    _LOG.info("%s", wrong)
    assert not wrong["passed"]
    assert wrong["scored"] == len(metrics.split_units(_DE_UNITS))
    answer["conclusions"] = [_EN_UNITS]
    call = _call(0, json.dumps(answer), json_call=True)
    assert run.score_case_run(asked, None, [call])["M2"]["passed"]


def test_m12a_rerun_compares_with_the_first_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run, "snapshot_now", _empty_snapshot)
    first = cases.Case("zh-lit-s", SUMMARY_TYPE_BRIEF, "auto")
    rerun = cases.Case("zh-lit-s", SUMMARY_TYPE_BRIEF, "auto", m12a=True)
    specs = [run.RunSpec(first, 0), run.RunSpec(rerun, 0)]
    texts = {"zh-lit-s": "村里的面包店每天清晨五点开门。店主会先把炉子烧热。然后开始揉面。"}
    targets = {case.id: metrics.Target("zh", None) for case in (first, rerun)}

    same = run.run_cases(_shell(_EvalLLM(), 8192), specs, texts, targets)
    identical = same[1].metrics["M12a"]
    _LOG.info("identical: %s", identical)
    assert identical is not None
    assert identical["identical"] is True
    assert identical["violations"] == 0
    assert same[0].metrics["M12a"] is None

    answers: list[str] = []

    def drifting(*_args: object) -> str:
        answers.append(_PROSE if not answers else _PROSE.replace("early", "earlz"))
        return answers[-1]

    drifted = run.run_cases(_shell(_EvalLLM(drifting), 8192), specs, texts, targets)
    m12a = drifted[1].metrics["M12a"]
    assert m12a is not None
    _LOG.info("first_diff: %s", m12a["first_diff"])
    assert m12a["identical"] is False
    assert m12a["first_diff"] == _PROSE.index("early") + 4
    assert m12a["violations"] == 1


def test_m12b_pairs_stay_within_one_case(monkeypatch: pytest.MonkeyPatch) -> None:
    """A run at seed 1 pairs with the same case's seed 0, never with another case's run.

    Catches: neighbours paired by seed alone, which scores one document's summary
    against another's, or an M12a re-run taken for the summary a reader was shown.
    """
    monkeypatch.setattr(run, "snapshot_now", _empty_snapshot)
    own = cases.Case("one", SUMMARY_TYPE_BRIEF, "auto")
    specs = [
        run.RunSpec(cases.Case("two", SUMMARY_TYPE_BRIEF, "auto"), 0),
        run.RunSpec(own, 1),
        run.RunSpec(dataclasses.replace(own, m12a=True), 0),
        run.RunSpec(own, 1),
        run.RunSpec(own, 2),
    ]
    texts = {"one": _SINGLE_TEXT, "two": _SINGLE_TEXT}
    targets = {spec.case.id: metrics.Target("en", None) for spec in specs}
    runs = run.run_cases(_shell(_EvalLLM(), 4096), specs, texts, targets)
    scores = [case_run.metrics["M12b"] for case_run in runs]
    _LOG.info("scores: %s", scores)
    assert scores[:4] == [None] * 4
    assert scores[4] is not None
    assert scores[4]["seed_pair"] == [1, 2]


# --------------------------------------------------------------------------- #
# Stop
# --------------------------------------------------------------------------- #


class _Clock:
    """A clock that moves only when a test says so."""

    def __init__(self) -> None:
        self.now: float = 0.0

    def __call__(self) -> float:
        return self.now


class _StopEntry:
    """Stands in for ``summarize_structured``: polls in the prompt, then after each chunk.

    Every poll and every chunk costs 0.01 s. Once its cancel check turns true it
    takes ``lag`` seconds and ends the way the switches say; later requests complete.
    """

    def __init__(self, summarizer: Summarizer, clock: _Clock) -> None:
        self.capture: run.CapturingLlama = run.capture_calls(summarizer)
        self.clock: _Clock = clock
        self.lag: float = 0.1
        self.second_call: bool = False  # another call starts after the flag
        self.ignores_stop: bool = False  # returns a summary as if nobody had asked
        self.without_result: bool = False  # the cancel carries no record of the run
        self.degrades_after: bool = False
        self.crashes_after: bool = False
        self.stops: int = 0
        self.requests: list[tuple[str, str, int]] = []
        vars(summarizer)["summarize_structured"] = self

    def __call__(
        self,
        text: str,
        summary_type: str,
        *,
        should_cancel: Callable[[], bool],
        language: str,
        seed: int,
    ) -> model_manager.StructuredSummary:
        self.requests.append((summary_type, language, seed))
        if self.stops and self.crashes_after:
            msg = "no context left"
            raise RuntimeError(msg)
        probe = self.capture.probe
        assert probe is not None
        assert text
        assert not should_cancel()  # the pipeline's own check, before the call
        probe.call_started()
        for _ in range(10):
            self.clock.now += 0.01
            if should_cancel():
                return self._stopped(probe)
        for _ in range(20):
            self.clock.now += 0.01
            probe.chunk_received()
            if should_cancel():
                return self._stopped(probe)
        return self._summary(degraded=bool(self.stops) and self.degrades_after)

    def _stopped(self, probe: run.StopProbe) -> model_manager.StructuredSummary:
        self.stops += 1
        self.clock.now += self.lag
        if self.second_call:
            probe.call_started()
        if self.ignores_stop:
            return self._summary(degraded=False)
        stats = model_manager.RunStats(1, 0, None, 700, None, 0, None, 0.5)
        partial = model_manager.CancelledRun("English", 1, 0, stats)
        raise model_manager.SummarizationCancelledError(None if self.without_result else partial)

    @staticmethod
    def _summary(*, degraded: bool) -> model_manager.StructuredSummary:
        return model_manager.StructuredSummary(
            SUMMARY_TYPE_DETAILED,
            _PROSE,
            [] if degraded else [model_manager.SummaryPoint(_PROSE)],
            None,
            _PROSE,
            parts_total=1,
            parts_failed=1 if degraded else 0,
            cut_short=False,
            degraded_reason="parse" if degraded else None,
        )


class _AbortingPackage(FakeLlamaPackage):
    """A ``llama_cpp`` that keeps the abort callback installed on it, to be polled."""

    def __init__(self) -> None:
        self.callback: AbortCallback | None = None
        super().__init__()

    @override
    def _set_abort_callback(self, ctx: object, callback: AbortCallback, user_data: object) -> None:
        super()._set_abort_callback(ctx, callback, user_data)
        self.callback = callback

    def aborted(self) -> bool:
        """What llama.cpp reads between two steps of a decode."""
        fn = self.callback.fn if self.callback is not None else None
        return fn is not None and fn(None)


class _PollingLLM(_EvalLLM):
    """Reads its prompt in ten steps, each polling the abort callback, then streams 20 chunks."""

    def __init__(self, package: _AbortingPackage) -> None:
        super().__init__()
        self.package: _AbortingPackage = package
        self.ctx: object = object()

    @override
    def _stream(self, text: str, finish: str) -> Iterator[CreateChatCompletionStreamResponse]:
        for _ in range(10):
            if self.package.aborted():
                msg = "decode aborted"
                raise RuntimeError(msg)
        size = len(text) // 20 + 1
        for start in range(0, len(text), size):
            piece = text[start : start + size]
            yield {"choices": [{"delta": {"content": piece}, "finish_reason": None}]}
        yield {"choices": [{"delta": {}, "finish_reason": finish}]}


@pytest.fixture
def stop_entry(monkeypatch: pytest.MonkeyPatch) -> tuple[Summarizer, _StopEntry]:
    """A summarizer whose entry point is a ``_StopEntry`` on a fake clock."""
    monkeypatch.setattr(run, "snapshot_now", _empty_snapshot)
    summarizer = _shell(_EvalLLM(), 8192)
    return summarizer, _StopEntry(summarizer, _Clock())


def _stop_reasons(
    stop_entry: tuple[Summarizer, _StopEntry], leg: Literal["prompt", "generation"] = "prompt"
) -> list[str]:
    """One leg on the fake entry point; the conditions its verdict says it broke."""
    summarizer, entry = stop_entry
    measured, record = run.run_stop_leg(summarizer, _SINGLE_TEXT, leg=leg, clock=entry.clock)
    _LOG.info("%s: %s\n%s", leg, measured, record)
    assert record["m12c"]["passed"] == (record["m12c"]["reasons"] == [])
    assert record["m12c"]["violations"] == len(record["m12c"]["reasons"])
    return record["m12c"]["reasons"]


def test_stop_probe_fires_on_the_nth_prompt_poll(
    stop_entry: tuple[Summarizer, _StopEntry],
) -> None:
    """The flag is set on a counted poll, halfway through those a full run's prompt made.

    Catches: a flag set by a timer, which cannot say whether a token had been
    sampled, and polls counted before the call started (N would be 6).
    """
    summarizer, entry = stop_entry
    measured, record = run.run_stop_leg(summarizer, _SINGLE_TEXT, leg="prompt", clock=entry.clock)
    _LOG.info("%s\n%s", measured, record)
    assert record["prompt_polls"] == 10
    assert record["fire_on_poll"] == record["polls_at_flag"] == 5
    assert record["flag_at_s"] == pytest.approx(0.05)
    assert measured.latency_s == pytest.approx(0.1)
    assert (measured.fired, measured.tokens_at_flag, measured.calls_after_flag) == (True, 0, 0)
    assert record["stopped_stats"] is not None
    assert record["stopped_stats"]["calls"] == 1
    assert record["m12c"]["passed"] is True
    # The full run that counts the polls, the stopped one, and the same request again.
    assert entry.requests == [(SUMMARY_TYPE_DETAILED, "auto", 0)] * 3
    assert entry.stops == 1
    assert (record["after_points"], record["after_located"], record["errors"]) == (1, 0, [])
    assert entry.capture.probe is None


def test_stop_generation_leg_fires_after_eight_chunks(
    stop_entry: tuple[Summarizer, _StopEntry],
) -> None:
    """The generation leg sets its flag on the first poll after the eighth chunk.

    Catches: the flag set on a prompt poll, or one chunk late.
    """
    summarizer, entry = stop_entry
    measured, record = run.run_stop_leg(
        summarizer, _SINGLE_TEXT, leg="generation", clock=entry.clock
    )
    _LOG.info("%s\n%s", measured, record)
    assert measured.tokens_at_flag == run.STOP_GENERATION_TOKENS == 8
    assert record["polls_at_flag"] == 18
    assert record["prompt_polls"] is record["fire_on_poll"] is record["counting_stats"] is None
    assert record["m12c"]["passed"] is True
    assert entry.requests == [(SUMMARY_TYPE_BRIEF, "auto", 0)] * 2


def test_stop_prompt_leg_fails_when_prompt_processing_never_polls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without an abort callback the app first polls after a chunk, and the prompt leg says so.

    Runs the app's own request. Catches: the pipeline's check before a call
    counted as a prompt poll, or a Stop that hit generation passed as one that
    hit the prompt.
    """
    monkeypatch.setattr(run, "snapshot_now", _empty_snapshot)
    measured, record = run.run_stop_leg(_shell(_EvalLLM(), 8192), _SINGLE_TEXT, leg="prompt")
    _LOG.info("%s\n%s", measured, record)
    assert (record["prompt_polls"], record["fire_on_poll"]) == (0, 1)
    assert measured.tokens_at_flag >= 1
    assert "tokens-at-flag" in record["m12c"]["reasons"]


def test_stop_prompt_leg_passes_with_abort_polls(monkeypatch: pytest.MonkeyPatch) -> None:
    """With llama.cpp's abort callback the app's own request stops inside its prompt.

    Catches: a probe the callback never reaches, and one that turns false again
    after it fired, which makes the app report the aborted decode as an error;
    and the runner's own reading after a completion counted as the app's latency.
    """
    monkeypatch.setattr(run, "snapshot_now", _empty_snapshot)
    package = _AbortingPackage()
    fake = _PollingLLM(package)
    clock = _Clock()
    summarizer = _shell(fake, 8192, llama=package)
    capture = run.capture_calls(summarizer)

    def read_the_card() -> None:
        clock.now += 1.0

    capture.after_call = read_the_card
    measured, record = run.run_stop_leg(summarizer, _SINGLE_TEXT, leg="prompt", clock=clock)
    _LOG.info("%s\n%s", measured, record)
    assert (record["prompt_polls"], record["polls_at_flag"]) == (10, 5)
    assert measured.tokens_at_flag == 0
    assert record["m12c"]["reasons"] == []
    assert record["calls"] == fake.completions == 3
    assert record["stopped_stats"] is not None
    assert record["stopped_stats"]["calls"] == 1
    assert (record["after_points"], record["after_located"]) == (1, 1)
    assert capture.after_call is read_the_card


@pytest.mark.parametrize(("lag", "reasons"), [(0.22, []), (0.30, ["latency"])])
def test_stop_latency_runs_from_flag_to_raise(
    stop_entry: tuple[Summarizer, _StopEntry], lag: float, reasons: list[str]
) -> None:
    """The latency is the time from the flag to the entry point's return.

    Catches: a latency measured from the start of the leg or of the call. The
    flag comes 0.05 s in, which would push the first case over the bound.
    """
    stop_entry[1].lag = lag
    assert _stop_reasons(stop_entry) == reasons


def test_stop_counts_calls_started_after_flag(stop_entry: tuple[Summarizer, _StopEntry]) -> None:
    """A model call started after the flag fails the leg, however fast the stop was."""
    stop_entry[1].second_call = True
    assert _stop_reasons(stop_entry) == ["call-after-flag"]


def test_stop_without_cancelled_result_fails(stop_entry: tuple[Summarizer, _StopEntry]) -> None:
    """A cancel must be raised, and must carry the stopped run's record.

    Catches: any end of the request taken for a stop.
    """
    stop_entry[1].without_result = True
    assert _stop_reasons(stop_entry) == ["no-cancelled-result"]
    stop_entry[1].without_result, stop_entry[1].ignores_stop = False, True
    assert _stop_reasons(stop_entry) == ["not-cancelled", "no-cancelled-result"]


def test_stop_follow_up_run_must_not_degrade(stop_entry: tuple[Summarizer, _StopEntry]) -> None:
    """The same request after a Stop must give a whole summary again.

    Catches: the follow-up's outcome left out, so a Stop that breaks the model
    passes, or a follow-up's error that ends the run instead of failing the leg.
    """
    entry = stop_entry[1]
    entry.degrades_after = True
    assert _stop_reasons(stop_entry, "generation") == ["after-run-degraded", "after-run-failed"]
    entry.stops, entry.crashes_after = 0, True
    assert _stop_reasons(stop_entry, "generation") == ["after-run-failed"]


def test_stop_document_is_long_varied_and_deterministic() -> None:
    """The Stop input is long enough to stop inside, and no loop of one sentence.

    Catches: a short or repeated text, whose prompt is read before any stop
    lands, and a build that never ends on a counter that stays low.
    """
    text = run.build_stop_document(lambda given: len(given.split()))
    sentences = [part for part in re.split(r"(?<=\.)\s+", text) if part]
    words, unique = len(text.split()), len(set(sentences))
    _LOG.info("words %s, sentences %s, unique %s", words, len(sentences), unique)
    assert words >= run.STOP_DOC_MIN_TOKENS == 3000
    assert unique >= 0.95 * len(sentences)
    assert text == run.build_stop_document(lambda given: len(given.split()))
    assert language.detect_language(text) == "English"
    assert len(run.build_stop_document(lambda _given: 0)) > len(text)


# --------------------------------------------------------------------------- #
# The tier CLI
# --------------------------------------------------------------------------- #

_SENTENCES = {
    "zh": "村里的面包店每天清晨五点开门。",
    "de": "Die Fähre fährt jeden Morgen um sechs Uhr über den breiten Fluss. ",
    "en": "The river ferry leaves the wooden pier at six every morning. ",
    "fr": "Le bac quitte le ponton en bois chaque matin à six heures. ",
    "es": "El transbordador sale del muelle de madera cada mañana a las seis. ",
    "ru": "Паром каждое утро отходит от деревянной пристани в шесть часов. ",
    "ja": "村のパン屋は毎朝五時に店を開けます。",
}
_SMOKE_DOCS = ("zh-lit-s", "zh-mix-s", "de-lit-s", "en-lit-s", "zh-lit-m")


def _corpus(tmp_path: Path, ids: tuple[str, ...], long: tuple[str, ...] = ()) -> Path:
    """An eval dir with project-written documents and their manifest.

    zh texts are long enough to split at ``--n-ctx 4096``; a ``long`` document
    also splits at ``SPLIT_N_CTX``.
    """
    entries: list[dict[str, object]] = []
    for doc_id in ids:
        shape = cases.DOCUMENTS[doc_id]
        repeats = 200 if doc_id in long else (180 if shape.label == "zh" else 3)
        text = _SENTENCES[shape.label] * repeats
        script = shape.script or "Simplified"
        fields: dict[str, object] = {"script": script} if shape.label == "zh" else {}
        entries.append(_manifest_entry(tmp_path, doc_id, text, **fields))
    _ = _write_manifest(tmp_path, entries)
    return tmp_path


def _gguf(tmp_path: Path) -> Path:
    model = tmp_path / "model.gguf"
    _ = model.write_bytes(b"GGUF stand-in")
    return model


def _json_lines(path: Path) -> list[dict[str, object]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [cast("dict[str, object]", json.loads(line)) for line in lines]


def _results(eval_dir: Path) -> list[dict[str, object]]:
    files = sorted((eval_dir / "results").iterdir())
    assert len(files) == 1, files
    return _json_lines(files[0])


def _case_runs(lines: Sequence[Mapping[str, object]]) -> list[run.CaseRunLine]:
    return [cast("run.CaseRunLine", line) for line in lines if line["kind"] == "case_run"]


def _stops(lines: Sequence[Mapping[str, object]]) -> list[run.StopLine]:
    return [cast("run.StopLine", line) for line in lines if line["kind"] == "stop"]


def test_cli_smoke_tier_writes_a_complete_results_file(
    eval_llm: _EvalLLM, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    eval_dir = _corpus(tmp_path / "eval", _SMOKE_DOCS)
    argv = ["--eval-dir", str(eval_dir), "--tier", "smoke", "--model", str(_gguf(tmp_path))]
    code = run.main([*argv, "--n-ctx", "4096", "--seeds", "0"])
    out = capsys.readouterr().out
    _LOG.info("%s", out)
    assert code == 0

    files = sorted((eval_dir / "results").iterdir())
    _LOG.info("results files: %s", [f.name for f in files])
    assert len(files) == 1
    assert re.fullmatch(r"\d{8}T\d{6}Z-smoke-[0-9a-f]+\.jsonl", files[0].name)
    lines = _results(eval_dir)
    header = lines[0]
    assert header["kind"] == "header"
    assert set(run.HEADER_FIELDS) <= set(header), set(run.HEADER_FIELDS) - set(header)
    assert header["native"] == {
        "set": "source",
        "reason": "source",
        "version": "0.3.35",
        "lib_dir": str(Path("fake-site", "llama_cpp", "lib")),
        "gpu_device_count": 0,
        "gpu_offload": False,
    }
    assert len(_case_runs(lines)) == 17
    stops = _stops(lines)
    assert len(stops) == 1
    written = sum(1 for line in lines if line["kind"] == "call")
    assert written + stops[0]["calls"] == eval_llm.completions
    assert header["n_ctx"] == 4096
    assert header["tier"] == "smoke"

    for column in ("M1", "M2", "M3a", "M3b", "M4", "M5", "M6", "M7", "M12a"):
        assert column in out
    assert re.search(r"cases=17 case_runs=17 calls=[1-9]\d* scored_units=\d+", out)
    assert not (tmp_path / "DocSummarizer").exists()
    assert list((eval_dir / "appdata").rglob("*.log"))


def test_cli_refuses_zero_and_bad_selectors(
    eval_llm: _EvalLLM,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    eval_dir = _corpus(tmp_path / "eval", _SMOKE_DOCS)
    model = _gguf(tmp_path)
    base = ["--eval-dir", str(eval_dir), "--model", str(model), "--n-ctx", "4096"]

    def refused(argv: list[str]) -> str:
        code = run.main(argv)
        out = capsys.readouterr().out
        _LOG.info("%s -> %s: %s", argv[len(base) :], code, out.strip())
        assert code == 2
        return out

    assert "nope" in refused([*base, "--tier", "smoke", "--case", "nope"])

    with pytest.raises(SystemExit) as parse_error:
        _ = run.main([*base, "--tier", "nightly"])
    err = capsys.readouterr().err
    _LOG.info("--tier nightly -> %s: %s", parse_error.value.code, err.strip())
    assert parse_error.value.code == 2
    assert all(tier in err for tier in run.RUNNABLE_TIERS)

    empty = tmp_path / "empty"
    empty.mkdir()
    absent = ["--eval-dir", str(empty), "--model", str(model), "--tier", "smoke"]
    assert "absent" in refused(absent)

    doc = tmp_path / "f.txt"
    _ = doc.write_text(_SENTENCES["de"] * 3, encoding="utf-8")
    assert "--label" in refused([*base, "--tier", "smoke", "--doc", str(doc)])

    def no_tokens(_text: bytes, **_options: bool) -> list[int]:
        msg = "tokenizer unavailable"
        raise RuntimeError(msg)

    monkeypatch.setattr(eval_llm, "tokenize", no_tokens)
    assert "calls=0" in refused([*base, "--tier", "smoke", "--case", "de-lit-s"])

    def few_tokens(_text: bytes, **_options: bool) -> list[int]:
        return [0] * (run.STOP_DOC_MIN_TOKENS - 1)

    # Too short a Stop input is refused before the first case run, not after the last.
    monkeypatch.setattr(eval_llm, "tokenize", few_tokens)
    asked = eval_llm.completions
    assert "the Stop input is 2999 tokens" in refused([*base, "--tier", "smoke"])
    assert eval_llm.completions == asked


@pytest.mark.usefixtures("eval_llm")
def test_cli_case_and_doc_restrict_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = _gguf(tmp_path)

    def selected(
        name: str, tier: str, ids: tuple[str, ...], *extra: str
    ) -> list[dict[str, object]]:
        eval_dir = _corpus(tmp_path / name, ids)
        argv = ["--eval-dir", str(eval_dir), "--model", str(model), "--tier", tier, *extra]
        assert run.main([*argv, "--n-ctx", "4096", "--seeds", "0"]) == 0
        _ = capsys.readouterr()
        lines = _results(eval_dir)
        _LOG.info("%s: %s", extra, [line["case"] for line in _case_runs(lines)])
        return lines

    by_doc = _case_runs(selected("doc", "lang", cases.LANGUAGE_SET_IDS, "--case", "de-cred-s"))
    assert len(by_doc) == 6
    assert {line["case"] for line in by_doc} == {
        f"de-cred-s/{t}/auto{suffix}" for t in SUMMARY_TYPES for suffix in ("", "@split")
    }

    exact = ("--case", "de-cred-s/brief/auto")
    one = _case_runs(selected("one", "lang", cases.LANGUAGE_SET_IDS, *exact))
    assert [line["case"] for line in one] == ["de-cred-s/brief/auto"]
    twin = (*exact, "--case", "de-cred-s/brief/auto@split")
    both = _case_runs(selected("twin", "lang", cases.LANGUAGE_SET_IDS, *twin))
    assert [line["case"] for line in both] == [
        "de-cred-s/brief/auto",
        "de-cred-s/brief/auto@split",
    ]

    adhoc = tmp_path / "f.txt"
    _ = adhoc.write_text(_SENTENCES["de"] * 3, encoding="utf-8")
    sha = hashlib.sha256(adhoc.read_bytes()).hexdigest()
    lines = selected("adhoc", "smoke", _SMOKE_DOCS, "--doc", str(adhoc), "--label", "de")
    runs = _case_runs(lines)
    assert [line["case"] for line in runs] == [
        f"{sha[:12]}/{t}/auto" for t in (SUMMARY_TYPE_BRIEF, SUMMARY_TYPE_DETAILED)
    ]
    expected = hashlib.sha256(f"{sha[:12]}:{sha}\n".encode()).hexdigest()
    assert lines[0]["corpus_hash"] == expected
    documents = cast("dict[str, dict[str, object]]", lines[0]["documents"])
    assert documents[sha[:12]]["path"] == str(adhoc.resolve())


@pytest.mark.usefixtures("eval_llm")
def test_repeat_scopes_to_cold_auto_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Only the seed-0 ``auto`` runs that timing reads are repeated.

    Catches repeating the whole tier, so warm, explicit-language and M12a runs
    are paid for N times.
    """
    smoke = cases.TIERS["smoke"]
    runs = run.expand_runs(smoke, seeds=(0, 1), repeat=3)
    auto = [c for c in smoke if c.language == "auto" and not (c.m12a or c.stop)]
    seed0_auto = [r for r in runs if r.seed == 0 and r.case in auto]
    seed1 = [r for r in runs if r.seed == 1]
    explicit = [r for r in runs if r.case.language != "auto"]
    m12a = [r for r in runs if r.case.m12a]
    stops = [r for r in runs if r.case.stop]
    _LOG.info(
        "total %s: seed-0 auto %s, seed-1 auto %s, explicit %s, m12a %s, stop %s",
        len(runs),
        len(seed0_auto),
        len(seed1),
        len(explicit),
        len(m12a),
        len(stops),
    )
    assert len(runs) == 48
    assert (len(seed0_auto), len(seed1), len(explicit), len(m12a)) == (30, 10, 4, 3)
    assert runs[-4:] == [*stops, *m12a]
    assert all(r.seed == 0 and r.repetition == 0 for r in [*explicit, *stops, *m12a])
    for case in auto:
        own = [(r.seed, r.repetition) for r in runs if r.case == case]
        start = next(i for i, r in enumerate(runs) if r.case == case)
        assert own == [(0, 0), (0, 1), (0, 2), (1, 0)]
        assert [(r.seed, r.repetition) for r in runs[start : start + 4]] == own

    eval_dir = _corpus(tmp_path / "eval", _SMOKE_DOCS)
    argv = ["--eval-dir", str(eval_dir), "--model", str(_gguf(tmp_path)), "--tier", "smoke"]
    assert run.main([*argv, "--n-ctx", "4096", "--seeds", "0", "--repeat", "3"]) == 0
    out = capsys.readouterr().out
    lines = _results(eval_dir)
    _LOG.info("case_run lines: %s", len(_case_runs(lines)))
    assert len(_case_runs(lines)) == 37
    assert lines[0]["repeat"] == 3
    assert lines[0]["repeat_scope"] == run.REPEAT_SCOPE
    assert "cases=17 case_runs=37" in out

    with pytest.raises(SystemExit) as parse_error:
        _ = run.main([*argv, "--repeat", "0"])
    assert parse_error.value.code == 2


def _one_case_file(
    tmp_path: Path, name: str, capsys: pytest.CaptureFixture[str], *flags: str, code: int = 0
) -> tuple[Path, list[run.CaseRunLine]]:
    """One smoke case run into its own eval dir; the results file and its case runs."""
    eval_dir = _corpus(tmp_path / name, ("en-lit-s",))
    argv = ["--eval-dir", str(eval_dir), "--model", str(_gguf(tmp_path)), "--tier", "smoke"]
    got = run.main([*argv, "--case", _M11_CASE, "--seeds", "0", *flags])
    out = capsys.readouterr().out
    _LOG.info("%s %s -> %s\n%s", name, flags, got, out)
    assert got == code
    [path] = (eval_dir / "results").iterdir()
    return path, _case_runs(_results(eval_dir))


_M11_CASE = "en-lit-s/brief/auto"


def test_m11_reads_cold_repetitions_and_samples_vram(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """M11 times every cold repetition while the verdict reads repetition 0 alone.

    On a GPU plan each case run's card memory is the plan's free figure minus
    the lowest read after the load, after each completion and at the case's
    end. Catches M11 reading only repetition 0, the verdict pooling
    repetitions, and memory read only once, after the load.
    """
    _ = _app_load(monkeypatch, _machine(), _WarmingLLM())
    repeated, three = _one_case_file(tmp_path, "three", capsys, "--repeat", "3")
    single, one = _one_case_file(tmp_path, "one", capsys)
    assert [line["repetition"] for line in three] == [0, 1, 2]
    cold = metrics.cold_runs(three)
    _LOG.info("cold runs: %s", cold)
    assert [len(runs) for runs in cold.values()] == [3]
    assert all(line["metrics"]["M11"] is not None for line in three)
    assert {line["vram_used"] for line in three} == {None}  # a CPU plan

    code = run.main(["--compare", str(repeated), str(single)])
    out = capsys.readouterr().out
    _LOG.info("--compare -> %s\n%s", code, out)
    assert code == 0
    assert "verdict: B 1 case runs, C 1 case runs (repetition 0)" in out
    assert f"M11 {_M11_CASE} n_ctx {one[0]['n_ctx']}:" in out
    assert "n=3, C" in out
    assert "insufficient" in out

    fake = _WarmingLLM()
    _ = _app_load(monkeypatch, _machine(_CARD), fake)
    base = _CARD.vram_free - 1000
    # The plan's read, the after-load read, the first completion's; then 800 on.
    frees = iter((1000, 1000, 700))
    reads: list[int] = []

    def refresh(report: hardware.HardwareReport) -> hardware.HardwareReport:
        reads.append(base + next(frees, 800))
        card = dataclasses.replace(_CARD, vram_free=reads[-1])
        return dataclasses.replace(report, gpus=(card,))

    monkeypatch.setattr(hardware, "refresh", refresh)
    _, gpu = _one_case_file(tmp_path, "gpu", capsys, "--repeat", "2")
    used = [(line["vram_used"], (line["metrics"]["M11"] or {}).get("vram_used")) for line in gpu]
    _LOG.info("vram used (line, M11): %s; reads %s, completions %s", used, reads, fake.completions)
    assert used == [(300, 300), (200, 200)]
    # Before the plan, after the load, after every completion, at each case run's end.
    assert len(reads) == 2 + fake.completions + len(gpu)


@pytest.mark.parametrize(
    ("tier", "doc", "seeds"),
    [("smoke", "en-lit-s", [0, 1]), ("lang", "fr-lit-s", [0]), ("full", "en-lit-s", [0, 1, 2])],
)
@pytest.mark.usefixtures("eval_llm")
def test_cli_without_seeds_runs_the_tiers_own(
    tmp_path: Path, tier: str, doc: str, seeds: list[int]
) -> None:
    """A tier run without ``--seeds`` takes its tier's seeds, and the header stores them.

    Catches: one default for every tier, and a header that stores the option as
    given, which ``--compare`` would then match against any other default run.
    """
    eval_dir = _corpus(tmp_path / "eval", (doc,))
    argv = ["--eval-dir", str(eval_dir), "--model", str(_gguf(tmp_path)), "--tier", tier]
    assert run.main([*argv, "--case", f"{doc}/brief/auto", "--n-ctx", "4096"]) == 0
    lines = _results(eval_dir)
    ran = [line["seed"] for line in _case_runs(lines)]
    _LOG.info("%s: header seeds %s, case runs at %s", tier, lines[0]["seeds"], ran)
    assert lines[0]["seeds"] == seeds
    assert ran == seeds


@pytest.mark.usefixtures("eval_llm")
def test_cli_seeds_run_each_seed_at_its_own_seed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--seeds 0,1`` runs every ``auto`` case at both seeds, each call at its run's seed.

    Catches: the tier refusing any seed list other than ``0``, or a later seed's
    run sampling at seed 0.
    """
    eval_dir = _corpus(tmp_path / "eval", _SMOKE_DOCS)
    argv = ["--eval-dir", str(eval_dir), "--model", str(_gguf(tmp_path)), "--tier", "smoke"]
    selection = ["--case", "en-lit-s/brief/auto", "--case", "de-lit-s/detailed/auto"]
    code = run.main([*argv, *selection, "--n-ctx", "4096", "--seeds", "0,1"])
    out = capsys.readouterr().out
    _LOG.info("%s", out)
    assert code == 0

    lines = _results(eval_dir)
    runs = [(line["case"], line["seed"]) for line in _case_runs(lines)]
    sent = {
        (line["case"], line["seed"], cast("dict[str, object]", line["kwargs"]).get("seed"))
        for line in lines
        if line["kind"] == "call"
    }
    _LOG.info("case runs: %s; (case, run seed, call seed): %s", runs, sorted(sent))
    assert lines[0]["seeds"] == [0, 1]
    assert runs == [
        ("de-lit-s/detailed/auto", 0),
        ("de-lit-s/detailed/auto", 1),
        ("en-lit-s/brief/auto", 0),
        ("en-lit-s/brief/auto", 1),
    ]
    assert {(case, seed) for case, seed, _ in sent} == set(runs)
    assert all(run_seed == call_seed for _, run_seed, call_seed in sent)


_SHOWN, _REGENERATED = _REWORDED
# The regenerated text with one word changed far past its opening.
_NEAR_COPY = _REGENERATED.replace("spring vote", "autumn vote")


def _seeded_respond(texts: Mapping[int, str]) -> _Respond:
    """Answers each completion with its seed's text: the lead of a JSON step, else the prose."""

    def respond(messages: Sequence[Mapping[str, str]], kwargs: Mapping[str, object]) -> str:
        text = texts[cast("int", kwargs["seed"])]
        if "response_format" not in kwargs:
            return text
        parsed = cast("dict[str, object]", json.loads(_default_respond(messages, kwargs)))
        return json.dumps({**parsed, "lead": text})

    return respond


def _m12b_of(line: run.CaseRunLine) -> run.M12bScore:
    score = line["metrics"]["M12b"]
    assert score is not None, (line["case"], line["seed"])
    return score


def _regenerate_run(tmp_path: Path, *flags: str) -> tuple[int, Path]:
    """The smoke tier on the one English document; its exit code and eval dir."""
    eval_dir = _corpus(tmp_path / "eval", ("en-lit-s",))
    argv = ["--eval-dir", str(eval_dir), "--model", str(_gguf(tmp_path)), "--tier", "smoke"]
    return run.main([*argv, "--n-ctx", "4096", *flags]), eval_dir


def test_m12b_pairs_follow_consecutive_seeds(
    eval_llm: _EvalLLM, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each later seed is scored against the seed before it, on its own line and in print.

    Catches: every seed compared with seed 0, which passes a second Regenerate
    that only repeats the first.
    """
    eval_llm.respond = _seeded_respond({0: _SHOWN, 1: _REGENERATED, 2: _NEAR_COPY})
    brief, detailed = "en-lit-s/brief/auto", "en-lit-s/detailed/auto"
    selection = ["--case", brief, "--case", detailed, "--seeds", "0,1,2"]
    code, eval_dir = _regenerate_run(tmp_path, *selection)
    out = capsys.readouterr().out
    _LOG.info("%s", out)
    assert code == 0

    lines = {(line["case"], line["seed"]): line for line in _case_runs(_results(eval_dir))}
    assert set(lines) == {(case, seed) for case in (brief, detailed) for seed in (0, 1, 2)}
    for case in (brief, detailed):
        assert lines[case, 0]["metrics"]["M12b"] is None
        first, second = _m12b_of(lines[case, 1]), _m12b_of(lines[case, 2])
        _LOG.info("%s: %s, %s", case, first, second)
        assert (first["seed_pair"], second["seed_pair"]) == ([0, 1], [1, 2])
        assert (first["head_identical"], first["verdict"], first["violations"]) == (
            False,
            "accept",
            0,
        )
        assert (second["head_identical"], second["verdict"], second["violations"]) == (
            True,
            "reject",
            1,
        )
        assert first["ratio"] < metrics.M12B_MAX_RATIO < second["ratio"]
        assert second["first_diff"] == _REGENERATED.index("spring vote")
        kind = case.split("/")[1]
        for score, head in ((first, "no"), (second, "yes")):
            before, seed = score["seed_pair"]
            line = (
                f"M12b {case}: {kind} seeds {before}->{seed} (seed {before} rep 0) "
                f"ratio={score['ratio']:.3f} head_identical={head} {score['verdict']}"
            )
            assert out.count(line) == 1
    assert "m12b pairs=4" in out


def test_seeds_of_a_case_run_consecutively(
    eval_llm: _EvalLLM, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """All seeds of a case run before the next case; seed 1 pairs with seed 0's last repetition.

    The first repetition's text is a near copy of seed 1's, the second's is not,
    so the pair's verdict says which one was read. Catches: pairing with
    repetition 0, a summary no longer on screen, two repetitions of one seed
    paired, and a rescore that rebuilds other pairs than the run made.
    """
    answers = {0: [_NEAR_COPY, _SHOWN], 1: [_REGENERATED], 2: [_SHOWN]}
    asked: list[int] = []

    def respond(_messages: Sequence[Mapping[str, str]], kwargs: Mapping[str, object]) -> str:
        seed = cast("int", kwargs["seed"])
        asked.append(seed)
        texts = answers[seed]
        return texts[(asked.count(seed) - 1) % len(texts)]

    eval_llm.respond = respond
    eval_dir = _corpus(tmp_path / "eval", ("de-lit-s", "en-lit-s"))
    argv = ["--case", "de-lit-s/brief/auto", "--case", "en-lit-s/brief/auto"]
    source = _source(eval_dir, _gguf(tmp_path), *argv, "--seeds", "0,1,2", "--repeat", "2")
    lines = run.read_results(source).case_runs
    order = [(line["case"], line["seed"], line["repetition"]) for line in lines]
    _LOG.info("order: %s; seeds asked: %s", order, asked)
    assert asked == [0, 0, 1, 2] * 2
    assert order == [
        (f"{doc}/brief/auto", seed, repetition)
        for doc in ("de-lit-s", "en-lit-s")
        for seed, repetition in ((0, 0), (0, 1), (1, 0), (2, 0))
    ]

    _ = capsys.readouterr()
    code, _out = _rescore(eval_dir, source, capsys)
    assert code == 0
    for made in (lines, run.read_results(_rescored(eval_dir)).case_runs):
        scores = [line["metrics"]["M12b"] for line in made]
        _LOG.info("scores: %s", scores)
        for first, repeated, regenerated, again in (scores[:4], scores[4:]):
            assert first is None
            assert repeated is None
            assert regenerated is not None
            assert (regenerated["seed_pair"], regenerated["repetition"]) == ([0, 1], 1)
            assert regenerated["verdict"] == "accept"
            assert again is not None
            assert (again["seed_pair"], again["repetition"]) == ([1, 2], 0)


@pytest.mark.parametrize(
    ("flags", "code"),
    [
        (("--case", "en-lit-s/brief/auto", "--seeds", "0,1"), 2),
        (("--case", "en-lit-s/brief/auto", "--seeds", "0,2"), 0),
        (("--case", "stop-prompt"), 0),
    ],
)
def test_m12b_zero_pairs_exits_2(
    eval_llm: _EvalLLM,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    flags: tuple[str, ...],
    code: int,
) -> None:
    """A run asked for a Regenerate that scored none fails; one that asked for none does not.

    Catches: a run whose every later seed failed reported as a clean measurement,
    and a run of the Stop case alone failed for a pair it can never hold.
    """

    def respond(_messages: Sequence[Mapping[str, str]], kwargs: Mapping[str, object]) -> str:
        if kwargs["seed"] == 1:
            msg = "no answer at this seed"
            raise RuntimeError(msg)
        return _SHOWN

    eval_llm.respond = respond
    got, eval_dir = _regenerate_run(tmp_path, *flags)
    out = capsys.readouterr().out
    lines = _case_runs(_results(eval_dir))
    _LOG.info("exit %s, errors %s\n%s", got, [line["error"] for line in lines], out)
    assert got == code
    assert len(lines) == (0 if "stop-prompt" in flags else 2)
    assert all(line["metrics"]["M12b"] is None for line in lines)
    assert ("m12b pairs=0" in out) == (code == 2)


def test_lang_tier_runs_the_split_pass(
    eval_llm: _EvalLLM, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    eval_dir = _corpus(tmp_path / "eval", cases.LANGUAGE_SET_IDS, long=("de-cred-s",))
    argv = ["--eval-dir", str(eval_dir), "--model", str(_gguf(tmp_path)), "--tier", "lang"]
    selection = ["--case", "de-cred-s", "--case", "fr-lit-s"]
    assert run.main([*argv, *selection, "--n-ctx", "8192"]) == 0
    out = capsys.readouterr().out
    _LOG.info("%s", out)
    _LOG.info("builds: %s", eval_llm.built)
    assert eval_llm.built == [8192, cases.SPLIT_N_CTX]

    lines = _results(eval_dir)
    header = lines[0]
    assert header["split_n_ctx"] == cases.SPLIT_N_CTX
    split_runs = [line for line in _case_runs(lines) if line["case"].endswith("@split")]
    assert len(split_runs) == 6
    assert {line["n_ctx"] for line in split_runs} == {cases.SPLIT_N_CTX}
    expected = [f"fr-lit-s/{t}/auto@split" for t in SUMMARY_TYPES]
    assert header["not_split"] == expected
    for case_id in expected:
        assert f"not split: {case_id}" in out
    assert all(line["parts"] > 1 for line in split_runs if line["case"].startswith("de-cred-s"))


def _machine_snapshots(state: _Machine) -> Iterator[run.ContentionSnapshot]:
    """Endless snapshots of a machine whose count between any two reads as ``state``."""
    for n in itertools.count():
        busy = {7: ("tallow-server", 5.0 * n)} if state == "contended" else {}
        yield run.ContentionSnapshot(busy, 0, None, "unknown" if state == "unknown" else "n/a")


@pytest.mark.parametrize("state", ["clear", "contended", "unknown"])
def test_smoke_tier_has_one_stop_case_before_m12a(
    eval_llm: _EvalLLM,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    state: _Machine,
) -> None:
    """One Stop runs after the tier's other cases and before the re-runs, and is written once.

    Catches: a Stop placed last, so no re-run proves that seed 0 still
    reproduces after it; and a verdict under load that reads like any other.
    """
    smoke = cases.TIERS["smoke"]
    at = [i for i, case in enumerate(smoke) if case.stop]
    assert len(at) == 1
    assert all(case.m12a for case in smoke[at[0] + 1 :])
    assert not any(case.m12a for case in smoke[: at[0]])

    snapshots = _machine_snapshots(state)
    monkeypatch.setattr(run, "snapshot_now", lambda: next(snapshots))
    eval_dir = _corpus(tmp_path / "eval", ("zh-lit-s",))
    selection = ["--case", "stop-prompt", "--case", "zh-lit-s", "--seeds", "0", "--repeat", "2"]
    argv = ["--eval-dir", str(eval_dir), "--model", str(_gguf(tmp_path)), "--tier", "smoke"]
    assert run.main([*argv, *selection]) == 0
    out = capsys.readouterr().out
    _LOG.info("%s", out)

    lines = _results(eval_dir)
    order = [str(line["case"]) for line in lines if line["kind"] in ("case_run", "stop")]
    reruns = [case for case in order if case.endswith("#m12a")]
    assert len(reruns) == 2
    assert order[-3:] == ["stop-prompt", *reruns]
    assert order.count("stop-prompt") == 1

    [stop] = run.read_results(next((eval_dir / "results").iterdir())).stops
    tokenizer = eval_llm.tokenize
    text = run.build_stop_document(lambda given: len(tokenizer(given.encode())))
    assert stop["seed"] == 0
    assert stop["sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert stop["document_tokens"] == len(tokenizer(text.encode())) >= run.STOP_DOC_MIN_TOKENS
    assert stop["measurement"]["leg"] == "prompt"
    # This model never polls while it reads, so its Stop lands in generation.
    assert "tokens-at-flag" in stop["m12c"]["reasons"]
    assert stop["m12c"]["machine"] == state
    shown = rf"^M12c stop-prompt: leg=prompt .* verdict=FAIL machine={state} "
    assert re.search(shown, out, re.MULTILINE)


def _full_corpus(eval_dir: Path, *, drop: str | None = None) -> Path:
    """Two project-written sentences per document the full tier reads; ``drop`` left out."""
    entries: list[dict[str, object]] = []
    for doc_id, shape in cases.DOCUMENTS.items():
        if doc_id == drop:
            continue
        fields: dict[str, object] = (
            {"script": shape.script or "Simplified"} if shape.label == "zh" else {}
        )
        entries.append(_manifest_entry(eval_dir, doc_id, _SENTENCES[shape.label] * 2, **fields))
    _ = _write_manifest(eval_dir, entries)
    return eval_dir


def test_tier_full_runs_smoke_lang_and_the_document_matrix(
    eval_llm: _EvalLLM, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The full tier runs smoke, lang and every corpus document in all three types, each once.

    Catches a full tier missing a type or re-running shared cases.
    """
    eval_dir = _full_corpus(tmp_path / "eval")
    argv = ["--eval-dir", str(eval_dir), "--tier", "full", "--model", str(_gguf(tmp_path))]
    assert run.main([*argv, "--n-ctx", "8192"]) == 0
    out = capsys.readouterr().out
    _LOG.info("%s", out)

    lines = _results(eval_dir)
    keys = [(line["case"], line["n_ctx"], line["seed"]) for line in _case_runs(lines)]
    assert len(keys) == len(set(keys))
    ids = {case_id for case_id, _, _ in keys}
    assert [line["case"] for line in _stops(lines)] == ["stop-prompt"]
    ids.add("stop-prompt")
    assert {case.id for case in (*cases.TIERS["smoke"], *cases.TIERS["lang"])} <= ids
    matrix = {cases.Case(doc, t, "auto").id for doc in cases.CORPUS_IDS for t in SUMMARY_TYPES}
    assert len(matrix) == 33
    assert matrix <= ids
    assert f"planned case_runs={len(keys)} stops=1" in out
    # One main build and one split build: the re-runs share their first runs' build.
    assert eval_llm.built == [8192, cases.SPLIT_N_CTX]


def test_tier_full_refuses_a_missing_manifest_entry(
    eval_llm: _EvalLLM, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A full-tier document without a manifest entry is refused by id before any build."""
    eval_dir = _full_corpus(tmp_path / "eval", drop="en-tech-l")
    argv = ["--eval-dir", str(eval_dir), "--tier", "full", "--model", str(_gguf(tmp_path))]
    code = run.main(argv)
    out = capsys.readouterr().out
    _LOG.info("%s -> %s", out.strip(), code)
    assert code == 2
    assert "en-tech-l" in out
    assert "planned" not in out
    assert eval_llm.built == []


def _cut_first_map() -> _Respond:
    """A finish rule ending the first map call ``length`` and every other call ``stop``."""
    maps = 0

    def finish(messages: Sequence[Mapping[str, str]], kwargs: Mapping[str, object]) -> str:
        nonlocal maps
        if "response_format" in kwargs and _POOL_MARKER not in messages[-1]["content"]:
            maps += 1
            return "length" if maps == 1 else "stop"
        return "stop"

    return finish


def test_tier_full_prints_truncation_per_step(
    eval_llm: _EvalLLM, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Calls and cut calls print in all and per (step, type); an unreached row says so.

    Catches a total read from the calls' finish_reason text instead of each
    request's run_stats.truncated_calls, and a silent zero row.
    """
    eval_llm.finish = _cut_first_map()
    eval_dir = _corpus(tmp_path / "eval", ("zh-lit-m",))
    argv = ["--eval-dir", str(eval_dir), "--model", str(_gguf(tmp_path)), "--tier", "full"]
    selection = ["--case", "zh-lit-m/detailed/auto", "--seeds", "0"]
    assert run.main([*argv, *selection, "--n-ctx", "4096"]) == 0
    out = capsys.readouterr().out
    _LOG.info("%s", out)
    [source] = (eval_dir / "results").iterdir()
    [line] = _case_runs(_json_lines(source))
    assert line["parts"] > 1
    assert f"truncation: calls={line['calls']} truncated=1" in out
    assert re.search(r"^truncation JM detailed: calls=[2-9]\d* truncated=1$", out, re.MULTILINE)
    assert "truncation CG structured: not exercised" in out

    # The total is the request's own count: a stored count the calls do not show still prints.
    tampered = tmp_path / "tampered.jsonl"
    stored = _json_lines(source)
    for record in stored:
        if record["kind"] == "case_run":
            cast("dict[str, object]", record["run_stats"])["truncated_calls"] = 2
    _ = tampered.write_text("".join(json.dumps(r) + "\n" for r in stored), encoding="utf-8")
    code, rescored = _rescore(eval_dir, tampered, capsys)
    assert code == 0
    assert f"truncation: calls={line['calls']} truncated=2" in rescored
    assert re.search(r"^truncation JM detailed: calls=\d+ truncated=1$", rescored, re.MULTILINE)


_PART_WEEKS = 170  # three parts at --n-ctx 4096
_PART_SENTENCE = "In week {} the school garden grew beans, carrots and tall yellow sunflowers. "


def _parts_respond() -> _Respond:
    """Map calls answer one point tagged with their part; part 1's answer is unusable.

    Consolidation keeps the pool's two points, from parts 0 and 2.
    """
    maps = 0

    def respond(messages: Sequence[Mapping[str, str]], kwargs: Mapping[str, object]) -> str:
        nonlocal maps
        if "response_format" not in kwargs:
            return _PROSE
        if _POOL_MARKER in messages[-1]["content"]:
            lead = "A school garden grows vegetables and flowers every week."
            return json.dumps({"lead": lead, "select": [0, 1]})
        part = maps
        maps += 1
        if part == 1:
            return "not json"
        doc = _document_of(messages)
        first = provenance.split_sentences(doc)[0]
        point = {"text": f"Part {part} tells of the garden.", "quote": doc[first[0] : first[1]]}
        return json.dumps({"lead": "A garden grows.", "points": [point]})

    return respond


def test_pipeline_record_prints_part_indices(
    eval_llm: _EvalLLM, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A multi-part run prints k, the logged pool, cited share and each chosen point's part.

    Catches part indices taken from point order (prints ``0, 1``) and a pool
    recomputed by the runner.
    """
    eval_llm.respond = _parts_respond()
    eval_dir = tmp_path / "eval"
    text = "".join(_PART_SENTENCE.format(i) for i in range(_PART_WEEKS))
    _ = _write_manifest(eval_dir, [_manifest_entry(eval_dir, "en-tech-m", text)])
    argv = ["--eval-dir", str(eval_dir), "--model", str(_gguf(tmp_path)), "--tier", "full"]
    selection = ["--case", "en-tech-m/detailed/auto", "--seeds", "0"]
    assert run.main([*argv, *selection, "--n-ctx", "4096"]) == 0
    out = capsys.readouterr().out
    _LOG.info("%s", out)
    [source] = (eval_dir / "results").iterdir()
    [line] = _case_runs(_json_lines(source))
    pipeline = line["pipeline"]
    assert pipeline is not None
    assert pipeline["parts"] == "3"
    printed = re.findall(r"^parts en-tech-m/detailed/auto .*$", out, re.MULTILINE)
    _LOG.info("printed: %s", printed)
    wall = cast("float", cast("dict[str, object]", line["run_stats"])["wall_seconds"])
    expected = (
        "parts en-tech-m/detailed/auto seed 0 rep 0: k=3 parts_failed=1 "
        f"pool={pipeline['pool']} cited=2/2 part_indices=0, 2 degraded=none wall={wall:.2f} s"
    )
    assert printed == [expected]

    code, rescored = _rescore(eval_dir, source, capsys)
    assert code == 0
    assert re.findall(r"^parts en-tech-m/detailed/auto .*$", rescored, re.MULTILINE) == printed


def _unlogged(_message: str) -> None:
    """``log_info`` that logs nothing."""


@pytest.mark.usefixtures("eval_llm")
def test_a_missing_pipeline_record_is_the_case_runs_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A case run whose pipeline logs no summary line records that as its error, never a blank."""
    monkeypatch.setattr(model_manager, "log_info", _unlogged)
    path, [line] = _one_case_file(tmp_path, "unlogged", capsys, code=1)
    _LOG.info("%s: %s", path.name, line["error"])
    assert line["pipeline"] is None
    assert line["error"] == "pipeline record: 0 lines, expected 1"


def test_read_results_refuses_a_line_that_is_not_an_object(tmp_path: Path) -> None:
    """A results line that is not a JSON object is refused with its line number.

    Catches a reader that skips the line, which would change the reported figures.
    """
    path = tmp_path / "results.jsonl"
    header = json.dumps({"kind": "header"})
    call = json.dumps({"kind": "call"})
    _ = path.write_text(f"{header}\n\n{call}\n[1, 2]\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"line 4 is not a JSON object"):
        _ = run.read_results(path)


# --------------------------------------------------------------------------- #
# Rescore by replay
# --------------------------------------------------------------------------- #


def _source(eval_dir: Path, model: Path, *extra: str) -> Path:
    """Run the smoke tier at seed 0 and ``--n-ctx 4096`` and return its results file."""
    argv = ["--eval-dir", str(eval_dir), "--model", str(model), "--tier", "smoke"]
    assert run.main([*argv, "--n-ctx", "4096", "--seeds", "0", *extra]) == 0
    files = sorted((eval_dir / "results").glob("*.jsonl"))
    assert len(files) == 1, files
    return files[0]


def _rescored(eval_dir: Path) -> Path:
    files = sorted((eval_dir / "results").glob("*-rescore.jsonl"))
    assert len(files) == 1, files
    return files[0]


def _rescore(eval_dir: Path, source: Path, capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    code = run.main(["--eval-dir", str(eval_dir), "--rescore", str(source)])
    out = capsys.readouterr().out
    _LOG.info("%s", out)
    return code, out


@pytest.mark.usefixtures("eval_llm")
def test_rescore_reproduces_every_metric(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Replaying a file through the tree that wrote it reproduces every metric and result.

    Catches a rescore that scores differently from the run: a lost call, another
    ``n_ctx`` or parts count, or M12a compared with the wrong run.
    """
    eval_dir = _corpus(tmp_path / "eval", _SMOKE_DOCS)
    source = _source(eval_dir, _gguf(tmp_path))
    _ = capsys.readouterr()
    code, out = _rescore(eval_dir, source, capsys)
    assert code == 0

    before = run.read_results(source)
    after = run.read_results(_rescored(eval_dir))
    assert len(after.case_runs) == len(before.case_runs) == 17
    assert any(line["parts"] > 1 for line in before.case_runs)
    assert any(line["metrics"]["M12a"] for line in before.case_runs)
    for old, new in zip(before.case_runs, after.case_runs, strict=True):
        assert new["case"] == old["case"]
        assert new["metrics"] == old["metrics"], old["case"]
        assert new["result"] == old["result"], old["case"]
        assert new["run_stats"] == old["run_stats"]
        assert new["repetition"] == old["repetition"]
    assert after.calls == before.calls

    header = after.header
    for name in run.HEADER_FIELDS:
        assert header[name] == before.header[name], name
    git = run.git_state(_REPO)
    scored_by = cast("dict[str, object]", header["scored_by"])
    assert set(scored_by) == {"commit", "dirty", "gated_hash"}
    assert scored_by["commit"] == git.commit
    assert header["rescored_from"] == str(source)
    assert header["arms"] == list(run.RESCORE_ARMS)
    assert f"replayed case_runs=17 calls={len(before.calls)}" in out


def test_rescore_recomputes_m12b(
    eval_llm: _EvalLLM, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A rescore scores the stored answers again: an edited answer changes the verdict.

    Catches: a rescore that copies the stored M12b, which would keep an old
    rule's verdict in every file scored before a rule change.
    """
    eval_llm.respond = _seeded_respond({0: _SHOWN, 1: _REGENERATED})
    selection = ["--case", "en-lit-s/brief/auto", "--seeds", "0,1"]
    eval_dir = _corpus(tmp_path / "eval", ("en-lit-s",))
    source = _source(eval_dir, _gguf(tmp_path), *selection)
    stored = _m12b_of(run.read_results(source).case_runs[1])
    records = _json_lines(source)
    copied = [r for r in records if r["kind"] == "call" and r["seed"] == 1]
    assert len(copied) == 1
    copied[0]["content"] = _SHOWN
    edited = tmp_path / "edited.jsonl"
    _ = edited.write_text("".join(f"{json.dumps(r)}\n" for r in records), encoding="utf-8")
    _ = capsys.readouterr()

    scores: list[run.M12bScore] = []
    for path in (source, edited):
        code, _out = _rescore(eval_dir, path, capsys)
        assert code == 0
        rescored = _rescored(eval_dir)
        scores.append(_m12b_of(run.read_results(rescored).case_runs[1]))
        rescored.unlink()
    _LOG.info("stored %s, rescored %s, edited %s", stored, *scores)
    assert stored["verdict"] == "accept"
    assert scores[0] == stored
    assert scores[1] == {
        "seed_pair": [0, 1],
        "repetition": 0,
        "ratio": 1.0,
        "head_identical": True,
        "first_diff": None,
        "verdict": "reject",
        "violations": 1,
    }


@pytest.mark.usefixtures("eval_llm")
@pytest.mark.parametrize(("latency", "reasons"), [(0.30, ["latency"]), (0.20, [])])
def test_rescore_reapplies_the_stop_bound(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], latency: float, reasons: list[str]
) -> None:
    """A rescore judges the stored latency again, whatever verdict the file carries.

    Catches: a rescore that copies the stored verdict, one that loses the Stop
    line, and one that refuses a file of the Stop case alone.
    """
    eval_dir = _corpus(tmp_path / "eval", ("en-lit-s",))
    source = _source(eval_dir, _gguf(tmp_path), "--case", "stop-prompt")
    header, *lines = _json_lines(source)
    [stop] = _stops(lines)
    measured: run.StopFields = {
        "leg": "prompt",
        "fired": True,
        "cancelled": True,
        "has_cancelled_result": True,
        "latency_s": latency,
        "tokens_at_flag": 0,
        "calls_after_flag": 0,
        "after_degraded": False,
        "after_parts_failed": 0,
    }
    opposite: run.M12cScore = {
        "passed": bool(reasons),
        "reasons": [] if reasons else ["latency"],
        "violations": 0 if reasons else 1,
        "bound_s": 9.0,
        "machine": "contended",
    }
    with source.open("w", encoding="utf-8") as fh:
        run.write_line(fh, header)
        run.write_line(fh, {**stop, "measurement": measured, "m12c": opposite})
    _ = capsys.readouterr()

    code, out = _rescore(eval_dir, source, capsys)
    assert code == 0
    [again] = run.read_results(_rescored(eval_dir)).stops
    assert again["m12c"] == {
        "passed": not reasons,
        "reasons": reasons,
        "violations": len(reasons),
        "bound_s": metrics.STOP_MODEL_SIDE_BOUND_S,
        "machine": "contended",
    }
    assert {**again, "m12c": None} == {**stop, "measurement": measured, "m12c": None}
    assert f"verdict={'FAIL' if reasons else 'PASS'} machine=contended" in out


_PART_KEYS = ("parts_total", "parts_failed", "cut_short", "degraded_reason")


@pytest.mark.usefixtures("eval_llm")
def test_results_written_before_the_part_counts_still_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A results file whose result lines lack the part counts still rescores and compares.

    Catches a reader that requires the four keys, which would refuse every
    baseline written before the summary carried them.
    """
    eval_dir = _corpus(tmp_path / "eval", _SMOKE_DOCS)
    source = _source(eval_dir, _gguf(tmp_path))
    records = _json_lines(source)
    stripped = 0
    for record in records:
        result = record.get("result")
        if isinstance(result, dict):
            fields = cast("dict[str, object]", result)
            assert set(_PART_KEYS) <= set(fields)
            for key in _PART_KEYS:
                del fields[key]
            stripped += 1
    old = tmp_path / "old.jsonl"
    _ = old.write_text("".join(f"{json.dumps(r)}\n" for r in records), encoding="utf-8")
    _LOG.info("result lines written without the part counts: %s", stripped)
    assert stripped
    _ = capsys.readouterr()

    code, out = _rescore(eval_dir, old, capsys)
    assert code == 0, out
    code, out = _compared(eval_dir, old, source, capsys)
    assert code == 0, out


_ARMS_SENTENCES = (
    "The village bakery opens at five every morning.",
    "The baker heats the old stone oven long before dawn.",
)
_ARMS_LONG = (
    "On the first warm day of spring the children of the school garden planted long rows "
    "of beans, carrots, onions and tall yellow sunflowers beside the old stone wall."
)
_ARMS_UNRELATED = "The ferry leaves the wooden pier at noon."
_ARMS_DOC = " ".join((*_ARMS_SENTENCES, _ARMS_LONG, _ARMS_UNRELATED))
_ARMS_DROPPED = " ".join(_ARMS_LONG.split()[::2])  # every second word dropped
_ARMS_POINTS = (
    ("The bakery opens at five.", _ARMS_SENTENCES[0]),
    ("The oven is heated before dawn.", _ARMS_SENTENCES[1]),
    ("Children planted a spring garden by the wall.", _ARMS_DROPPED),
)
_ARMS_CASE = "en-lit-s/detailed/auto"


def _arms_respond(_messages: Sequence[Mapping[str, str]], kwargs: Mapping[str, object]) -> str:
    if "response_format" in kwargs:
        points = [{"text": text, "quote": quote} for text, quote in _ARMS_POINTS]
        lead = "A village bakery, its oven and a school garden in spring."
        return json.dumps({"lead": lead, "points": points})
    return _PROSE


def _arms_corpus(eval_dir: Path) -> Path:
    _ = _write_manifest(eval_dir, [_manifest_entry(eval_dir, "en-lit-s", _ARMS_DOC)])
    return eval_dir


def _arms_source(eval_llm: _EvalLLM, tmp_path: Path) -> Path:
    """A one-case run whose three points cite two verbatim quotes and one loose one."""
    eval_llm.respond = _arms_respond
    return _source(_arms_corpus(tmp_path / "eval"), _gguf(tmp_path), "--case", _ARMS_CASE)


def test_rescore_prints_coverage_only_and_production_arms(
    eval_llm: _EvalLLM,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Both arms print per cell and in the aggregate, with the cited share the strict check costs.

    Acceptance: the coverage-only arm is the located set before the strict check,
    the production arm the set after it. Mutation caught: the coverage-only arm
    replayed without its patch, so before and after print the same share.
    """
    assert provenance.is_verified_match(_ARMS_DROPPED, _ARMS_LONG) is False
    assert provenance.locate_quote(_ARMS_DROPPED, _ARMS_DOC) is None
    with run.accept_every_match():
        located = provenance.locate_quote(_ARMS_DROPPED, _ARMS_DOC)
    _LOG.info("located under accept_every_match: %s", located)
    assert located is not None
    assert located.quote == _ARMS_LONG

    source = _arms_source(eval_llm, tmp_path)
    _ = capsys.readouterr()

    def arms(eval_dir: Path) -> tuple[str, tuple[int, int], int]:
        """The rescore's output, the arms' cited counts and the production arm's points."""
        code, out = _rescore(eval_dir, source, capsys)
        assert code == 0
        lines = run.read_results(_rescored(eval_dir)).case_runs
        assert all("m7_coverage_only" in line for line in lines)
        line = cast("run.RescoredLine", next(line for line in lines if line["case"] == _ARMS_CASE))
        coverage_only, production = line["m7_coverage_only"], line["metrics"]["M7"]
        assert coverage_only is not None
        assert production is not None
        return out, (coverage_only["cited"], production["cited"]), production["points"]

    out, cited, points = arms(tmp_path / "eval")
    _LOG.info("cited (coverage_only, production): %s", cited)
    assert points == 3
    assert cited == (3, 2)
    for scope in ("en/json/single", "aggregate"):
        assert f"M7 {scope} coverage_only cited=3/3 tight=3/3 whole_document=0/3" in out
        assert f"M7 {scope} production cited=2/3 tight=2/3 whole_document=0/3" in out
        assert f"verbatim=2/3\nM7 {scope} drop cited=1/3" in out

    def reject(_quote: str, _span_text: str) -> bool:
        return False

    monkeypatch.setattr(provenance, "is_verified_match", reject)
    out, cited, _ = arms(_arms_corpus(tmp_path / "rejecting"))
    _LOG.info("rejecting everything, cited (coverage_only, production): %s", cited)
    assert cited == (3, 0)
    assert "M7 aggregate drop cited=3/3" in out


@pytest.mark.usefixtures("eval_llm")
def test_rescore_refuses_a_different_request_sequence(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Replay stops when this tree would ask the model something the stored run did not.

    Catches a replay that hands out the stored answers without comparing requests.
    """
    eval_dir = _corpus(tmp_path / "eval", _SMOKE_DOCS)
    source = _source(eval_dir, _gguf(tmp_path), "--case", "zh-lit-m")
    _ = capsys.readouterr()
    records = _json_lines(source)
    calls = [i for i, record in enumerate(records) if record["kind"] == "call"]

    def rewritten(name: str, kept: Sequence[Mapping[str, object]]) -> Path:
        path = tmp_path / name
        _ = path.write_text("".join(json.dumps(r) + "\n" for r in kept), encoding="utf-8")
        return path

    edited = cast("list[dict[str, object]]", json.loads(json.dumps(records)))
    target = edited[calls[1]]
    messages = cast("list[dict[str, str]]", target["messages"])
    messages[0]["content"] += " Answer in verse."
    code, out = _rescore(eval_dir, rewritten("edited.jsonl", edited), capsys)
    assert code == 2
    assert f"replay mismatch: seq {target['seq']} field messages" in out

    dropped = [record for i, record in enumerate(records) if i != calls[-1]]
    code, out = _rescore(eval_dir, rewritten("dropped.jsonl", dropped), capsys)
    assert code == 2
    assert f"replay mismatch: seq {records[calls[-1]]['seq']} field call count" in out


class _ImportRecorder:
    """A ``sys.meta_path`` finder that records imports of ``llama_cpp`` and finds nothing."""

    def __init__(self) -> None:
        self.names: list[str] = []

    def find_spec(
        self, name: str, _path: Sequence[str] | None = None, _target: types.ModuleType | None = None
    ) -> None:
        if name.partition(".")[0] == "llama_cpp":
            self.names.append(name)


@pytest.mark.usefixtures("eval_llm")
def test_rescore_loads_no_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    eval_dir = _corpus(tmp_path / "eval", _SMOKE_DOCS)
    source = _source(eval_dir, _gguf(tmp_path), "--case", "zh-lit-m")
    _ = capsys.readouterr()

    def no_model(*_args: object, **_kwargs: object) -> NoReturn:
        pytest.fail("a rescore built a model")

    recorder = _ImportRecorder()
    monkeypatch.setattr(run, "build_summarizer", no_model)
    monkeypatch.delitem(sys.modules, "llama_cpp", raising=False)
    monkeypatch.setattr(sys, "meta_path", [recorder, *sys.meta_path])
    code, _ = _rescore(eval_dir, source, capsys)
    _LOG.info("llama_cpp imports: %s", recorder.names)
    assert code == 0
    assert recorder.names == []


def test_rescore_audits_every_citation(
    eval_llm: _EvalLLM,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Every production citation must verifiably hold its quote and be the document's text.

    Catches grounding that attaches a span the quote is not in.
    """
    source = _arms_source(eval_llm, tmp_path)
    _ = capsys.readouterr()
    code, out = _rescore(tmp_path / "eval", source, capsys)
    assert code == 0
    assert "audit: 2 citations, 0 failed" in out  # the production arm's two, not the three

    start = _ARMS_DOC.index(_ARMS_UNRELATED)
    unrelated = provenance.SourceSpan(start, start + len(_ARMS_UNRELATED), _ARMS_UNRELATED, 1.0)

    # The grounding step reads the name it imported from provenance.
    def misplaced(*_args: object, **_kwargs: object) -> provenance.SourceSpan:
        return unrelated

    monkeypatch.setattr(model_manager, "locate_quote", misplaced)
    code, out = _rescore(_arms_corpus(tmp_path / "misplaced"), source, capsys)
    assert code == 1
    for index in range(3):
        assert f"audit: {_ARMS_CASE} point {index}" in out
    assert "audit: 3 citations, 3 failed" in out


@pytest.mark.usefixtures("eval_llm", "capsys")
def test_runner_logs_stay_in_the_eval_dir(tmp_path: Path) -> None:
    source = _source(_corpus(tmp_path / "eval", _SMOKE_DOCS), _gguf(tmp_path), "--case", "zh-lit-m")
    eval_dir = _corpus(tmp_path / "sub", _SMOKE_DOCS)
    inherited = tmp_path / "inherited"
    env = {**os.environ, "XDG_DATA_HOME": str(inherited), "LOCALAPPDATA": str(inherited)}
    argv = ["scripts/eval/run.py", "--eval-dir", str(eval_dir), "--rescore", str(source)]
    done = subprocess.run(
        [sys.executable, "-I", *argv],
        cwd=_REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    _LOG.info("%s %s", done.stdout, done.stderr)
    assert done.returncode == 0
    logs = list((eval_dir / "appdata").rglob("docsummarizer_*.log"))
    _LOG.info("logs: %s", logs)
    assert logs
    assert not inherited.exists() or not any(inherited.rglob("*"))


# --------------------------------------------------------------------------- #
# Compare
# --------------------------------------------------------------------------- #

_COMPARE_FIELDS = (
    "machine_id",
    "backend",
    "metric_version",
    "corpus_hash",
    "seeds",
    "cases",
    "detect",
)
_COMPARE_CASES = tuple(f"doc{i}/detailed/auto" for i in range(17))
_DIFFERENT: dict[str, object] = {
    "machine_id": "another machine",
    "backend": "gpu:another",
    "metric_version": 2,
    "corpus_hash": "d" * 64,
    "seeds": [0, 1],
    "cases": list(_COMPARE_CASES[:3]),
    "detect": "none",
}


def _scored_line(
    case: str, m4: int, repetition: int, *, seed: int = 0, m12b: int | None = None
) -> dict[str, object]:
    scores: dict[str, object] = {
        "cell": ["en", "json", "single"],
        "M1": {"violations": 0},
        "M2": {"violations": 0},
        "M4": {"violations": m4},
        "M7": {"tight": 2, "points": 3},
        "M12a": None,
        "M12b": None if m12b is None else {"violations": m12b},
    }
    line: dict[str, object] = {
        "kind": "case_run",
        "case": case,
        "seed": seed,
        "repetition": repetition,
        "error": None,
        "result": {},
    }
    return {**line, "metrics": scores}


def _compare_file(
    path: Path,
    *,
    repeat: int = 1,
    flip: str | None = None,
    cases_: tuple[str, ...] = _COMPARE_CASES,
    fields: Mapping[str, object] | None = None,
) -> Path:
    header: dict[str, object] = {
        "kind": "header",
        "machine_id": "a machine",
        "backend": "cpu",
        "metric_version": metrics.METRIC_VERSION,
        "corpus_hash": "c" * 64,
        "seeds": [0],
        "cases": list(_COMPARE_CASES),
        "detect": "on",
        "repeat": repeat,
        **(fields or {}),
    }
    with path.open("w", encoding="utf-8") as fh:
        run.write_line(fh, header)
        for case in cases_:
            for repetition in range(repeat):
                run.write_line(fh, _scored_line(case, int(case == flip), repetition))
    return path


def _compared(
    tmp_path: Path, b: Path, c: Path, capsys: pytest.CaptureFixture[str]
) -> tuple[int, str]:
    code = run.main(["--eval-dir", str(tmp_path), "--compare", str(b), str(c)])
    out = capsys.readouterr().out
    _LOG.info("--compare %s %s -> %s\n%s", b.name, c.name, code, out)
    return code, out


def _speed_file(
    path: Path, walls: Sequence[float], *, threads: int = 4, contended: int | None = None
) -> Path:
    """A compare file of one case's cold runs, one per wall; run ``contended`` was contended."""
    _ = _compare_file(path, cases_=(), fields={"threads": threads})
    with path.open("a", encoding="utf-8") as fh:
        for repetition, wall in enumerate(walls):
            stats = {
                "calls": 1,
                "prompt_evaluated": 39,
                "prompt_seconds": 0.78,
                "generated_tokens": 60,
                "generation_seconds": 2.0,
                "wall_seconds": wall,
            }
            run.write_line(
                fh,
                {
                    **_scored_line(_COMPARE_CASES[0], 0, repetition),
                    "n_ctx": 4096,
                    "run_stats": stats,
                    "contention": {"local": None, "host": None},
                    "contended": repetition == contended,
                },
            )
    return path


def test_compare_exits_1_when_the_candidate_runs_slower(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Three uncontended cold runs a side, clearly slower in C, fail the compare.

    Catches a speed rule ``--compare`` never applies, and one that counts a
    contended run toward the three it needs.
    """
    b = _speed_file(tmp_path / "b.jsonl", [10.0, 10.2, 10.1])
    code, out = _compared(
        tmp_path, b, _speed_file(tmp_path / "c.jsonl", [11.4, 11.5, 11.6]), capsys
    )
    assert code == 1
    assert f"M11 {_COMPARE_CASES[0]} n_ctx 4096: cold wall B 10.10 s n=3" in out
    assert "prompt B 50.00 tok/s, C 50.00 tok/s; generation B 30.00 tok/s" in out
    assert out.rstrip().endswith("regression")

    busy = _speed_file(tmp_path / "busy.jsonl", [11.4, 11.5, 11.6], contended=1)
    code, out = _compared(tmp_path, b, busy, capsys)
    assert code == 0
    assert "C 11.50 s n=2" in out
    assert out.rstrip().endswith("insufficient")


def test_m11_threads_differ_decides_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CPU arms on different thread counts print that and leave speed out of the outcome.

    Catches a thread change read as a speed regression of the code under test.
    """
    b = _speed_file(tmp_path / "b.jsonl", [10.0, 10.2, 10.1], threads=8)
    c = _speed_file(tmp_path / "c.jsonl", [11.4, 11.5, 11.6], threads=4)
    code, out = _compared(tmp_path, b, c, capsys)
    assert code == 0
    assert "M11 threads differ: B 8, C 4; speed decides nothing" in out
    assert "cold wall" not in out


def test_compare_flags_an_m12b_flip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A Regenerate that B reworded and C only repeated is a regression, at its own seed.

    Catches: M12b left out of what ``--compare`` reads as hard.
    """
    case = _COMPARE_CASES[0]

    def regenerated(name: str, violations: int) -> Path:
        path = _compare_file(tmp_path / name, cases_=(case,), fields={"seeds": [0, 1]})
        with path.open("a", encoding="utf-8") as fh:
            run.write_line(fh, _scored_line(case, 0, 0, seed=1, m12b=violations))
        return path

    b = regenerated("b.jsonl", 0)
    code, out = _compared(tmp_path, b, regenerated("c.jsonl", 1), capsys)
    assert code == 1
    assert f"regression: {case} seed 1 M12b" in out
    code, out = _compared(tmp_path, b, regenerated("same.jsonl", 0), capsys)
    assert code == 0
    assert re.search(r"^en/json/single +M12b +1\.000 +1 +1\.000 +1 .* ok$", out, re.MULTILINE)


def test_compare_flags_an_m12c_flip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A Stop that was prompt in B and late in C is a regression.

    Catches: Stop lines the comparison never reads, which would let every
    quality metric pass while Stop broke.
    """

    def stopped(name: str, *reasons: str) -> Path:
        path = _compare_file(tmp_path / name)
        verdict = {"passed": not reasons, "reasons": reasons, "violations": len(reasons)}
        stop = {"kind": "stop", "case": "stop-prompt", "seed": 0}
        with path.open("a", encoding="utf-8") as fh:
            run.write_line(fh, {**stop, "measurement": {"leg": "prompt"}, "m12c": verdict})
        return path

    b = stopped("b.jsonl")
    code, out = _compared(tmp_path, b, stopped("c.jsonl", "latency"), capsys)
    assert code == 1
    assert "regression: stop-prompt seed 0 M12c" in out
    assert "B 17 case runs, C 17 case runs" in out
    code, out = _compared(tmp_path, b, stopped("same.jsonl"), capsys)
    assert code == 0
    assert re.search(r"^en/stop/prompt +M12c +1\.000 +1 +1\.000 +1 .* ok$", out, re.MULTILINE)


def _with_call_line(path: Path, *, kwargs: bool) -> Path:
    """A compare file with one call line, carrying ``kwargs`` or written before it existed."""
    call: dict[str, object] = {"kind": "call", "run": 0, "seq": 0, "content": "{}"}
    if kwargs:
        call["kwargs"] = {"response_format": {"type": "json_object"}}
    with _compare_file(path).open("a", encoding="utf-8") as fh:
        run.write_line(fh, call)
    return path


def test_compare_refuses_a_metric_missing_in_one_arm(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A metric one arm cannot score refuses the comparison; one neither can is not scored.

    Catches a verdict that reads an arm without the raw field as a change in M5.
    """
    old = _with_call_line(tmp_path / "old.jsonl", kwargs=False)
    new = _with_call_line(tmp_path / "new.jsonl", kwargs=True)
    code, out = _compared(tmp_path, old, new, capsys)
    assert code == 2
    assert "M5 needs the call lines' kwargs, which arm B lacks" in out
    code, out = _compared(tmp_path, new, old, capsys)
    assert code == 2
    assert "which arm C lacks" in out

    code, out = _compared(tmp_path, old, old, capsys)
    assert code == 0
    assert "M5 not scored: neither arm's call lines carry kwargs" in out
    assert not re.search(r"^\S+ +M5 ", out, re.MULTILINE)
    assert re.search(r"^\S+ +M7 ", out, re.MULTILINE)


@pytest.mark.parametrize("name", _COMPARE_FIELDS)
def test_compare_refuses_incomparable_arms(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two runs that measured different things are never compared.

    Catches a field dropped from the comparable set, so a verdict between runs
    of different seeds, machines or documents reads as a change.
    """
    b = _compare_file(tmp_path / "b.jsonl")
    c = _compare_file(tmp_path / "c.jsonl", fields={name: _DIFFERENT[name]})
    code, out = _compared(tmp_path, b, c, capsys)
    assert code == 2
    assert f"differ in {name}" in out


def test_compare_refuses_scores_of_another_metric_version(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two files of one older version agree with each other and not with this runner.

    Catches arms accepted because they are equally out of date.
    """
    older = {"metric_version": metrics.METRIC_VERSION - 1}
    b = _compare_file(tmp_path / "b.jsonl", fields=older)
    code, out = _compared(tmp_path, b, b, capsys)
    assert code == 2
    assert f"arm B: scored at metric version {metrics.METRIC_VERSION - 1}" in out
    assert "run --rescore on it" in out


@pytest.mark.parametrize("repetition", [0, 2])
@pytest.mark.parametrize(
    ("ended", "why"),
    [
        ({"error": "RuntimeError: x", "result": None}, "RuntimeError: x"),
        ({"error": "pipeline record: 0 lines, expected 1"}, "pipeline record"),
        ({"result": None}, "no summary"),
        ({"error": ...}, "the line does not say how the run ended"),
    ],
    ids=["raised", "unlogged", "empty", "unrecorded"],
)
def test_compare_fails_a_candidate_run_without_a_summary(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    ended: dict[str, object],
    why: str,
    repetition: int,
) -> None:
    """A run that gave no summary fails the comparison by itself, in any repetition.

    Its other scores count no violation, or are absent. Catches those read as
    passes, and a crash excused because the baseline crashed there too.
    """
    case = _COMPARE_CASES[3]
    b = _compare_file(tmp_path / "b.jsonl", repeat=3)
    c = tmp_path / "c.jsonl"
    with c.open("w", encoding="utf-8") as fh:
        for line in _json_lines(b):
            hit = (line.get("case"), line.get("repetition")) == (case, repetition)
            changed = {**line, **ended} if hit else line
            run.write_line(fh, {k: v for k, v in changed.items() if v is not ...})
    code, out = _compared(tmp_path, b, c, capsys)
    assert code == 1
    assert f"regression: {case} seed 0 M0" in out
    assert f"failed run: C {case} seed 0 rep {repetition}: {why}" in out
    code, out = _compared(tmp_path, c, c, capsys)
    assert code == 1
    assert "regression:" not in out
    assert f"failed run: B {case}" in out
    code, out = _compared(tmp_path, c, b, capsys)
    assert code == 0


def test_a_crash_after_every_answer_fails_tier_rescore_and_compare(
    eval_llm: _EvalLLM,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The model answers well and the app loses every summary: no exit code says it is fine.

    Catches a run counted as unmeasured because only its calls are scored.
    """
    good, _ = _one_case_file(tmp_path, "good", capsys)

    run_steps = cast("Callable[..., object]", model_manager.Summarizer._run_steps)

    def lose(*args: object) -> NoReturn:
        _ = run_steps(*args)
        msg = "the summary was lost"
        raise RuntimeError(msg)

    monkeypatch.setattr(model_manager.Summarizer, "_run_steps", lose)
    bad, [line] = _one_case_file(tmp_path, "bad", capsys, code=1)
    assert eval_llm.completions
    assert (line["result"], line["calls"], line["metrics"]["M1"]["violations"]) == (None, 1, 0)
    code, out = _compared(tmp_path, good, bad, capsys)
    assert code == 1
    assert f"regression: {_M11_CASE} seed 0 M0" in out
    code, out = _rescore(tmp_path / "good", good, capsys)
    assert code == 1
    assert f"failed run: {_M11_CASE} seed 0 rep 0: RuntimeError: the summary was lost" in out


def test_compare_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    empty = _compare_file(tmp_path / "empty.jsonl", cases_=())
    code, out = _compared(tmp_path, empty, empty, capsys)
    assert code == 2
    assert "zero case runs" in out

    b = _compare_file(tmp_path / "b.jsonl")
    flipped = _compare_file(tmp_path / "flipped.jsonl", flip=_COMPARE_CASES[4])
    code, out = _compared(tmp_path, b, flipped, capsys)
    assert code == 1
    assert f"regression: {_COMPARE_CASES[4]} seed 0 M4" in out

    for name, candidate in (
        ("same", _compare_file(tmp_path / "same.jsonl")),
        ("repeated", _compare_file(tmp_path / "repeated.jsonl", repeat=3)),
    ):
        code, out = _compared(tmp_path, b, candidate, capsys)
        _LOG.info("%s: %s", name, code)
        assert code == 0
        assert "B 17 case runs, C 17 case runs" in out
        assert "aggregate" in out
        assert "blocks a merge" in out


# --------------------------------------------------------------------------- #
# Checks, the language self-test and the contention count
# --------------------------------------------------------------------------- #


class _CountedLLM(_EvalLLM):
    """An ``_EvalLLM`` with llama.cpp's cumulative counters, ``n_tokens`` and blocking ``usage``.

    Each call charges its whole prompt to ``n_p_eval``, except an exact repeat
    of the previous call's messages, which evaluates one token (a prefix hit).
    """

    def __init__(self, completion_offset: int = 0) -> None:
        super().__init__()
        self.ctx: object = object()
        self.n_tokens: int = 0
        self.perf: dict[str, float] = {
            "n_p_eval": 0,
            "n_eval": 0,
            "t_p_eval_ms": 0.0,
            "t_eval_ms": 0.0,
        }
        self.completion_offset: int = completion_offset
        self._previous: Sequence[Mapping[str, str]] | None = None

    @override
    def create_chat_completion(
        self, *, messages: Sequence[Mapping[str, str]], stream: bool = False, **kwargs: object
    ) -> CreateChatCompletionResponse | Iterator[CreateChatCompletionStreamResponse]:
        prompt = sum(len(self.tokenize(m["content"].encode())) for m in messages)
        evaluated = 1 if messages == self._previous else prompt
        self._previous = messages
        text = self.respond(messages, kwargs)
        out = len(self.tokenize(text.encode()))
        self.perf["n_p_eval"] += evaluated
        self.perf["n_eval"] += out
        self.perf["t_p_eval_ms"] += 10.0 * evaluated
        self.perf["t_eval_ms"] += 50.0 * out
        self.n_tokens = prompt + out
        response = super().create_chat_completion(messages=messages, stream=stream, **kwargs)
        if stream or not isinstance(response, dict):
            return response
        completion = out + self.completion_offset
        response["usage"] = {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        }
        return response


def _counted(monkeypatch: pytest.MonkeyPatch, fake: _CountedLLM) -> None:
    """Serve ``fake`` from ``build_summarizer``, and a ``llama_cpp`` that reads its counters."""
    pkg = _fake_llama(monkeypatch)
    low = types.ModuleType("llama_cpp.llama_cpp")

    def llama_perf_context(_ctx: object) -> types.SimpleNamespace:
        return types.SimpleNamespace(**fake.perf)

    monkeypatch.setattr(low, "llama_perf_context", llama_perf_context, raising=False)
    monkeypatch.setattr(pkg, "llama_cpp", low, raising=False)
    monkeypatch.setitem(sys.modules, "llama_cpp.llama_cpp", low)

    def build(build: run.ModelBuild, *, n_ctx: int | None = None) -> run.RunnerModel:
        return _built(_shell(fake, n_ctx or build.n_ctx or model_manager.DEFAULT_MODEL.n_ctx, pkg))

    monkeypatch.setattr(run, "build_summarizer", build)
    monkeypatch.setattr(sys, "path", list(sys.path))


def _checked(tmp_path: Path, capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str]:
    code = run.main(["--eval-dir", str(tmp_path), *argv])
    out = capsys.readouterr().out
    _LOG.info("%s -> %s\n%s", argv, code, out)
    return code, out


def test_checks_runstats_passes_on_matching_counters(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The request's counts equal the summed per-call counters and the library's usage.

    Catches a prefix hit counted as a full prompt, and counts that drift from
    the counters they are summed from.
    """
    fake = _CountedLLM()
    _counted(monkeypatch, fake)
    code, out = _checked(tmp_path, capsys, "--checks", "runstats", "--model", str(_gguf(tmp_path)))
    assert code == 0
    for leg in ("blocking", "streamed", "prefix repeat"):
        assert f"leg {leg}: calls=" in out
        assert f"leg {leg}: pass" in out
    assert "deltas n_p_eval=" in out
    assert "run_stats prompt_tokens=" in out
    assert "usage=" in out
    assert "runstats: 3 legs, 3 passed" in out


def test_checks_runstats_fails_on_a_counter_mismatch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _counted(monkeypatch, _CountedLLM(completion_offset=5))
    code, out = _checked(tmp_path, capsys, "--checks", "runstats", "--model", str(_gguf(tmp_path)))
    assert code == 1
    assert "leg blocking: fail completion_tokens" in out
    assert "runstats: 3 legs, 2 passed" in out


def test_checks_unknown_name_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out = _checked(tmp_path, capsys, "--checks", "nope")
    assert code == 2
    assert "nope" in out
    assert all(name in out for name in run.CHECKS)
    code, out = _checked(tmp_path, capsys, "--checks", "")
    assert code == 2


def _snapshots(
    local: tuple[int, ...], host: tuple[str, str] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``snapshot_now`` returns a start, then an end snapshot of the invented fixtures."""
    taken: list[run.ContentionSnapshot] = []
    for at_end in (False, True):
        table = None if host is None else functools.partial(_host_table, host[at_end])
        taken.append(run.take_snapshot(_processes(at_end=at_end, only=local), _OWN_PID, table))
    monkeypatch.setattr(run, "snapshot_now", lambda: taken.pop(0))


def test_contention_mode_exits_1_on_either_side(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A busy model process on either side fails the check; an idle or unreadable one does not.

    Catches the mutation "exit 0 whenever the local side is clear", so a busy
    host process passes.
    """
    slept: list[float] = []
    monkeypatch.setattr(time, "sleep", slept.append)
    busy, idle = ("2.0", "7.25"), ("2.0", "2.0")

    _snapshots((101, 103), idle, monkeypatch)
    code, out = _checked(tmp_path, capsys, "--contention")
    assert code == 1
    assert "contention local=1 unknown=0 idle=tallow-idle host=0 idle=orchard-llama-host" in out

    _snapshots((103,), busy, monkeypatch)
    code, out = _checked(tmp_path, capsys, "--contention")
    assert code == 1
    assert "host=1" in out

    _snapshots((103,), idle, monkeypatch)
    assert _checked(tmp_path, capsys, "--contention")[0] == 0

    taken = [
        run.take_snapshot(_processes(at_end=at_end, only=(103, 104)), _OWN_PID, lambda: None)
        for at_end in (False, True)
    ]
    monkeypatch.setattr(run, "snapshot_now", lambda: taken.pop(0))
    code, out = _checked(tmp_path, capsys, "--contention")
    assert code == 0
    assert "unknown=1" in out
    assert "host=unknown" in out

    _snapshots((103,), None, monkeypatch)
    code, out = _checked(tmp_path, capsys, "--contention", "3")
    assert code == 0
    assert "host=n/a" in out
    assert slept == [run.CONTENTION_WINDOW_S] * 4 + [3.0]

    code, out = _checked(tmp_path, capsys, "--contention", "0")
    assert code == 2
    assert slept[-1] == 3.0


_LABELLED = {
    "zh": (
        "村里的面包店每天清晨五点开门并把炉子烧热。",
        "学校的菜园里种着豆子、胡萝卜和高高的向日葵。",
    ),
    "de": (
        "Die Fähre fährt jeden Morgen um sechs Uhr über den breiten Fluss.",
        "Im Schulgarten wachsen Bohnen, Karotten und hohe gelbe Sonnenblumen.",
    ),
    "en": (
        "The river ferry leaves the wooden pier at six every morning.",
        "The school garden grows beans, carrots and tall yellow sunflowers.",
    ),
    "fr": (
        "Le bac quitte le ponton en bois chaque matin à six heures.",
        "Le jardin de l'école donne des haricots, des carottes et de grands tournesols.",
    ),
    "es": (
        "El transbordador sale del muelle de madera cada mañana a las seis.",
        "El huerto de la escuela da judías, zanahorias y altos girasoles amarillos.",
    ),
    "ru": (
        "Паром каждое утро отходит от деревянной пристани в шесть часов.",
        "Школьный сад даёт бобы, морковь и высокие жёлтые подсолнухи.",
    ),
}


def test_self_test_language_computes_three_rates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [{"text": text, "label": label} for label, texts in _LABELLED.items() for text in texts]
    rows.append({"text": "a row without its label"})
    labelled = tmp_path / "labelled.jsonl"
    _ = labelled.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    code, out = _checked(tmp_path, capsys, "--self-test", "language", str(labelled))
    assert code == 2
    assert "12 sentences" in out
    assert "6 languages" in out

    monkeypatch.setattr(run, "SELF_TEST_MIN_SENTENCES", 12)
    monkeypatch.setattr(run, "SELF_TEST_MIN_LANGUAGES", 6)
    code, out = _checked(tmp_path, capsys, "--self-test", "language", str(labelled))
    assert code in (0, 1)
    assert "skipped 1 row without text or label" in out
    assert re.search(r"sentence error \d+/12 \(\d+\.\d%\), bar 1\.5%", out)
    assert re.search(r"false fail \d+/1000 \(\d+\.\d%\), bar 3\.0%", out)
    assert re.search(r"missed drift \d+/1000 \(\d+\.\d%\), bar 1\.0%", out)

    code, out = _checked(tmp_path, capsys, "--self-test", "nope", str(labelled))
    assert code == 2


def test_eval_args_defaults_match_the_parser() -> None:
    """The typed namespace's defaults are the parser's own, option for option."""
    parsed = vars(run.build_parser().parse_args(["--checks", "runstats"], namespace=Namespace()))
    declared = {name: getattr(run.EvalArgs, name) for name in run.EvalArgs.__annotations__}
    declared |= vars(run.EvalArgs())
    declared["checks"] = "runstats"
    assert declared == parsed


def _field_names(cls: type) -> list[str]:
    return [f.name for f in dataclasses.fields(cls)]


def test_record_types_mirror_the_records_they_store() -> None:
    """Each results-file record type names its source's fields, in the order a line holds them."""
    assert list(run.SpanRecord.__annotations__) == _field_names(provenance.SourceSpan)
    assert list(run.PointLine.__annotations__) == _field_names(model_manager.SummaryPoint)
    summary = _field_names(model_manager.StructuredSummary)
    assert list(run.ResultRecord.__annotations__) == [n for n in summary if n != "run_stats"]
    assert list(run.OffTargetRecord.__annotations__) == _field_names(metrics.OffTarget)
    assert list(run.M7Score.__annotations__) == [*_field_names(metrics.M7), "hit_rate"]
    m12a = [*_field_names(metrics.M12a), "violations", "first"]
    assert list(run.M12aScore.__annotations__) == m12a
    measured = [n for n in _field_names(metrics.M12bPair) if n != "materially_different"]
    m12b = ["seed_pair", "repetition", *measured, "verdict", "violations"]
    assert list(run.M12bScore.__annotations__) == m12b
    assert list(run.StopFields.__annotations__) == _field_names(metrics.StopMeasurement)
    where = ["kind", "run", "case", "seed", "repetition"]
    assert list(run.CallLine.__annotations__) == [*where, *_field_names(run.CallRecord)]
    assert list(run.CaseRunLine.__annotations__) == ["kind", "run", *_field_names(run.CaseRun)]


def test_result_record_is_the_summary_without_its_run_stats() -> None:
    """A result line holds every summary field but its run stats, nested points included."""
    quote = "Ein Satz."
    cited = model_manager.SummaryPoint("Ein Punkt.", provenance.SourceSpan(0, 9, quote, 1.0))
    bare = model_manager.SummaryPoint("Ohne Quelle.")
    stats = model_manager.RunStats(1, 0, None, None, None, 3, None, 0.5)
    result = model_manager.StructuredSummary(
        SUMMARY_TYPE_DETAILED,
        "Lead.",
        [cited],
        {"Kern": [cited, bare]},
        quote,
        parts_total=3,
        parts_failed=1,
        cut_short=False,
        degraded_reason=None,
        run_stats=stats,
    )
    expected = dataclasses.asdict(result)
    del expected["run_stats"]
    record = run._result_record(result)
    assert record == expected
    assert json.dumps(record) == json.dumps(expected)  # and in the same key order


def test_scripts_index_lists_the_runner() -> None:
    """The scripts index has a row for the evaluation runner."""
    readme = (_REPO / "scripts" / "README.md").read_text(encoding="utf-8")
    assert any(line.startswith("|") and "`eval/run.py`" in line for line in readme.splitlines())


# --------------------------------------------------------------------------- #
# Output language: prompt budgets, the detector self-test, --detect none
# --------------------------------------------------------------------------- #

_V3_FIRST = "Write the summary in the language the body of the document is written in."
_GERMAN_PROSE = (
    "Write the summary in German, even when the document is written in another language."
)
_QUOTE_CLAUSE_END = "never translate a quote."
_GERMAN_DOC = (
    "Das Dorf Lindenau liegt an einem langsamen Fluss zwischen zwei Hügeln. Jeden Samstag "
    "bringen die Bauern Äpfel, Käse und Brot auf den Marktplatz vor der alten Kirche. "
    "Am Abend sitzen die Kinder am Ufer und zählen die Boote, die zur Mühle treiben. "
    "Niemand weiß mehr, wann der Markt begann, aber alle sagen, dass er nie ausgefallen ist. "
)


def _approx_tokens(messages: Sequence[Mapping[str, str]]) -> int:
    return sum(len(message["content"]) for message in messages) // 4


def test_budget_rows_cover_every_step_and_directive() -> None:
    """Every step's prompt is measured under every directive kind, against its path's budget.

    Catches: a step or directive kind missing from the table, a row measured
    against the other path's constant, or a row built from another step's prompt.
    """
    captured: list[Sequence[Mapping[str, str]]] = []

    def count(messages: Sequence[Mapping[str, str]]) -> int:
        captured.append(messages)
        return _approx_tokens(messages)

    rows = run.budget_rows(count)
    _LOG.info("budget rows: %s", len(rows))
    names = [name for name, _path, _step in run.BUDGET_STEPS]
    directives = ("German", "auto", "40-char cuneiform")
    assert len(set(names)) == 11
    assert {(row.step, row.directive) for row in rows} == {
        (name, directive) for name in names for directive in directives
    }
    assert len(rows) == len(captured) == 33
    limits = {
        "prose": model_manager._SCAFFOLD_TOKENS,
        "json": model_manager._STRUCTURED_SCAFFOLD_TOKENS,
    }
    for row, messages in zip(rows, captured, strict=True):
        assert row.limit == limits[row.path], row
        assert row.tokens == _approx_tokens(messages)
        user = messages[-1]["content"]
        summary_type = row.step.split()[-1]
        if row.path == "prose":
            instruction = model_manager._SUMMARY_INSTRUCTIONS[summary_type]
            assert instruction.replace("{N}", "3").replace("{S}", "3").replace("{C}", "3") in user
            assert "{" not in user, row
            assert ("Section summaries:" in user) == (" reduce " in row.step), row
            if row.directive == "German":
                assert user.endswith(_GERMAN_PROSE), row
        else:
            if " consolidation " in row.step:
                fields = '"lead"' if summary_type == "detailed" else 'every "conclusions" entry'
                assert "\n\nPoints:\n" in user, row
            else:
                fields = '"lead" and every "text"' if summary_type == "detailed" else 'every "text"'
                assert "\n\nDocument:\n" in user, row
                mapped = row.step == "json map detailed"
                assert ("in document order" in user) == mapped, row
            assert _QUOTE_CLAUSE_END in user, row
            if row.directive == "auto":
                assert user.endswith(_QUOTE_CLAUSE_END), row
                assert _V3_FIRST in user, row
            else:
                language = dict(run.BUDGET_DIRECTIVES)[row.directive]
                assert user.endswith(f"{_QUOTE_CLAUSE_END} Write {fields} in {language}."), row


def test_check_budgets_exit_codes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """0 rows is 2, every row within its budget is 0, and any row over it is 1.

    Catches: a comparison that lets a prompt reach its budget, or a budget read
    once at import rather than when the rows are built.
    """
    assert run.check_budgets([]) == 2
    assert run.check_budgets(run.budget_rows(_approx_tokens)) == 0
    out = capsys.readouterr().out
    _LOG.info("%s", out)
    assert re.search(rf"max prose \d+/{model_manager._SCAFFOLD_TOKENS}\b", out)
    assert re.search(rf"max json \d+/{model_manager._STRUCTURED_SCAFFOLD_TOKENS}\b", out)

    monkeypatch.setattr(model_manager, "_SCAFFOLD_TOKENS", 1)
    assert run.check_budgets(run.budget_rows(_approx_tokens)) == 1
    out = capsys.readouterr().out
    _LOG.info("%s", out)
    assert re.search(r"max prose \d+/1\b", out)


def test_checks_budgets_refuses_without_a_model_or_llama_cpp(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The real tokenizer needs both a model file and llama-cpp-python."""
    code, out = _checked(tmp_path, capsys, "--checks", "budgets")
    assert code == 2
    assert "budgets: needs --model <gguf>" in out
    monkeypatch.setattr(importlib.util, "find_spec", _no_spec)
    code, out = _checked(tmp_path, capsys, "--checks", "budgets", "--model", str(_gguf(tmp_path)))
    assert code == 2
    assert "refused: llama_cpp not installed" in out


def _no_spec(_name: str) -> None:
    return None


def test_checks_budgets_counts_through_the_model_tokenizer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Only the vocabulary is loaded, and each prompt is counted through the model's template.

    Catches: a full model load for a token count, or a count that skips the
    chat template and its eos and bos text.
    """
    loaded: list[dict[str, object]] = []
    formatters: list[tuple[str, str, str]] = []

    class Vocab:
        def __init__(self, *, model_path: str, **options: bool) -> None:
            loaded.append({"model_path": model_path, **options})
            self.metadata: dict[str, str] = {"tokenizer.chat_template": "<template>"}

        def token_eos(self) -> int:
            return 2

        def token_bos(self) -> int:
            return 1

        def detokenize(self, tokens: list[int], *, special: bool = False) -> bytes:
            assert special
            return {1: b"<s>", 2: b"</s>"}[tokens[0]]

        def tokenize(
            self, text: bytes, *, add_bos: bool = True, special: bool = False
        ) -> list[int]:
            assert special
            assert not add_bos
            return [0] * (len(text) // 4)

    class Formatter:
        def __init__(self, *, template: str, eos_token: str, bos_token: str) -> None:
            formatters.append((template, eos_token, bos_token))

        def __call__(self, *, messages: list[dict[str, str]]) -> types.SimpleNamespace:
            return types.SimpleNamespace(prompt="".join(m["content"] for m in messages))

    chat_format = types.ModuleType("llama_cpp.llama_chat_format")
    monkeypatch.setattr(chat_format, "Jinja2ChatFormatter", Formatter, raising=False)
    pkg = _fake_llama(monkeypatch, chat_format)
    monkeypatch.setattr(pkg, "Llama", Vocab, raising=False)
    model = _gguf(tmp_path)

    code, out = _checked(tmp_path, capsys, "--checks", "budgets", "--model", str(model))
    assert code == 0
    assert loaded == [{"model_path": str(model), "vocab_only": True, "verbose": False}]
    assert formatters == [("<template>", "</s>", "<s>")]
    assert "budgets: eos '</s>', bos '<s>'" in out
    assert re.search(r"max json \d+/\d+", out)


def test_self_test_detector_counts_right_none_wrong(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each document's detected name against the name its label expects; no text printed.

    Catches: a wrong name counted as right, an undecided document counted as
    wrong, or a manifest with no documents passing.
    """
    eval_dir = tmp_path / "eval"
    right = _manifest_entry(eval_dir, "de-lit-s", _GERMAN_DOC)
    undecided = _manifest_entry(eval_dir, "de-off-m", "1907 2318 4415 " * 20)
    wrong = _manifest_entry(eval_dir, "fr-lit-s", _GERMAN_DOC)  # labelled fr

    _ = _write_manifest(eval_dir, [right, undecided, wrong])
    code, out = _checked(eval_dir, capsys, "--self-test", "detector")
    assert "right 1, None 1, wrong 1" in out
    assert "fr-lit-s expected French got German" in out
    assert _GERMAN_DOC[:30] not in out
    assert code == 1

    _ = _write_manifest(eval_dir, [right, undecided])
    code, out = _checked(eval_dir, capsys, "--self-test", "detector")
    assert "right 1, None 1, wrong 0" in out
    assert code == 0

    _ = _write_manifest(eval_dir, [])
    code, out = _checked(eval_dir, capsys, "--self-test", "detector")
    assert code == 2

    assert run.run_self_test(["detector"], run.EvalArgs()) == 2
    assert "refused: --self-test detector needs --eval-dir" in capsys.readouterr().out


def _first_user_turn(lines: Sequence[Mapping[str, object]]) -> str:
    call = next(line for line in lines if line["kind"] == "call")
    messages = cast("list[dict[str, str]]", call["messages"])
    return messages[-1]["content"]


@pytest.mark.usefixtures("eval_llm")
def test_detect_none_sends_the_fallback_directive(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--detect none`` makes ``auto`` take the fallback directive, and only during the case.

    Catches: the flag never reaching the request, a header that does not say
    so, or the detector left patched after the run.
    """
    original = language.detect_language
    adhoc = tmp_path / "de.txt"
    _ = adhoc.write_text(_GERMAN_DOC * 3, encoding="utf-8")
    model = _gguf(tmp_path)

    def tier(name: str, *extra: str) -> list[dict[str, object]]:
        eval_dir = _corpus(tmp_path / name, _SMOKE_DOCS)
        argv = ["--eval-dir", str(eval_dir), "--model", str(model), "--tier", "smoke"]
        adhoc_args = ["--doc", str(adhoc), "--label", "de", "--n-ctx", "4096"]
        assert run.main([*argv, *adhoc_args, *extra]) == 0
        _ = capsys.readouterr()
        return _results(eval_dir)

    detected = tier("on")
    assert detected[0]["detect"] == "on"
    assert _first_user_turn(detected).endswith(_GERMAN_PROSE)

    undetected = tier("none", "--detect", "none")
    assert undetected[0]["detect"] == "none"
    first = _first_user_turn(undetected)
    _LOG.info("first user turn ends: %s", first[-200:])
    assert _V3_FIRST in first
    assert "in German" not in first
    assert language.detect_language is original


@pytest.mark.usefixtures("eval_llm")
def test_rescore_replays_a_detect_none_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A ``detect: none`` file replays under the same patch, so its prompts match.

    Catches: a replay that detects the language its run never saw, which
    refuses every ``auto`` case on a message mismatch.
    """
    eval_dir = _corpus(tmp_path / "eval", _SMOKE_DOCS)
    source = _source(eval_dir, _gguf(tmp_path), "--detect", "none")
    _ = capsys.readouterr()
    code, out = _rescore(eval_dir, source, capsys)
    assert "replay mismatch" not in out
    assert code == 0
    assert run.read_results(_rescored(eval_dir)).header["detect"] == "none"


def _inspected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **changed: object
) -> tuple[Path, int]:
    """A catalog-named dense header and its size; its measured row is its facts and ``changed``."""
    _ = _fake_llama(monkeypatch)
    model = write_model_gguf(tmp_path / "test-model-a.gguf", chat_template="shape:ok")
    facts = inspect_gguf(model)
    entry = dataclasses.replace(
        model_manager.CATALOG[0],
        id="test-model-a",
        filename=model.name,
        size_bytes=facts.file_bytes,
    )
    monkeypatch.setattr(model_manager, "CATALOG", (entry,))
    fields = (
        "architecture",
        "n_layer",
        "attention_layers",
        "kv_bytes_per_token_per_layer",
        "recurrent_state_bytes_per_layer",
        "output_tensor_bytes",
        "n_vocab",
        "trained_ctx",
    )
    values: dict[str, object] = dataclasses.asdict(facts)
    row = {field: values[field] for field in fields}
    monkeypatch.setitem(run._INSPECT_EXPECTED, facts.file_bytes, {**row, "render": "ok", **changed})
    return model, facts.file_bytes


def test_checks_inspect_matches_expected_row(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model, file_bytes = _inspected(tmp_path, monkeypatch)
    code, out = _checked(tmp_path, capsys, "--checks", "inspect", "--model", str(model))
    assert code == 0
    assert f"file_bytes: {file_bytes}" in out
    assert "architecture measured: yes" in out
    assert "render: ok" in out
    assert "expected row: match (9 fields)" in out
    assert "catalog: test-model-a matches" in out
    assert "inspected files: 1" in out
    assert "shape:ok" not in out
    assert "chat_template: 8 chars, sha256 " in out


def test_checks_inspect_reports_mismatch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Catches a comparison that never fails: one mismatch line per changed field."""
    model, _ = _inspected(tmp_path, monkeypatch, n_layer=3, render="merge_system")
    code, out = _checked(tmp_path, capsys, "--checks", "inspect", "--model", str(model))
    assert code == 1
    mismatches = [line for line in out.splitlines() if line.startswith("mismatch")]
    assert mismatches == [
        "mismatch n_layer: got 2, expected 3",
        "mismatch render: got ok, expected merge_system",
    ]
    assert "expected row: match" not in out


def test_checks_inspect_unmeasured_catalog_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _ = _fake_llama(monkeypatch)
    model = write_model_gguf(
        tmp_path / "test-model-a.gguf", architecture="testarch", chat_template="shape:ok"
    )
    entry = dataclasses.replace(
        model_manager.CATALOG[0],
        id="test-model-a",
        filename=model.name,
        size_bytes=model.stat().st_size + 1,
    )
    monkeypatch.setattr(model_manager, "CATALOG", (entry,))
    code, out = _checked(tmp_path, capsys, "--checks", "inspect", "--model", str(model))
    assert code == 1
    assert "architecture measured: no" in out
    assert "expected row: none" in out
    failures = [line for line in out.splitlines() if line.startswith("failure: catalog")]
    size = model.stat().st_size
    assert failures == [
        "failure: catalog test-model-a: testarch is not measured",
        f"failure: catalog test-model-a: {size} B, catalog says {size + 1} B",
    ]


def test_checks_inspect_hybrid_prints_state_total(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "llama_cpp", None)
    monkeypatch.setitem(sys.modules, "llama_cpp.llama_chat_format", None)
    model = _qwen35_hybrid(tmp_path / "hybrid.gguf")
    facts = inspect_gguf(model)
    assert facts.recurrent_state_bytes_per_layer is not None
    assert facts.attention_layers is not None
    total = facts.recurrent_state_bytes_per_layer * (facts.n_layer - facts.attention_layers)
    code, out = _checked(tmp_path, capsys, "--checks", "inspect", "--model", str(model))
    assert code == 0
    assert total == 3840
    assert f"recurrent state total: {total} B = 0.00 MiB" in out
    assert "render: not checked (llama_cpp not installed)" in out
    assert "catalog: not a catalog file" in out


def test_checks_inspect_zero_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for argv in (("--checks", "inspect"), ("--checks", "inspect", "--model", str(tmp_path / "x"))):
        code, out = _checked(tmp_path, capsys, *argv)
        assert code == 2, argv
        assert "inspected files: 0" in out, argv


def test_checks_inspect_refused_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out = _checked(tmp_path, capsys, "--checks", "inspect", "--model", str(_gguf(tmp_path)))
    assert code == 1
    assert out.splitlines()[0].startswith("refused: ")


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0, reason="POSIX permissions; root reads anything"
)
def test_checks_inspect_unreadable_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    model = write_model_gguf(tmp_path / "locked.gguf")
    model.chmod(0)
    code, out = _checked(tmp_path, capsys, "--checks", "inspect", "--model", str(model))
    assert code == 1
    assert out.startswith("failure: cannot read locked.gguf: ")


class _CheckedPackage(FakeLlamaPackage):
    """A ``llama_cpp`` whose ``Llama`` answers like ``_EvalLLM`` and reports blocking usage."""

    def __init__(self) -> None:
        super().__init__()
        self.respond: _Respond = _default_respond
        self.finish: _Respond = _stopped
        self.extra_prompt_tokens: int = 0

    @override
    def _llama(self, **options: object) -> FakeLlama:
        model = _CheckedLlama(self, **options)
        self.models.append(model)
        return model


class _CheckedLlama(FakeLlama):
    """A built model: its usage counts the prompt its chat handler renders, as served."""

    def __init__(self, package: _CheckedPackage, **options: object) -> None:
        super().__init__(package, **options)
        self.package: _CheckedPackage = package

    @override
    def create_chat_completion(
        self, *, messages: Sequence[Mapping[str, str]], stream: bool = False, **_options: object
    ) -> object:
        assert not stream
        handler = cast("FakeHandler", self.chat_handler)
        rendered = cast("Formatter", handler.formatter)(messages=messages).prompt
        prompt = len(self.tokenize(rendered.encode("utf-8"), add_bos=False, special=True))
        response = _completion(
            self.package.respond(messages, _options), self.package.finish(messages, _options)
        )
        prompt += self.package.extra_prompt_tokens
        response["usage"] = {
            "prompt_tokens": prompt,
            "completion_tokens": 1,
            "total_tokens": prompt + 1,
        }
        return response


def _model_check(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, template: str = "shape:ok"
) -> tuple[_CheckedPackage, Path]:
    """The app's real load path on a fake package and an eight-CPU machine; a model file."""
    pkg = _CheckedPackage()
    _ = _fake_llama(monkeypatch, package=pkg)
    monkeypatch.setattr(
        render_fakes, "chat_formatter_to_chat_completion_handler", chat_handler_from, raising=False
    )
    report = _machine()

    def detect(**_options: object) -> hardware.HardwareReport:
        return report

    monkeypatch.setattr(hardware, "detect_hardware", detect)
    monkeypatch.setattr(hardware, "_ram_available", lambda: report.ram_available)
    monkeypatch.setattr(sys, "path", list(sys.path))
    return pkg, write_model_gguf(tmp_path / "model.gguf", chat_template=template)


def _reasoning_prose(messages: Sequence[Mapping[str, str]], kwargs: Mapping[str, object]) -> str:
    if "response_format" in kwargs:
        return _default_respond(messages, kwargs)
    return f"<think>x</think>{_PROSE}"


def _json_cut(_messages: Sequence[Mapping[str, str]], kwargs: Mapping[str, object]) -> str:
    return "length" if "response_format" in kwargs else "stop"


def test_checks_model_gates_markers_and_length(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Item (b) fails on a reasoning tag in a raw completion and on a call cut at its budget.

    Catches a check that reads the cleaned summary, where the app has already
    stripped the tags, instead of each raw completion and how it ended.
    """
    pkg, model = _model_check(monkeypatch, tmp_path)
    argv = ("--checks", "model", "--model", str(model))
    code, out = _checked(tmp_path, capsys, *argv)
    assert code == 0
    assert "model: items run 3 (render, (b), (d)), failed none" in out
    assert "model (b) brief call 0 (B1) head: " in out
    for summary_type in SUMMARY_TYPES:
        assert f"model (b) {summary_type}: " in out
    assert len(pkg.models) == 1

    pkg.respond = _reasoning_prose
    code, out = _checked(tmp_path, capsys, *argv)
    assert code == 1
    assert "model (b): fail brief call 0 (B1): holds <think>" in out
    assert "model (b): fail brief call 0 (B1): holds </think>" in out
    assert "failed (b)" in out

    pkg.respond, pkg.finish = _default_respond, _json_cut
    code, out = _checked(tmp_path, capsys, *argv)
    assert code == 1
    assert re.search(r"model \(b\): fail detailed call \d+ \(\w+\): finish_reason length", out)
    assert "failed (b)" in out


def test_checks_model_refusal_constructs_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A template that leaves reasoning open is refused by the app's load before any model is built.

    Catches a load path that constructs the model before its render check
    (constructions 1).
    """
    pkg, model = _model_check(monkeypatch, tmp_path, "shape:open-after-kwarg")
    code, out = _checked(tmp_path, capsys, "--checks", "model", "--model", str(model))
    assert code == 0
    assert "render: refused opens_reasoning" in out
    assert "model (c): constructions 0" in out
    assert "model: items run 2 (render, (c)), failed none" in out
    assert pkg.models == []


def test_checks_model_prompt_tokens_match_the_render(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Catches a handler that serves a prompt other than the forced render: one token more."""
    pkg, model = _model_check(monkeypatch, tmp_path)
    pkg.extra_prompt_tokens = 1
    code, out = _checked(tmp_path, capsys, "--checks", "model", "--model", str(model))
    assert code == 1
    assert re.search(r"model \(d\): fail prompt_tokens (\d+), the forced render holds \d+", out)
    assert "failed (d)" in out


def test_checks_model_e3_prints_but_never_gates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unforced tail left open prints; only the default model's item (a) gates on it.

    Catches E3 turned into a gate, and item (a) gating a model that is not the
    default.
    """
    _, model = _model_check(monkeypatch, tmp_path, "shape:kwarg-gated")
    argv = ("--checks", "model", "--model", str(model))
    code, out = _checked(tmp_path, capsys, *argv)
    assert code == 0
    assert "E3 unforced tail: " in out
    assert "E3 ends inside an open reasoning block: yes" in out
    assert "model (a): forced and unforced renders differ at char " in out
    assert "(printed only: not the default model)" in out

    sha256 = hashlib.sha256(model.read_bytes()).hexdigest()
    default = dataclasses.replace(model_manager.DEFAULT_MODEL, sha256=sha256)
    monkeypatch.setattr(model_manager, "DEFAULT_MODEL", default)
    code, out = _checked(tmp_path, capsys, *argv)
    assert code == 1
    assert "model (a): fail forced and unforced renders differ at char " in out
    assert "failed (a)" in out


def test_checks_model_without_a_model_runs_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out = _checked(tmp_path, capsys, "--checks", "model")
    assert code == 2
    assert "model: items run 0 (none), failed none" in out


class _FakeGrammar:
    """``llama_cpp.llama_grammar``: a two-rule grammar for every schema but ``refused``."""

    def __init__(self) -> None:
        self.refused: str | None = None
        self.converted: list[str] = []

    def json_schema_to_gbnf(self, schema: str) -> str:
        self.converted.append(schema)
        if schema == self.refused:
            msg = "unsupported schema"
            raise ValueError(msg)
        return 'root ::= object\nobject ::= "{" ws\n  "}"\n'


def _schema_check(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[_CheckedPackage, _FakeGrammar, Path]:
    pkg, model = _model_check(monkeypatch, tmp_path)
    grammar = _FakeGrammar()
    monkeypatch.setattr(pkg, "llama_grammar", grammar, raising=False)
    return pkg, grammar, model


def test_checks_schema_flags_a_fallback_and_prints_rule_counts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every summary schema is converted and counted; one that fails names itself.

    Catches a check that trusts the runtime, which swaps a schema it cannot
    convert for plain JSON without a word, and one that converts a schema
    without the string caps a request sends.
    """
    _, grammar, model = _schema_check(monkeypatch, tmp_path)
    argv = ("--checks", "schema", "--model", str(model))
    code, out = _checked(tmp_path, capsys, *argv)
    labels = [label for label, _ in run.summary_schemas()]
    assert code == 0
    counts = {"J1": (3, 5, 7), "JM": (3,), "CG/CT": (3, 5, 7)}
    kinds = [(step, f"Detailed N={n}") for step, asked in counts.items() for n in asked]
    kinds += [(step, "Structured") for step in counts]
    assert len(labels) == 20
    assert set(labels) == {
        f"{step} {kind} {script}" for step, kind in kinds for script in ("cjk", "other")
    }
    caps = model_manager._FIELD_CAPS["other"]
    for kind, label in (("structured", "Structured"), ("detailed", "Detailed N=3")):
        sent = dict(run.summary_schemas())[f"JM {label} other"]
        assert sent == model_manager._json_schema(
            kind, model_manager.MAP_POINT_COUNT, model_manager.MAP_CONCLUSIONS, caps
        )
    for label in labels:
        assert f"schema {label}: 2 rules" in out
    assert len(grammar.converted) == len(labels)
    assert "schema: 20 schemas, 1 bound call, 0 failed" in out

    consolidation = model_manager._consolidation_schema(
        "structured", model_manager.CONCLUSIONS_MAX, caps
    )
    grammar.refused = json.dumps(consolidation)
    code, out = _checked(tmp_path, capsys, *argv)
    assert code == 1
    assert "schema: fail CG/CT Structured other: does not convert (ValueError)" in out
    assert "schema CG/CT Structured other:" not in out
    assert "schema: 20 schemas, 1 bound call, 1 failed" in out


def _points(count: int) -> _Respond:
    def respond(messages: Sequence[Mapping[str, str]], kwargs: Mapping[str, object]) -> str:
        if "response_format" not in kwargs:
            return _default_respond(messages, kwargs)
        point = {"text": "The ferry runs every morning.", "quote": "The ferry runs."}
        return json.dumps({"lead": "A ferry serves the village.", "points": [point] * count})

    return respond


def test_checks_schema_counts_raw_points(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The bound call's points are counted on the raw answer, under a schema of two.

    Catches counting the capped result instead of the raw response: the cap
    would hide a grammar that does not bind.
    """
    pkg, _, model = _schema_check(monkeypatch, tmp_path)
    sent: list[object] = []

    def five(messages: Sequence[Mapping[str, str]], kwargs: Mapping[str, object]) -> str:
        sent.append(kwargs.get("response_format"))
        return _points(5)(messages, kwargs)

    pkg.respond = five
    argv = ("--checks", "schema", "--model", str(model))
    code, out = _checked(tmp_path, capsys, *argv)
    assert code == 1
    assert "asked for 5 points under maxItems 2, the raw answer holds 5" in out
    assert "schema: fail bound call: 5 points under maxItems 2, the grammar does not bind" in out
    schema = cast("dict[str, dict[str, object]]", sent[-1])["schema"]
    caps = model_manager._field_caps("English", run.CHECK_TEXT)
    assert schema == model_manager._json_schema("detailed", 2, model_manager.CONCLUSIONS_MAX, caps)

    pkg.respond = _points(2)
    code, out = _checked(tmp_path, capsys, *argv)
    assert code == 0
    assert "the raw answer holds 2" in out

    pkg.respond = lambda _messages, _kwargs: "no json here"
    code, out = _checked(tmp_path, capsys, *argv)
    assert code == 1
    assert "schema: fail bound call: no usable answer (parse)" in out


def test_checks_schema_without_a_model_runs_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out = _checked(tmp_path, capsys, "--checks", "schema")
    assert code == 2
    assert out == "schema: needs --model <gguf>\n"


def _cut_at_budget(_messages: Sequence[Mapping[str, str]], kwargs: Mapping[str, object]) -> str:
    """A model that runs out of room at the forced budget and ends on its own above it."""
    budget = cast("int", kwargs["max_tokens"])
    return "length" if budget <= run.CUT_SHORT_BUDGET else "stop"


def test_checks_cut_short_patches_the_brief_budget(
    eval_llm: _EvalLLM,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Four Brief runs: the forced budget reaches the model and the cut is flagged on both paths.

    Catches a patch on the wrong name (the model sees 1024 and ``cut_short``
    stays False), and a streamed run that takes the blocking path.
    """
    eval_llm.finish = _cut_at_budget
    received: list[tuple[bool, object]] = []
    answer = eval_llm.create_chat_completion

    def create(
        *, messages: Sequence[Mapping[str, str]], stream: bool = False, **kwargs: object
    ) -> CreateChatCompletionResponse | Iterator[CreateChatCompletionStreamResponse]:
        received.append((stream, kwargs.get("max_tokens")))
        return answer(messages=messages, stream=stream, **kwargs)

    monkeypatch.setattr(eval_llm, "create_chat_completion", create)
    app_budget = model_manager._STEP_OUTPUT_TOKENS["B1", SUMMARY_TYPE_BRIEF]
    code, out = _checked(tmp_path, capsys, "--checks", "cut_short", "--model", str(_gguf(tmp_path)))
    assert code == 0
    forced = run.CUT_SHORT_BUDGET
    assert received == [(False, forced), (True, forced), (False, app_budget), (True, app_budget)]
    for path in ("blocking", "streamed"):
        assert (
            f"cut_short {path} budget {forced}: calls 1, max_tokens [{forced}],"
            " raw ['length'], returned ['length'], cut_short True"
        ) in out
        assert (
            f"cut_short {path} budget {app_budget}: calls 1, max_tokens [{app_budget}],"
            " raw ['stop'], returned ['stop'], cut_short False"
        ) in out
    assert "cut_short: 4 runs, 0 failed" in out
    assert model_manager._STEP_OUTPUT_TOKENS["B1", SUMMARY_TYPE_BRIEF] == app_budget


def test_checks_cut_short_fails_when_finish_reasons_disagree(
    eval_llm: _EvalLLM,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A completion handed back with another finish reason than the model sent fails its run.

    Catches a check that trusts the pipeline's returned reason: the unforced
    runs fail on the comparison alone, since their ``cut_short`` is still right.
    """
    eval_llm.finish = _cut_at_budget
    complete = cast("Callable[..., model_manager._Completion]", model_manager.Summarizer._complete)

    def lose(*args: object, **kwargs: object) -> model_manager._Completion:
        return complete(*args, **kwargs)._replace(finish_reason=None)

    monkeypatch.setattr(model_manager.Summarizer, "_complete", lose)
    code, out = _checked(tmp_path, capsys, "--checks", "cut_short", "--model", str(_gguf(tmp_path)))
    assert code == 1
    app_budget = model_manager._STEP_OUTPUT_TOKENS["B1", SUMMARY_TYPE_BRIEF]
    for path in ("blocking", "streamed"):
        for budget, raw in ((run.CUT_SHORT_BUDGET, "length"), (app_budget, "stop")):
            assert (
                f"cut_short: fail {path} budget {budget}: finish_reason mismatch:"
                f" call 1 raw {raw} returned None"
            ) in out
        assert f"cut_short: fail {path} budget {app_budget}: cut_short" not in out
    assert "cut_short: 4 runs, 4 failed" in out


def test_checks_cut_short_without_a_model_runs_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out = _checked(tmp_path, capsys, "--checks", "cut_short")
    assert code == 2
    assert out == "cut_short: needs --model <gguf>\n"


class _StopCheck(NamedTuple):
    """One ``--checks stop``: the machine and model it meets, and how it must end."""

    code: int
    shown: str
    machine: _Machine = "clear"
    polls: bool = True  # the model polls the abort callback while it reads the prompt
    most_tokens: int | None = None  # the tokenizer never counts more


@pytest.mark.parametrize(
    "check",
    [
        _StopCheck(0, "stop: legs=2 failed=0 calls=5"),
        _StopCheck(1, "stop: legs=2 failed=1 calls=5", polls=False),
        _StopCheck(2, "the Stop input is 2999 tokens, needs 3000", most_tokens=2999),
        _StopCheck(2, "stop: refused, machine=contended: local=1", machine="contended"),
        _StopCheck(2, "stop: refused, machine=unknown: local=0", machine="unknown"),
    ],
    ids=["both pass", "one fails", "short input", "contended", "unknown host"],
)
def test_checks_stop_exit_codes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    check: _StopCheck,
) -> None:
    """0 when both legs pass, 1 when one fails, 2 when nothing was worth measuring.

    Catches: exit 0 on a contended or uncountable machine, whose latency is not
    the app's; a failed leg hidden by the other one's pass; and a short input.
    """
    package = _AbortingPackage()
    fake = _PollingLLM(package)
    tokenize = fake.tokenize

    def capped(text: bytes, **options: bool) -> list[int]:
        return tokenize(text, **options)[: check.most_tokens]

    monkeypatch.setattr(fake, "tokenize", capped)
    _ = _fake_llama(monkeypatch)
    built: list[Path] = []

    def build(build: run.ModelBuild, *, n_ctx: int | None = None) -> run.RunnerModel:
        built.append(build.model)
        return _built(_shell(fake, n_ctx or 8192, llama=package if check.polls else None))

    monkeypatch.setattr(run, "build_summarizer", build)
    monkeypatch.setattr(run, "run_stop_leg", functools.partial(run.run_stop_leg, clock=_Clock()))
    monkeypatch.setattr(run, "CONTENTION_WINDOW_S", 0.0)
    snapshots = _machine_snapshots(check.machine)
    monkeypatch.setattr(run, "snapshot_now", lambda: next(snapshots))
    monkeypatch.setattr(sys, "path", list(sys.path))

    got, out = _checked(tmp_path, capsys, "--checks", "stop", "--model", str(_gguf(tmp_path)))
    assert got == check.code
    assert check.shown in out
    # A refused machine is refused before the load it would have wasted.
    assert len(built) == (1 if check.machine == "clear" else 0)
    assert (fake.completions == 0) == (check.code == 2)
    if check.code != 2:
        prompt = "PASS" if check.polls else "FAIL"
        for line in (
            r"backend=cpu lib_dir=\S+ n_gpu_layers=0 threads=\d+ ",
            rf"leg=prompt .* verdict={prompt} machine=clear ",
            "leg=generation .* verdict=PASS machine=clear ",
        ):
            assert re.search(f"^stop: {line}", out, re.MULTILINE), line


def test_checks_stop_without_a_model_runs_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out = _checked(tmp_path, capsys, "--checks", "stop")
    assert code == 2
    assert out == "stop: needs --model <gguf>\n"
