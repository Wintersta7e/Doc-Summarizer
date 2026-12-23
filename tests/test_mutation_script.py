# SPDX-License-Identifier: MIT
"""``scripts/mutation.py``: which mutants a change selects, and how they score.

mutmut itself is not run here; its summary counts and the package paths are
given, and the score, the name patterns and the threshold check follow from
them. The changed files come from a throwaway git repository.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

import mutation

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

_STATS = {
    "killed": 70,
    "timeout": 5,
    "survived": 20,
    "no_tests": 4,
    "suspicious": 1,
    "segfault": 0,
    "skipped": 3,
    "total": 110,
    "check_was_interrupted_by_user": 0,
}
_PACKAGE = "src/docsummarizer"
_FUNCTION = "def f() -> int:\n    return 1\n"


def test_a_score_counts_killed_and_timed_out_mutants_as_caught() -> None:
    result = mutation.score(_STATS)

    assert result == mutation.Score(caught=75, checked=100)
    assert result.percent == pytest.approx(75)


def test_a_run_with_no_mutant_scores_full() -> None:
    assert mutation.Score(caught=0, checked=0).percent == pytest.approx(100)


def test_patterns_select_each_changed_package_module() -> None:
    paths = [
        f"{_PACKAGE}/ui/bridge.py",
        f"{_PACKAGE}/provenance.py",
        f"{_PACKAGE}/__init__.py",
        f"{_PACKAGE}/ui/qml/App/Main.qml",
        "scripts/check.py",
    ]

    assert mutation.mutant_patterns(paths) == [
        "docsummarizer.x*",
        "docsummarizer.provenance.*",
        "docsummarizer.ui.bridge.*",
    ]


def _git(repo: Path, *args: str) -> None:
    git = shutil.which("git")
    assert git is not None, "git is not on PATH"
    # No hooks: the user's commit hooks have no say over a throwaway repository.
    config = ["-c", "core.hooksPath=/dev/null", "-c", "user.name=Test"]
    config += ["-c", "user.email=test@example.invalid"]
    _ = subprocess.run([git, "-C", str(repo), *config, *args], check=True)


def _commit(repo: Path, files: dict[str, str | None]) -> None:
    """Write (or, for None, delete) ``files`` in ``repo`` and commit them."""
    for name, text in files.items():
        path = repo / name
        if text is None:
            path.unlink()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            _ = path.write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "change")


def test_changed_paths_are_the_package_modules_with_a_function(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _git(tmp_path, "init", "-q")
    _commit(tmp_path, {f"{_PACKAGE}/kept.py": _FUNCTION, f"{_PACKAGE}/gone.py": _FUNCTION})
    _git(tmp_path, "tag", "base")
    _commit(
        tmp_path,
        {
            f"{_PACKAGE}/kept.py": _FUNCTION + "\n\nX = 2\n",
            f"{_PACKAGE}/gone.py": None,
            f"{_PACKAGE}/ui/new.py": "class A:\n    async def g(self) -> None: ...\n",
            f"{_PACKAGE}/__init__.py": '__version__ = "1.0"\n',
            f"{_PACKAGE}/ui/qml/App/Main.qml": "Item {}\n",
            "scripts/tool.py": _FUNCTION,
        },
    )
    monkeypatch.chdir(tmp_path)

    changed = sorted(mutation.changed_paths("base"))

    assert changed == [f"{_PACKAGE}/kept.py", f"{_PACKAGE}/ui/new.py"]


def _nothing_changed(_ref: str) -> list[str]:
    return []


def _no_run(_patterns: object, _children: int) -> None:
    pytest.fail("mutmut ran for a change with no package module")


def _no_mutmut(*_args: str) -> int:
    return 0


def test_a_change_to_no_package_module_passes_without_running(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(mutation, "changed_paths", _nothing_changed)
    monkeypatch.setattr(mutation, "run", _no_run)

    assert mutation.main(["--changed", "HEAD~1"]) == 0
    assert "nothing to mutate" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("caught", "passes"),
    [(mutation.MUTATION_THRESHOLD, True), (mutation.MUTATION_THRESHOLD - 1, False)],
)
def test_the_run_fails_under_the_threshold(
    monkeypatch: pytest.MonkeyPatch, *, caught: int, passes: bool
) -> None:
    def scored(_patterns: object, _children: int) -> mutation.Score:
        return mutation.Score(caught=caught, checked=100)

    monkeypatch.setattr(mutation, "run", scored)
    monkeypatch.setattr(mutation, "_mutmut", _no_mutmut)

    assert (mutation.main(["--all"]) == 0) is passes


def test_a_failed_mutmut_run_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def failed(_patterns: object, _children: int) -> None:
        return None

    monkeypatch.setattr(mutation, "run", failed)

    assert mutation.main(["--all"]) == 1


# What one 4-core runner job needs, in minutes, for each module a push tests.
_PUSH_MINUTES = {
    f"{_PACKAGE}/document_parser.py": 29,
    f"{_PACKAGE}/io_helpers.py": 33,
    f"{_PACKAGE}/language.py": 17,
    f"{_PACKAGE}/model_files.py": 24,
    f"{_PACKAGE}/native.py": 35,
    f"{_PACKAGE}/paths.py": 24,
    f"{_PACKAGE}/provenance.py": 22,
    f"{_PACKAGE}/selftest.py": 14,
    f"{_PACKAGE}/ui/app.py": 33,
    f"{_PACKAGE}/ui/fonts.py": 22,
    f"{_PACKAGE}/ui/issues.py": 30,
    f"{_PACKAGE}/ui/workers.py": 27,
}


@pytest.fixture
def summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """GitHub's job summary file, of the test's own even on a runner."""
    path = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(path))
    return path


def _left(paths: Iterable[str]) -> str:
    return "".join(f"- {path}: left to the weekly run\n" for path in paths)


def test_a_push_changing_the_whole_package_names_the_modules_it_leaves(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    summary: Path,
) -> None:
    """Every module with a function is tested on a push or named as left, never both.

    A new module turns this red until someone has said which of the two it is.
    """
    source = Path(__file__).resolve().parents[1]
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _commit(repo, {"README.md": ""})
    _git(repo, "tag", "base")
    files = (source / _PACKAGE).rglob("*.py")
    _commit(repo, {f.relative_to(source).as_posix(): f.read_text(encoding="utf-8") for f in files})
    monkeypatch.chdir(repo)
    monkeypatch.setattr(mutation, "run", _no_run)

    assert mutation.main(["--modules", "base"]) == 0

    printed = capsys.readouterr()
    assert json.loads(printed.out) == sorted(_PUSH_MINUTES)
    assert printed.err == _left(sorted(mutation.WEEKLY_ONLY))
    assert summary.read_text(encoding="utf-8") == printed.err
    assert max(_PUSH_MINUTES.values()) <= 35


def test_a_push_names_the_modules_past_its_last_job(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], summary: Path
) -> None:
    big = f"{_PACKAGE}/hardware.py"
    small = [f"{_PACKAGE}/m{number:02}.py" for number in range(mutation.PUSH_JOBS + 2)]

    def changed(ref: str) -> list[str]:
        assert ref == "base"
        return [big, *small]

    monkeypatch.setattr(mutation, "changed_paths", changed)

    assert mutation.main(["--modules", "base"]) == 0
    printed = capsys.readouterr()
    assert json.loads(printed.out) == small[:12]
    assert printed.err == summary.read_text(encoding="utf-8") == _left([big, *small[12:]])


def test_a_push_that_leaves_nothing_says_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setattr(mutation, "changed_paths", _nothing_changed)

    assert mutation.main(["--modules", "base"]) == 0
    assert capsys.readouterr() == ("[]\n", "")


_NAMES = [f"docsummarizer.hardware.x_f__mutmut_{number}" for number in range(1, 5)]
_NAMES.append("docsummarizer.paths.x_g__mutmut_1")


def _fake_mutmut(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Stand in for mutmut, five mutants in two modules; return the names each run was given.

    One mutant of each run survives.
    """
    runs: list[list[str]] = []

    def mutmut(*args: str) -> int:
        work = Path("mutants")
        if args[0] == "export-cicd-stats":
            counts = dict.fromkeys(_STATS, 0) | {"killed": len(runs[-1]) - 1, "survived": 1}
            _ = (work / "mutmut-cicd-stats.json").write_text(json.dumps(counts), encoding="utf-8")
            return 0
        runs.append(list(args[3:]))
        for module, names in (("hardware", _NAMES[:4]), ("paths", _NAMES[4:])):
            meta = work / _PACKAGE / f"{module}.py.meta"
            meta.parent.mkdir(parents=True, exist_ok=True)
            text = json.dumps({"exit_code_by_key": dict.fromkeys(names)})
            _ = meta.write_text(text, encoding="utf-8")
        return 0 if set(runs[-1]) <= set(_NAMES) else 1

    monkeypatch.setattr(mutation, "_mutmut", mutmut)
    monkeypatch.setattr(mutation, "_limit_memory", lambda: None)
    return runs


def test_the_shards_are_judged_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The second shard alone, 1 of 2 caught, is under the floor; the package is not."""
    monkeypatch.chdir(tmp_path)
    runs = _fake_mutmut(monkeypatch)
    (tmp_path / "counts").mkdir()

    for index in (1, 2):
        assert mutation.main(["--shard", f"{index}/2"]) == 0
        _ = Path("mutants/shard-counts.json").rename(f"counts/{index}.json")

    # Each shard maps the tests first; between them they run every mutant once.
    assert runs[1::2] == [_NAMES[0::2], _NAMES[1::2]]
    monkeypatch.setattr(mutation, "MUTATION_THRESHOLD", 60)
    assert mutation.main(["--judge", "counts"]) == 0
    assert "60.0% (3 of 5 caught)" in capsys.readouterr().out
    monkeypatch.setattr(mutation, "MUTATION_THRESHOLD", 61)
    assert mutation.main(["--judge", "counts"]) == 1


def test_a_shard_that_drew_no_mutant_does_not_run_them_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    runs = _fake_mutmut(monkeypatch)

    assert mutation.main(["--shard", "6/6"]) == 1
    assert len(runs) == 1


def test_a_shard_mutmut_fails_leaves_no_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _ = _fake_mutmut(monkeypatch)
    fake = mutation.run

    def second_fails(
        patterns: Sequence[str], children: int, *, fresh: bool = True
    ) -> mutation.Score | None:
        result = fake(patterns, children, fresh=fresh)
        return result if fresh else None

    monkeypatch.setattr(mutation, "run", second_fails)

    assert mutation.main(["--shard", "1/2"]) == 1
    assert not Path("mutants/shard-counts.json").exists()


@pytest.mark.parametrize(
    ("ran", "passes"),
    [([5, 5], True), ([5], False), ([5, 4], False), ([], False)],
    ids=["whole", "a shard missing", "a mutant not run", "nothing"],
)
def test_the_judge_passes_only_a_whole_run(tmp_path: Path, ran: list[int], *, passes: bool) -> None:
    for index, checked in enumerate(ran):
        counts = {"shards": 2, "mutants": 10, "caught": checked, "checked": checked}
        _ = (tmp_path / f"{index}.json").write_text(json.dumps(counts), encoding="utf-8")

    assert (mutation.main(["--judge", str(tmp_path)]) == 0) is passes


def test_module_runs_that_module_on_the_children_asked_for(monkeypatch: pytest.MonkeyPatch) -> None:
    runs: list[tuple[list[str], int]] = []

    def scored(patterns: Sequence[str], children: int) -> mutation.Score:
        runs.append((list(patterns), children))
        return mutation.Score(caught=1, checked=1)

    monkeypatch.setattr(mutation, "run", scored)

    assert mutation.main(["--module", f"{_PACKAGE}/hardware.py", "--max-children", "4"]) == 0
    assert runs == [(["docsummarizer.hardware.*"], 4)]


def test_a_module_outside_the_package_is_refused(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(mutation, "run", _no_run)

    with pytest.raises(SystemExit) as refused:
        _ = mutation.main(["--module", "scripts/check.py"])

    assert refused.value.code == 2
    assert f"scripts/check.py is not a Python module under {_PACKAGE}" in capsys.readouterr().err


@pytest.mark.parametrize(("cores", "children"), [(8, 4), (1, 1), (None, 1)])
def test_children_default_to_half_the_cores(
    monkeypatch: pytest.MonkeyPatch, cores: int | None, children: int
) -> None:
    asked: list[int] = []

    def scored(_patterns: object, count: int) -> mutation.Score:
        asked.append(count)
        return mutation.Score(caught=1, checked=1)

    monkeypatch.setattr(os, "cpu_count", lambda: cores)
    monkeypatch.setattr(mutation, "run", scored)

    assert mutation.main(["--all"]) == 0
    assert asked == [children]
