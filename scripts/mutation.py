# SPDX-License-Identifier: MIT
"""Mutation testing: run mutmut over the package and hold its score to a floor.

``--changed <ref>`` runs the mutants in the package modules changed since the
merge base of ``<ref>`` and ``HEAD``; ``--module <path>`` runs one module's;
``--all`` runs every mutant. Each run starts from a fresh ``mutants/`` copy, so
no result from an earlier run counts, and the score is printed:

    caught / checked

A mutant is caught when a test fails on it or it times out. Checked is every
mutant mutmut ran; a mutant no test reaches counts as checked and not caught.
The script fails when the score is under ``MUTATION_THRESHOLD`` percent, and
then lists the survivors. The threshold only ever goes up.

``--modules <ref>`` runs nothing: it prints as a JSON list the changed modules
CI tests on a push, one ``--module`` job each, and names the ones left to the
weekly run (``WEEKLY_ONLY``, and any past ``PUSH_JOBS``) in the log and summary.

The weekly run is split: ``--shard I/N`` runs every Nth mutant from the Ith on
and leaves its counts in ``mutants/shard-counts.json``; ``--judge <dir>`` holds
the sum of all shards' counts to the floor, and fails when one is missing.
``--max-children`` sets how many mutants run at once; half the cores by default.

Usage:
    python scripts/mutation.py --changed <ref> | --module <path> | --all
    python scripts/mutation.py --modules <ref>
    python scripts/mutation.py --shard <i>/<n> | --judge <dir>
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

# The score of a full run, rounded down; raise it, never lower it. Measured
# 67.8 % (2250 of 3321 caught) over the whole package in 25 minutes.
MUTATION_THRESHOLD = 67
_PACKAGE = "src/docsummarizer"
_WORK_DIR = Path("mutants")
_STATS = _WORK_DIR / "mutmut-cicd-stats.json"
_SHARD_COUNTS = _WORK_DIR / "shard-counts.json"
_FAILED = "mutmut failed; its output is above"
# Each needs more than 35 minutes of a 4-core runner, and nobody waits longer for a push.
WEEKLY_ONLY = {
    f"{_PACKAGE}/acquisition.py",
    f"{_PACKAGE}/cli.py",
    f"{_PACKAGE}/gguf.py",
    f"{_PACKAGE}/hardware.py",
    f"{_PACKAGE}/logger.py",
    f"{_PACKAGE}/model_manager.py",
    f"{_PACKAGE}/non_thinking.py",
    f"{_PACKAGE}/settings.py",
    f"{_PACKAGE}/ui/bridge.py",
}
# The most modules a push tests: GitHub runs 20 jobs at once, and the other checks need some.
PUSH_JOBS = 12
# The mutmut summary's counts of mutants it ran, by outcome.
_CAUGHT = ("killed", "timeout")
_NOT_CAUGHT = ("survived", "no_tests", "suspicious", "segfault")
_PERCENT = 100
# Each process's data limit during a run. A mutant can turn a loop into one
# that allocates without end; under the limit it dies with MemoryError, a
# failing test, instead of taking the machine's memory (an uncapped full run
# went past 16 GB).
_DATA_LIMIT_BYTES = 4 * 1024**3


@dataclass(frozen=True)
class Score:
    """How many of the mutants run were caught."""

    caught: int
    checked: int

    @property
    def percent(self) -> float:
        """The share caught, 0 to 100; 100 when nothing was run."""
        return _PERCENT * self.caught / self.checked if self.checked else float(_PERCENT)


def score(stats: Mapping[str, int]) -> Score:
    """The score of a mutmut summary (``mutmut export-cicd-stats``'s counts)."""
    caught = sum(stats[key] for key in _CAUGHT)
    return Score(caught=caught, checked=caught + sum(stats[key] for key in _NOT_CAUGHT))


def mutant_patterns(paths: Iterable[str]) -> list[str]:
    """Mutmut name patterns selecting the mutants of the package files ``paths``.

    Returns:
        One pattern per Python file under the package, in path order.
    """
    patterns: list[str] = []
    for path in sorted(paths):
        file = Path(path)
        if file.suffix != ".py" or not file.is_relative_to(_PACKAGE):
            continue
        module = ".".join(file.relative_to("src").with_suffix("").parts)
        # A package's mutants are named after the package, and every mutated
        # function's name starts with `x`; no module here does.
        if file.stem == "__init__":
            module = module.removesuffix(".__init__") + ".x"
        else:
            module += "."
        patterns.append(f"{module}*")
    return patterns


def _git(*args: str) -> str:
    git = shutil.which("git")
    if git is None:
        msg = "git is not on PATH"
        raise SystemExit(msg)
    return subprocess.run(
        [git, *args], check=True, capture_output=True, text=True, encoding="utf-8"
    ).stdout


def _defines_a_function(path: Path) -> bool:
    # mutmut mutates only inside functions, and stops when a name pattern
    # selects no mutant (a module of constants, such as the version's).
    lines = path.read_text(encoding="utf-8").splitlines()
    return any(line.lstrip().startswith(("def ", "async def ")) for line in lines)


def changed_paths(ref: str) -> list[str]:
    """The package's Python files changed since the merge base of ``ref`` and ``HEAD``.

    Returns:
        Their paths from the repository root, each holding a function; deleted
        files are left out.
    """
    base = _git("merge-base", ref, "HEAD").strip()
    names = _git("diff", "--name-only", "--diff-filter=d", base, "HEAD", "--", f"{_PACKAGE}/*.py")
    return [name for name in names.splitlines() if _defines_a_function(Path(name))]


def push_modules(paths: Sequence[str]) -> list[str]:
    """The modules of ``paths`` a push tests; the others are named in the log and job summary."""
    chosen = [path for path in paths if path not in WEEKLY_ONLY][:PUSH_JOBS]
    left = "".join(f"- {path}: left to the weekly run\n" for path in paths if path not in chosen)
    print(left, end="", file=sys.stderr)
    summary = Path(os.environ.get("GITHUB_STEP_SUMMARY", os.devnull))
    with summary.open("a", encoding="utf-8") as file:
        _ = file.write(left)
    return chosen


def _mutmut(*args: str) -> int:
    return subprocess.run([sys.executable, "-m", "mutmut", *args], check=False).returncode


if sys.platform == "win32":

    def _limit_memory() -> None:
        """Nothing to do: Windows has no per-process data limit, and mutmut does not run there."""

else:
    import resource

    def _limit_memory() -> None:
        """Hold this process, and every process it starts, to ``_DATA_LIMIT_BYTES`` of data."""
        resource.setrlimit(resource.RLIMIT_DATA, (_DATA_LIMIT_BYTES, _DATA_LIMIT_BYTES))


def run(patterns: Sequence[str], children: int, *, fresh: bool = True) -> Score | None:
    """Run the mutants ``patterns`` select (all when empty), ``children`` at once.

    Returns:
        Their score, or None when mutmut itself failed.
    """
    if fresh:
        shutil.rmtree(_WORK_DIR, ignore_errors=True)
    _limit_memory()
    if _mutmut("run", "--max-children", str(children), *patterns) != 0:
        return None
    if _mutmut("export-cicd-stats") != 0:
        return None
    return score(cast("dict[str, int]", json.loads(_STATS.read_text(encoding="utf-8"))))


def run_shard(shard: str, children: int) -> int:
    """Run the mutants of ``shard`` (``I/N``) and leave their counts for the judge.

    Returns:
        0 when mutmut ran them, whatever their score, 1 otherwise.
    """
    index, count = map(int, shard.split("/"))
    # The names exist once mutmut has generated the mutants, which it does only
    # in a run. This one maps the tests too, and the second run reads that map.
    print("mapping the tests; mutmut then stops, as told, at 'nothing matches'", flush=True)
    _ = run(["docsummarizer.no_such_mutant*"], children)
    names: list[str] = []
    for meta in (_WORK_DIR / _PACKAGE).rglob("*.meta"):
        data = cast("dict[str, dict[str, object]]", json.loads(meta.read_text(encoding="utf-8")))
        names.extend(data["exit_code_by_key"])
    # Neighbours, which cost alike, go to different shards.
    chosen = sorted(names)[index - 1 :: count]
    # Without a name mutmut would run every mutant there is.
    result = run(chosen, children, fresh=False) if chosen else None
    if result is None:
        print(_FAILED)
        return 1
    counts = {"shards": count, "mutants": len(names), **asdict(result)}
    _ = _SHARD_COUNTS.write_text(json.dumps(counts), encoding="utf-8")
    print(f"shard {shard}: {result.caught} of {result.checked} caught")
    return 0


def judge(folder: Path) -> int:
    """Hold the shards whose counts lie in ``folder``, together, to the threshold.

    Returns:
        0 when none is missing and they reach ``MUTATION_THRESHOLD``, 1 otherwise.
    """
    files = folder.rglob("*.json")
    parts = [cast("dict[str, int]", json.loads(f.read_text(encoding="utf-8"))) for f in files]
    whole = Score(sum(part["caught"] for part in parts), sum(part["checked"] for part in parts))
    if not parts or (len(parts), whole.checked) != (parts[0]["shards"], parts[0]["mutants"]):
        print(f"incomplete: {len(parts)} shards ran {whole.checked} mutants")
        return 1
    return _verdict(whole)


def _verdict(result: Score) -> int:
    print(
        f"mutation score {result.percent:.1f}% ({result.caught} of {result.checked} caught); "
        f"threshold {MUTATION_THRESHOLD}%"
    )
    return 0 if result.percent >= MUTATION_THRESHOLD else 1


def main(argv: Sequence[str] | None = None) -> int:
    """Run or judge the selected mutants, or list the modules a push tests.

    Returns:
        0 when the score, if there is one, reaches ``MUTATION_THRESHOLD``, 1 otherwise.
    """
    parser = argparse.ArgumentParser(description="Run mutation testing and check its score.")
    which = parser.add_mutually_exclusive_group(required=True)
    _ = which.add_argument("--changed", metavar="REF", help="only modules changed since REF")
    _ = which.add_argument("--module", metavar="PATH", help="only the package module PATH")
    _ = which.add_argument("--all", action="store_true", help="every mutant")
    _ = which.add_argument(
        "--modules", metavar="REF", help="print the changed modules a push tests; run nothing"
    )
    _ = which.add_argument("--shard", metavar="I/N", help="the I-th of N parts of all mutants")
    _ = which.add_argument("--judge", metavar="DIR", type=Path, help="score the shards in DIR")
    # Half the cores by default: the machine stays usable while the run goes on.
    _ = parser.add_argument(
        "--max-children",
        type=int,
        default=max(1, (os.cpu_count() or 2) // 2),
        help="mutants run at once",
    )
    args = parser.parse_args(argv)
    listed = cast("str | None", args.modules)
    if listed is not None:
        print(json.dumps(push_modules(changed_paths(listed))))
        return 0
    folder = cast("Path | None", args.judge)
    if folder is not None:
        return judge(folder)
    children = cast("int", args.max_children)
    shard = cast("str | None", args.shard)
    if shard is not None:
        return run_shard(shard, children)
    changed = cast("str | None", args.changed)
    module = cast("str | None", args.module)
    patterns: list[str] = []
    if changed is not None:
        patterns = mutant_patterns(changed_paths(changed))
        if not patterns:
            print(f"no package module changed since {changed}: nothing to mutate")
            return 0
    elif module is not None:
        patterns = mutant_patterns([module])
        if not patterns:
            parser.error(f"{module} is not a Python module under {_PACKAGE}")
    result = run(patterns, children)
    if result is None:
        print(_FAILED)
        return 1
    verdict = _verdict(result)
    if verdict != 0:
        _ = _mutmut("results")
    return verdict


if __name__ == "__main__":
    sys.exit(main())
