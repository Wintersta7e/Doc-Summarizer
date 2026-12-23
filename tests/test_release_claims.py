# SPDX-License-Identifier: MIT
"""Published claims the repo must keep true.

Each test reads tracked files as they stand in the working tree, logs what it
scanned and fails when it scanned nothing. Phrases match whitespace-insensitively,
so re-wrapping a line cannot hide one.
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import math
import re
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, cast

from packaging.markers import Marker

import check_binary
import release_gate
import stage_native
from docsummarizer.acquisition import DISK_HEADROOM_BYTES
from docsummarizer.model_manager import CATALOG

_LOG = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Sequence

_ROOT = Path(__file__).resolve().parents[1]
_SELF = Path(__file__).resolve().relative_to(_ROOT).as_posix()

_REMOVED_FILES = ("setup_and_run.sh", "setup_and_run.bat", "requirements.lock")
_REMOVED_FILE_REF = re.compile(rb"setup_and_run|requirements\.lock", re.IGNORECASE)
# Phrases of the removed lockfile section only: a hash-locked requirements file
# for release builds may be documented with the same tool and the same word.
# A comment may wrap mid-phrase ("the setup" / "# scripts"), so these span a "#".
_PYPROJECT_STALE = (
    re.compile(r"setup\s*(#\s*)?scripts", re.IGNORECASE),
    re.compile(r"narrow\s*(#\s*)?matrix", re.IGNORECASE),
)


def _read(rel: str) -> str:
    """Return a repo file's text, logging it as scanned; an empty file fails."""
    text = (_ROOT / rel).read_text(encoding="utf-8")
    _LOG.info("scanned %s: %s lines", rel, len(text.splitlines()))
    assert text.strip(), f"{rel} is empty"
    return text


def _flat(text: str) -> str:
    """Collapse whitespace runs to one space."""
    return " ".join(text.split())


def _hits(text: str, phrases: Sequence[str]) -> list[str]:
    """Return the phrases that occur in *text*, ignoring case and line wraps."""
    flat = _flat(text).casefold()
    return [phrase for phrase in phrases if _flat(phrase).casefold() in flat]


def _tracked_files() -> list[str]:
    """Return every path git tracks, logging the count; none listed fails."""
    git = shutil.which("git")
    assert git is not None, "git is not on PATH"
    listing = subprocess.run(
        [git, "ls-files", "-z"],
        cwd=_ROOT,
        capture_output=True,
        check=True,
    ).stdout
    paths = [rel for rel in listing.decode("utf-8").split("\0") if rel]
    _LOG.info("tracked files: %s", len(paths))
    assert paths, "git ls-files listed 0 files"
    return paths


def test_shebang_files_are_executable_in_git() -> None:
    """A tracked file starts with ``#!`` exactly when git records it executable.

    Reads git's own modes, not the disk's: ruff skips its shebang checks under WSL,
    where every file on a Windows mount reads as executable, so only CI saw them.
    """
    git = shutil.which("git")
    assert git is not None, "git is not on PATH"
    listing = subprocess.run(
        [git, "ls-files", "-s", "-z"],
        cwd=_ROOT,
        capture_output=True,
        check=True,
    ).stdout
    entries = [entry.split("\t", 1) for entry in listing.decode("utf-8").split("\0") if entry]
    mismatched: list[str] = []
    for meta, rel in entries:
        path = _ROOT / rel
        if not path.is_file():
            continue
        with path.open("rb") as handle:
            shebang = handle.read(2) == b"#!"
        if shebang != meta.startswith("100755"):
            mismatched.append(f"{rel} ({meta.split()[0]}, shebang={shebang})")
    _LOG.info("checked %s tracked files for shebang/mode agreement", len(entries))
    assert entries, "git ls-files listed 0 files"
    assert mismatched == []


def test_setup_scripts_and_lockfile_are_gone() -> None:
    """The setup scripts and the lockfile are gone, and no tracked file names them.

    Restoring any of the three files, or any line naming one (such as
    ``pip install -r requirements.lock``), fails this test.
    """
    tracked = _tracked_files()
    present = [name for name in _REMOVED_FILES if name in tracked or (_ROOT / name).exists()]
    scanned = [rel for rel in tracked if rel != _SELF and (_ROOT / rel).is_file()]
    refs = [
        f"{rel}:{number}"
        for rel in scanned
        for number, line in enumerate((_ROOT / rel).read_bytes().splitlines(), start=1)
        if _REMOVED_FILE_REF.search(line)
    ]
    _LOG.info("files scanned: %s", len(scanned))
    _LOG.info("references found: %s", refs)
    assert scanned, "scanned 0 files"
    assert not present, f"still present: {present}"
    assert not refs, f"still referenced: {refs}"


def test_pyproject_names_no_setup_scripts() -> None:
    """pyproject.toml no longer sends users to the setup scripts.

    Restoring the old ``runtime`` comment fails this test, even wrapped across two
    comment lines, and so does its stale "narrow matrix" wheel claim.
    """
    text = _read("pyproject.toml")
    hits = [match.group(0) for pattern in _PYPROJECT_STALE for match in pattern.finditer(text)]
    assert not hits, f"stale claims in pyproject.toml: {hits}"


_README_TIMINGS = (
    "Approximate CPU timings",
    "Approx. CPU time",
    "A CUDA build is several times faster",
)


def test_readme_names_no_macos() -> None:
    """README's platform badge and System Requirements OS row name no macOS.

    Restoring ``macOS`` to either line fails this test, and deleting the badge or
    the row instead fails its locator (0 found).
    """
    lines = _read("README.md").splitlines()
    badges = [line for line in lines if "img.shields.io/badge/platform-" in line]
    os_rows = [line for line in lines if line.startswith("| OS |")]
    _LOG.info("platform badges: %s; OS rows: %s", len(badges), len(os_rows))
    assert len(badges) == 1, f"expected one platform badge, found {len(badges)}"
    assert len(os_rows) == 1, f"expected one OS row, found {len(os_rows)}"
    macos = [line for line in badges + os_rows if "macos" in line.casefold()]
    assert not macos, f"README still names macOS: {macos}"


def test_readme_has_no_unsourced_timings() -> None:
    """README carries no CPU timing table and no CUDA speed claim.

    Restoring the "Approx. CPU time" table, its lead-in sentence or "A CUDA build
    is several times faster" fails this test.
    """
    hits = _hits(_read("README.md"), _README_TIMINGS)
    assert not hits, f"unsourced timings still in README: {hits}"


_LONG_DOC_CLAIM = (
    "Each part is summarized and the results are combined, so nothing is cut off.",
    "If a part could not be summarized, the app says so.",
)
_OLD_LONG_DOC_CLAIMS = (
    "so the whole document is considered",
    "instead of a hard truncation cap",
)


def test_long_document_claim_narrowed() -> None:
    """AC-P1-9-24: README says every part is read and a failed part is reported.

    Dropping either half, or restoring either v2.0.1 sentence, fails this test.
    """
    readme = _read("README.md")
    assert _hits(readme, _LONG_DOC_CLAIM) == list(_LONG_DOC_CLAIM)
    old = _hits(readme, _OLD_LONG_DOC_CLAIMS)
    assert not old, f"old claims still in README: {old}"


_REASONING_CLAIMS = (
    "turns off a model's reasoning mode where the model's chat template allows it",
    "checks every answer for leaked reasoning",
    "Model files you add yourself are not tested by DocSummarizer.",
)
_THINKING = re.compile(r"think|reason", re.IGNORECASE)


def test_model_section_states_enforcement_limits() -> None:
    """AC-P1-4-21: README limits what it says about reasoning and about added files.

    Dropping "where the model's chat template allows it", the leak check or the
    untested-files sentence fails this test, and so does a paragraph that
    guarantees anything about thinking or reasoning.
    """
    readme = _read("README.md")
    assert _hits(readme, _REASONING_CLAIMS) == list(_REASONING_CLAIMS)
    guarantees = [
        _flat(paragraph)
        for paragraph in re.split(r"\n\s*\n", readme)
        if "guarantee" in paragraph.casefold() and _THINKING.search(paragraph)
    ]
    assert not guarantees, f"README guarantees a model's behaviour: {guarantees}"


_CLI_VIA_SOURCE_CLAIMS = (
    "There is a desktop app and a command line. The command line needs a source install.",
    "The downloaded executable runs only the desktop app.",
)


def test_readme_says_cli_comes_with_source_install() -> None:
    """README sends command-line users to the source install, not to the download.

    Restoring the v2.0.1 feature line, which offers both without saying where the
    command line comes from, fails this test.
    """
    readme = _read("README.md")
    assert _hits(readme, _CLI_VIA_SOURCE_CLAIMS) == list(_CLI_VIA_SOURCE_CLAIMS)


U3_GPU_SENTENCE = (
    "GPU acceleration tested on NVIDIA; other Vulkan GPUs expected to work; "
    "CPU fallback is automatic"
)
SSE42_SENTENCE = (
    "The portable executables run on any x86-64 CPU with SSE4.2; "
    "a CPU without AVX2 runs a slower compatibility mode."
)
RETIRED_GPU_CLAIMS = ("CPU-only", "CUDA", "build-from-source option")
LINUX_CPU_ONLY_CLAUSE = "The Linux executable has no GPU path and runs on the processor only."
# The clause, the diagram's Vulkan branch, and the libraries in the built file.
_LINUX_CPU_ONLY_CLAIMS = (LINUX_CPU_ONLY_CLAUSE, '"yes (Windows only)"', "on Linux two")


def test_u3_gpu_sentence_verbatim() -> None:
    """README says once, word for word, what GPU support was tested and which CPUs run the app.

    Rewording either sentence, dropping it or saying it twice fails this test.
    """
    readme = _flat(_read("README.md"))
    counts = {
        sentence: readme.count(sentence) for sentence in (f"{U3_GPU_SENTENCE}.", SSE42_SENTENCE)
    }
    _LOG.info("%s", counts)
    assert set(counts.values()) == {1}, counts


def test_retired_cpu_only_and_cuda_claims_absent() -> None:
    """README no longer says the executables are CPU-only or a GPU needs a source build.

    Restoring any v2.0.1 line that says so fails this test.
    """
    hits = _hits(_read("README.md"), RETIRED_GPU_CLAIMS)
    assert not hits, f"retired claims still in README: {hits}"


def test_cpu_row_states_sse42_floor() -> None:
    """The System Requirements CPU row names the executables' floor and the source install's.

    Dropping SSE4.2 or AVX2 from its minimum cell fails this test, and so does
    deleting the row.
    """
    rows = [line for line in _read("README.md").splitlines() if line.startswith("| CPU |")]
    assert len(rows) == 1, f"expected one CPU row, found {rows}"
    minimum = rows[0].split("|")[2].strip()
    _LOG.info("CPU minimum: %s", minimum)
    assert _hits(minimum, ("SSE4.2", "AVX2")) == ["SSE4.2", "AVX2"]


def test_linux_clause_matches_manifest() -> None:
    """README denies Linux a GPU path exactly while the Linux build ships no Vulkan library.

    Flipping ``linux_vulkan`` in ``native-libs.json`` fails this test until README's
    clause, its diagram and its list of bundled libraries follow.
    """
    manifest = cast("dict[str, object]", json.loads(_read("native-libs.json")))
    ships_vulkan = manifest["linux_vulkan"]
    assert isinstance(ships_vulkan, bool)
    hits = _hits(_read("README.md"), _LINUX_CPU_ONLY_CLAIMS)
    _LOG.info("linux_vulkan=%s claims: %s", ships_vulkan, hits)
    assert hits == ([] if ships_vulkan else list(_LINUX_CPU_ONLY_CLAIMS))


_GLIBC_FLOOR = re.compile(r"2\.\d+")


def test_readme_states_glibc_floor() -> None:
    """README states one glibc floor, and the image the release is built on can keep it.

    Removing the floor, writing it in a form the release gate cannot read, stating
    a second one, or raising it above ``GLIBC_TARGET`` fails this test.
    """
    floor = release_gate.readme_glibc_floor(_read("README.md"))
    _LOG.info("glibc floor: %s; build target: %s", floor, release_gate.GLIBC_TARGET)
    assert floor is not None, "README states no glibc floor, or more than one"
    assert _GLIBC_FLOOR.fullmatch(floor), f"not a glibc version: {floor}"
    assert tuple(int(part) for part in floor.split(".")) <= release_gate.GLIBC_TARGET


# What the one-file executable unpacks into the temporary folder at each start, measured
# on a running release-shaped Linux build; the Windows archive holds 210,197,283 bytes.
ONEFILE_EXTRACTION_BYTES = 273_837_510
_STORAGE_CELL = re.compile(r"\| (\d+) GB free ")


def test_storage_row_covers_largest_model_and_asset() -> None:
    """The Storage row's minimum is what a first run needs, rounded up to whole GB.

    The need is the largest catalog model, the space its download must leave free,
    the largest executable in budget and what that unpacks. A catalog entry grown
    past the stated storage or a changed minimum cell fails this test, and so does
    deleting the row.
    """
    rows = [line for line in _read("README.md").splitlines() if line.startswith("| Storage |")]
    assert len(rows) == 1, f"expected one Storage row, found {rows}"
    cells = [int(cell) for cell in cast("list[str]", _STORAGE_CELL.findall(rows[0]))]
    sizes = [entry.size_bytes for entry in CATALOG if not entry.retired]
    assert sizes, "the catalog offers no model"
    executable = max(check_binary.max_bytes(platform) for platform in check_binary.MEASURED_BYTES)
    need = max(sizes) + DISK_HEADROOM_BYTES + executable + ONEFILE_EXTRACTION_BYTES
    _LOG.info("model=%s executable=%s need=%s cells=%s", max(sizes), executable, need, cells)
    minimum, recommended = cells
    assert minimum == math.ceil(need / 10**9), f"README says {minimum} GB, a run needs {need} bytes"
    assert recommended >= minimum


_VULKAN_INSTALL = (
    "python -m pip install --no-deps --force-reinstall "
    '"$(python scripts/stage_native.py --print-wheel vulkan)"'
)


def test_readme_says_what_gpu_needs_in_a_source_install() -> None:
    """README names the command that makes ``--gpu`` work in a source install.

    The documented install brings the processor-only library, on which ``--gpu``
    always refuses; dropping the command fails this test.
    """
    assert _hits(_read("README.md"), (_VULKAN_INSTALL,)) == [_VULKAN_INSTALL]


# The Python the release is built with (release.yml).
_RELEASE_PYTHON = {"python_version": "3.12", "python_full_version": "3.12.10"}
_RELEASE_PIN = re.compile(r"^([a-z0-9.-]+)==([^ ;\\]+)", re.MULTILINE)


def test_release_lock_ships_what_ci_tests() -> None:
    """A package both lock files name has one version: the download ships what CI tested.

    Compiling the release lock without ``uv.lock``'s versions as constraints takes
    the newest ones and fails this test, and so does updating ``uv.lock`` alone.
    A version ``uv.lock`` holds for another Python only does not count as tested.
    """
    tested: dict[str, set[str]] = {}
    locked = cast("dict[str, list[dict[str, object]]]", tomllib.loads(_read("uv.lock")))
    for package in locked["package"]:
        markers = cast("list[str]", package.get("resolution-markers", []))
        if not markers or any(Marker(marker).evaluate(_RELEASE_PYTHON) for marker in markers):
            tested.setdefault(str(package["name"]), set()).add(str(package.get("version")))
    shipped = cast("list[tuple[str, str]]", _RELEASE_PIN.findall(_read("release-requirements.txt")))
    shared = [(name, version) for name, version in shipped if name in tested]
    _LOG.info("tested: %s, shipped: %s, both: %s", len(tested), len(shipped), len(shared))
    assert shared, "the lock files share no package"
    moved = [
        f"{name}: ships {version}, CI tests {', '.join(sorted(tested[name]))}"
        for name, version in shared
        if version not in tested[name]
    ]
    assert not moved, moved


_PRE_COMMIT = ".pre-commit-config.yaml"
_TYPES_HOOK_ID = re.compile(r"^\s*-\s*id:\s*basedpyright\s*$", re.MULTILINE)


def test_qt_licence_texts_are_the_published_ones() -> None:
    """Catches an edited or cut licence text: the build copies these two into the notices.

    The hashes are those of the texts with Unix line ends; a Windows checkout may
    hold others.
    """
    published = {
        "LGPL-3.txt": "e3a994d82e644b03a792a930f574002658412f62407f5fee083f2555c5f23118",
        "GPL-3.txt": "3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986",
    }
    found = {
        path.name: hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()
        for path in stage_native.QT_LICENCES.iterdir()
    }
    _LOG.info("%s: %s", stage_native.QT_LICENCES, found)
    assert found == published


def test_spec_adds_the_system_notices_to_a_linux_build() -> None:
    """Catches a spec that no longer writes the notices of the build machine's libraries.

    ``write_notices`` starts the file anew, so the call belongs after it, and a
    Windows build has no package record to read.
    """
    tree = ast.parse(_read("DocSummarizer.spec"))
    statements = [ast.unparse(node) for node in tree.body]
    writes = [i for i, text in enumerate(statements) if text.startswith("write_notices(")]
    _LOG.info("%d statements; write_notices at %s", len(statements), writes)
    assert len(writes) == 1
    call = "add_system_notices(a.binaries, native_root, notices)"
    assert f"if HOST_PLATFORM == 'linux':\n    {call}" in statements[writes[0] + 1 :]


def test_spec_leaves_unused_qt_out_before_the_notices() -> None:
    """Catches a spec that bundles all of Qt, or writes notices for the parts it left out."""
    tree = ast.parse(_read("DocSummarizer.spec"))
    statements = [ast.unparse(node) for node in tree.body]
    writes = [i for i, text in enumerate(statements) if text.startswith("write_notices(")]
    _LOG.info("%d statements; write_notices at %s", len(statements), writes)
    before = statements[: writes[0]]
    assert any(text.endswith("= keep_used_qt(a.binaries, a.datas)") for text in before)


def test_pre_commit_type_check_hook_uses_the_dev_environment() -> None:
    """The pre-commit type-check hook runs against the installed dependencies.

    A hook in its own isolated environment holds only the checker, so every
    third-party import is unresolved: the hook must be ``language: system``.
    Deleting the hook fails its locator.
    """
    code = re.sub(r"#.*", "", _read(_PRE_COMMIT))
    repos = re.split(r"^\s*-\s*repo:", code, flags=re.MULTILINE)[1:]
    typed = [repo for repo in repos if _TYPES_HOOK_ID.search(repo)]
    _LOG.info("repos: %s; with a type-check hook: %s", len(repos), len(typed))
    assert typed, f"no basedpyright hook in {_PRE_COMMIT}"
    isolated = [repo.split("\n", 1)[0].strip() for repo in typed if "language: system" not in repo]
    assert not isolated, f"type-check hook without the project's dependencies: {isolated}"
