# SPDX-License-Identifier: MIT
"""The release's native pins, its locked install and the workflow that builds and publishes it."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import cast

import pytest
import yaml
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

_LOG = logging.getLogger(__name__)
_REPO = Path(__file__).resolve().parents[1]
_WORKFLOW = _REPO / ".github" / "workflows" / "release.yml"
_RELEASE_LOCK = _REPO / "release-requirements.txt"
_LEGACY_FLAGS = [
    "-DGGML_NATIVE=OFF",
    "-DGGML_AVX=OFF",
    "-DGGML_AVX2=OFF",
    "-DGGML_BMI2=OFF",
    "-DGGML_FMA=OFF",
    "-DGGML_F16C=OFF",
    "-DGGML_AVX512=OFF",
]
_IMAGE = re.compile(r"^(ubuntu|windows)-\d+(\.\d+)?$")
_MATRIX_VALUE = re.compile(r"^\$\{\{\s*matrix\.([\w-]+)\s*\}\}$")
_PINNED_USES = re.compile(r"^\s*(?:-\s+)?uses:\s+[\w.-]+/[\w./-]+@[0-9a-f]{40} # v\d+\.\d+\.\d+$")
_PYTHON = re.compile(r"^3\.12\.\d+$")
_RELEASE_UPLOAD = "gh release upload"
_NOTICES = ("THIRD_PARTY_NOTICES-linux-x64.txt", "THIRD_PARTY_NOTICES-windows-x64.txt")
_CI_WORKFLOW = _REPO / ".github" / "workflows" / "ci.yml"
_README = _REPO / "README.md"
_BINARIES = ("DocSummarizer-${TAG}-linux-x64", "DocSummarizer-${TAG}-windows-x64.exe")
_SBOMS = tuple(f"{binary}.spdx.json" for binary in _BINARIES)
_ATTEST_PERMISSIONS = {"contents": "read", "id-token": "write", "attestations": "write"}
_ATTEST_ACTION = re.compile(r"^actions/attest-build-provenance@[0-9a-f]{40}$")
# What each build step runs, in the order the build must run it; the last is the
# artifact upload, so every gate and the binary check come before it.
_BUILD_ORDER = (
    "python -m venv",
    "sys.base_prefix",
    "stage_native.py --legacy",
    "--require-hashes -r release-requirements.txt",
    "--print-wheel cpu",
    "--no-deps -e .",
    "release_gate.py g1",
    "release_gate.py g2",
    "libxcb-cursor0",
    "pyinstaller --noconfirm DocSummarizer.spec",
    "release_gate.py g3",
    "release_gate.py g4",
    "release_gate.py g5",
    "release_gate.py g6",
    "release_gate.py g7",
    "release_gate.py g8",
    "check_binary.py",
    "actions/upload-artifact@",
)
# The packages the build machine needs so that PyInstaller finds every library Qt
# loads on X11; the others G3 asks for come in as dependencies of these.
_QT_PACKAGES = {
    "libdbus-1-3",
    "libegl1",
    "libgl1",
    "libxcb-cursor0",
    "libxcb-icccm4",
    "libxcb-image0",
    "libxcb-keysyms1",
    "libxcb-randr0",
    "libxcb-render-util0",
    "libxcb-shape0",
    "libxcb-util1",
    "libxcb-xkb1",
    "libxkbcommon-x11-0",
    "libxkbcommon0",
}
# A command that takes its Python from elsewhere than the first `python` on PATH, or
# moves what that is.
_OTHER_PYTHON = re.compile(
    r"(?:^|[\s;|&(])(?:python\d[\w.]*|py|pipx|uvx?|conda|sudo\s.*\b(?:python|pip|pyinstaller))(?=\s|$)"
    r"|[/\\](?:python|pip|pyinstaller)[\w.]*(?=[\s\"']|$)"
    r"|pythonLocation|Python\d?_ROOT_DIR|GITHUB_PATH|deactivate",
    re.MULTILINE,
)
_HASH = re.compile(r"--hash=sha256:[0-9a-f]{64}(?:\s|$)")
_HASH_OPTION = re.compile(r"\s*--hash=\S+")
_LLAMA_DEPENDENCIES = ("jinja2", "diskcache", "typing-extensions", "numpy")
_BUILD_TOOLS = ("pyside6", "pyinstaller", "pyinstaller-hooks-contrib")

Node = dict[object, object]


def _get(node: object, key: str) -> object:
    assert isinstance(node, dict), f"expected an object holding {key!r}, got {node!r}"
    return cast("dict[str, object]", node)[key]


def _obj(node: object) -> Node:
    """``node`` as a mapping, or an empty one, so a missing section reads as a finding."""
    return cast("Node", node) if isinstance(node, dict) else {}


def _seq(node: object) -> list[object]:
    return cast("list[object]", node) if isinstance(node, list) else []


def _text(node: object) -> str:
    return node if isinstance(node, str) else ""


def test_native_manifest_contract() -> None:
    """AC-P1-2-7: ``native-libs.json`` is complete and the source install takes exactly its pin.

    Catches the manifest deleted, its pin moved to 0.3.36 without the ``runtime``
    line, or ``runtime`` given back a range such as ``>=0.3.31,<0.4``: pip would
    then install bindings the release gates never checked.
    """
    manifest = cast("object", json.loads((_REPO / "native-libs.json").read_text(encoding="utf-8")))
    pin = _get(manifest, "llama_cpp_python")
    project = cast("object", tomllib.loads((_REPO / "pyproject.toml").read_text(encoding="utf-8")))
    runtime = cast(
        "list[str]", _get(_get(_get(project, "project"), "optional-dependencies"), "runtime")
    )
    specifiers = [
        req.specifier for req in map(Requirement, runtime) if req.name == "llama-cpp-python"
    ]
    _LOG.info(
        "manifest pin %s, runtime llama-cpp-python specifier %s", pin, [str(s) for s in specifiers]
    )
    assert len(specifiers) == 1
    assert [(spec.operator, spec.version) for spec in specifiers[0]] == [("==", pin)]

    wheels = _get(manifest, "wheels")
    artifacts = [
        _get(_get(wheels, os), kind) for os in ("windows", "linux") for kind in ("cpu", "vulkan")
    ]
    artifacts.append(_get(manifest, "sdist"))
    for artifact in artifacts:
        url, sha256, size = (_get(artifact, key) for key in ("url", "sha256", "bytes"))
        assert isinstance(url, str)
        assert re.fullmatch(r"https?://\S+", url)
        assert isinstance(sha256, str)
        assert re.fullmatch(r"[0-9a-f]{64}", sha256)
        assert type(size) is int
        assert size > 0
    _LOG.info("artifacts checked: %d", len(artifacts))
    assert artifacts
    assert _get(manifest, "legacy_cmake_args") == _LEGACY_FLAGS
    assert isinstance(_get(manifest, "linux_vulkan"), bool)


def _steps(job: Node) -> list[Node]:
    return [_obj(step) for step in _seq(job.get("steps"))]


def _label(step: Node) -> str:
    return _text(step.get("name")) or _text(step.get("uses"))


def _images(job: Node) -> list[str]:
    """The images a job runs on, each matrix row's when ``runs-on`` names a matrix value."""
    runs_on = _text(job.get("runs-on"))
    key = _MATRIX_VALUE.match(runs_on)
    if key is None:
        return [runs_on]
    include = _seq(_obj(_obj(job.get("strategy")).get("matrix")).get("include"))
    return [_text(_obj(row).get(key[1])) for row in include]


def _image_problems(jobs: dict[str, Node]) -> list[str]:
    return [
        f"{name}: runs-on {image!r} is not a versioned image"
        for name, job in jobs.items()
        for image in _images(job)
        if not _IMAGE.match(image)
    ]


def _upload_problems(jobs: dict[str, Node]) -> list[str]:
    uploads = [
        (name, step)
        for name, job in jobs.items()
        for step in _steps(job)
        if _RELEASE_UPLOAD in _text(step.get("run"))
    ]
    problems = [
        f"{name}: step {_label(step)!r} uploads to the release"
        for name, step in uploads
        if name != "publish"
    ]
    published = [_text(step.get("run")) for name, step in uploads if name == "publish"]
    if len(published) != 1:
        problems.append(f"publish has {len(published)} release upload steps, expected 1")
    problems.extend(
        f"publish's upload does not name {notice}"
        for notice in _NOTICES
        if not any(notice in run for run in published)
    )
    return problems


def _publish_problems(data: Node, jobs: dict[str, Node]) -> list[str]:
    publish = jobs.get("publish", {})
    problems: list[str] = []
    needs = {_text(need) for need in _seq(publish.get("needs"))}
    if not {"build", "pins"} <= needs:
        problems.append(f"publish needs {sorted(needs)}, expected build and pins")
    condition = _text(publish.get("if"))
    problems.extend(
        f"publish.if {condition!r} lacks {part!r}"
        for part in ("inputs.publish_tag != ''", "startsWith(github.ref, 'refs/tags/v')")
        if part not in condition
    )
    # YAML 1.1 reads the bare key `on` as true.
    dispatch = _obj(_obj(data.get(True)).get("workflow_dispatch"))
    publish_tag = _obj(_obj(dispatch.get("inputs")).get("publish_tag"))
    if publish_tag.get("default") != "":
        problems.append(f"workflow_dispatch input publish_tag is {publish_tag!r}, default ''")
    return problems


def _permission_problems(data: Node, jobs: dict[str, Node]) -> list[str]:
    problems: list[str] = []
    if data.get("permissions") != {}:
        problems.append(f"top-level permissions {data.get('permissions')!r}, expected {{}}")
    for name, job in jobs.items():
        want = (
            _ATTEST_PERMISSIONS
            if name == "attest"
            else {"contents": "write" if name == "publish" else "read"}
        )
        if job.get("permissions") != want:
            problems.append(f"{name}: permissions {job.get('permissions')!r}, expected {want!r}")
    return problems


def _action_problems(where: str, step: Node) -> list[str]:
    uses = _text(step.get("uses"))
    options = _obj(step.get("with"))
    problems: list[str] = []
    if uses.startswith("actions/setup-python@"):
        if not _PYTHON.match(str(options.get("python-version"))):
            problems.append(f"{where}: python-version {options.get('python-version')!r}")
        if "cache" in options:
            problems.append(f"{where}: setup-python caches")
    if uses.startswith("actions/checkout@") and options.get("persist-credentials") is not False:
        problems.append(f"{where}: checkout keeps its credentials")
    return problems


def _step_problems(jobs: dict[str, Node]) -> list[str]:
    problems: list[str] = []
    for name, job in jobs.items():
        for step in _steps(job):
            where = f"{name}: step {_label(step)!r}"
            run = _text(step.get("run"))
            problems.extend(
                f"{where} installs without --require-hashes or --no-deps: {line.strip()}"
                for line in run.splitlines()
                if "pip install" in line
                and not {"--require-hashes", "--no-deps"} & set(line.split())
            )
            if "${{" in run:
                problems.append(f"{where} expands an expression in its script; pass it by env")
            problems.extend(_action_problems(where, step))
    return problems


def _build_problems(build: Node) -> list[str]:
    steps = _steps(build)
    texts = [_text(step.get("run")) or _text(step.get("uses")) for step in steps]
    found: list[tuple[int, str]] = []
    problems: list[str] = []
    for marker in _BUILD_ORDER:
        index = next((i for i, text in enumerate(texts) if marker in text), None)
        if index is None:
            problems.append(f"build: no step runs {marker!r}")
        else:
            found.append((index, marker))
    if [index for index, _ in found] != sorted(index for index, _ in found):
        problems.append(f"build: steps out of order: {found}")
    first = steps[0] if steps else {}
    image = ("runner image:", "$ImageOS", "$ImageVersion")
    if first.get("shell") != "bash" or not all(part in _text(first.get("run")) for part in image):
        problems.append(f"build: first step {_label(first)!r} is not the bash runner-image line")
    return problems


def test_release_workflow_contract() -> None:
    """AC-P1-2-7 (CD-22): the release builds on pinned images and publishes both assets or neither.

    Checked: versioned images; one release upload, in ``publish``, which needs
    ``build`` and ``pins`` and runs only for a tag; the build order environment,
    stage, locked install, wheel and package without dependencies, G1/G2, the X11 libraries,
    PyInstaller (it bundles only what the build machine has), G3-G8,
    the binary check, then the artifact; no write permission but ``publish``'s;
    hashed or dependency-free installs only; a full 3.12 version without a
    cache; checkouts that drop their credentials; every action pinned to a
    commit; no expression expanded inside a script; the runner image printed
    first in bash.
    Mutation: restoring the old file fails it on its workflow-wide
    ``contents: write``, its ``*-latest`` images, its ``python-version: '3.12'``,
    its unlocked ``pip install -e``, and its upload in the build leg.
    """
    text = _WORKFLOW.read_text(encoding="utf-8")
    data = _obj(yaml.safe_load(text))
    jobs = {str(name): _obj(job) for name, job in _obj(data.get("jobs")).items()}
    _LOG.info("jobs scanned: %d", len(jobs))
    assert jobs
    problems = [
        *_image_problems(jobs),
        *_upload_problems(jobs),
        *_publish_problems(data, jobs),
        *_permission_problems(data, jobs),
        *_step_problems(jobs),
        *_build_problems(jobs.get("build", {})),
        *(
            f"line {number}: action not pinned to a commit with its version: {line.strip()}"
            for number, line in enumerate(text.splitlines(), 1)
            if "uses:" in line and not _PINNED_USES.match(line)
        ),
    ]
    assert problems == []


def _locked() -> list[tuple[Requirement, int]]:
    """Each requirement of the release lock with its count of sha256 hashes."""
    joined = _RELEASE_LOCK.read_text(encoding="utf-8").replace("\\\n", " ")
    entries: list[tuple[Requirement, int]] = []
    for raw in joined.splitlines():
        line = raw.strip()
        if line and not line.startswith(("#", "-")):
            entries.append((Requirement(_HASH_OPTION.sub("", line)), len(_HASH.findall(line))))
    return entries


def test_release_lock_contract() -> None:
    """AC-P1-2-7: the release installs a hash-locked set holding the GUI and the build tools.

    Mutation: compiling the lock without ``--no-emit-package llama-cpp-python``
    adds the llama-cpp-python line; without ``--extra gui`` it loses PySide6, and
    the binary builds without Qt.
    """
    assert _RELEASE_LOCK.is_file(), f"{_RELEASE_LOCK.name} is missing"
    entries = _locked()
    _LOG.info("locked: %d", len(entries))
    assert entries
    unpinned = [str(req) for req, hashes in entries if hashes == 0 or "==" not in str(req)]
    assert unpinned == []
    names = {canonicalize_name(req.name) for req, _ in entries}
    assert "llama-cpp-python" not in names
    missing = [name for name in (*_LLAMA_DEPENDENCIES, *_BUILD_TOOLS) if name not in names]
    assert missing == []

    project = cast("object", tomllib.loads((_REPO / "pyproject.toml").read_text(encoding="utf-8")))
    runtime = cast(
        "list[str]", _get(_get(_get(project, "project"), "optional-dependencies"), "runtime")
    )
    floor = next(req.specifier for req in map(Requirement, runtime) if req.name == "jinja2")
    locked = [
        next(iter(req.specifier)).version for req, _ in entries if req.name.lower() == "jinja2"
    ]
    _LOG.info("runtime jinja2 %s, locked %s", floor, locked)
    assert locked
    assert all(floor.contains(version) for version in locked)


def _workflow(path: Path) -> dict[str, Node]:
    data = _obj(yaml.safe_load(path.read_text(encoding="utf-8")))
    return {str(name): _obj(job) for name, job in _obj(data.get("jobs")).items()}


def _texts(job: Node) -> list[str]:
    """Each step's script, or the action it uses."""
    return [_text(step.get("run")) or _text(step.get("uses")) for step in _steps(job)]


def _first(texts: list[str], marker: str) -> int | None:
    return next((i for i, text in enumerate(texts) if marker in text), None)


def test_build_installs_every_package_qt_needs_on_x11() -> None:
    """Catches a package gone from the release build's install step.

    The build would go on without its library, and only G3 would say so, at the release.
    """
    scripts = [
        script
        for script in _texts(_workflow(_WORKFLOW)["build"])
        if "apt-get install" in script and "libxcb-cursor0" in script
    ]
    _LOG.info("install steps: %s", scripts)
    assert len(scripts) == 1
    assert _QT_PACKAGES - set(scripts[0].split()) == set()


def test_build_runs_in_an_environment_of_its_own() -> None:
    """The build makes a virtual environment before anything runs Python, and never leaves it.

    GitHub's Windows image installs pipx and its dependencies into the very Python
    ``setup-python`` hands out: G2 refuses what the lock does not name, and PyInstaller
    would bundle what the app's packages import if it is there.
    Mutation: dropping the environment step, or a later ``python3``, fails it.
    """
    steps = _steps(_workflow(_WORKFLOW)["build"])
    scripts = [_text(step.get("run")) for step in steps]
    setups = [
        i for i, step in enumerate(steps) if "actions/setup-python@" in _text(step.get("uses"))
    ]
    made = [i for i, script in enumerate(scripts) if "python -m venv" in script]
    _LOG.info("setup-python at %s, environment at %s of %d steps", setups, made, len(steps))
    assert len(setups) == 1
    assert made == [setups[0] + 1]
    assert "if" not in steps[made[0]]
    before = [script for script in scripts[: made[0]] if "python " in script or "pip " in script]
    assert before == []
    others = {
        _label(step): found.group().strip()
        for step, script in zip(steps[made[0] + 1 :], scripts[made[0] + 1 :], strict=True)
        if (found := _OTHER_PYTHON.search(script))
    }
    assert others == {}


def _run_with_stubs(
    marker: str, runner_os: str, tmp_path: Path
) -> tuple[subprocess.CompletedProcess[str], str]:
    """Run the build step holding ``marker`` in bash; the tools it calls are stubs in ``tools``.

    Returns:
        The finished process, and what the step wrote to ``$GITHUB_PATH``.
    """
    tools = tmp_path / "tools"
    tools.mkdir()
    stubs = {
        "python": "exit 0",
        "cygpath": 'case "$1" in -S) echo /win/system;; -W) echo /win;; *) exit 1;; esac',
        "pyinstaller": 'echo "PATH=$PATH"',
    }
    for name, body in stubs.items():
        stub = tools / name
        _ = stub.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
        stub.chmod(0o755)
    added = tmp_path / "github-path.txt"
    added.touch()
    scripts = [script for script in _texts(_workflow(_WORKFLOW)["build"]) if marker in script]
    assert len(scripts) == 1
    bash = shutil.which("bash")
    assert bash is not None, "bash is not on PATH"
    result = subprocess.run(
        [bash, "--noprofile", "--norc", "-eo", "pipefail", "-c", scripts[0]],
        env={
            "PATH": f"{tools}{os.pathsep}{os.environ.get('PATH', '')}",
            "GITHUB_PATH": str(added),
            "RUNNER_OS": runner_os,
            "RUNNER_TEMP": "/runner/temp",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    return result, added.read_text(encoding="utf-8")


_NEEDS_BASH = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("bash") is None,
    reason="runs the steps' bash; Windows may resolve bash to a launcher that drops the env",
)


@_NEEDS_BASH
@pytest.mark.parametrize(("runner_os", "folder"), [("Linux", "bin"), ("Windows", "Scripts")])
def test_build_environment_comes_first_on_path(runner_os: str, folder: str, tmp_path: Path) -> None:
    """The environment step hands later steps the folder its Python is in on that system."""
    result, added = _run_with_stubs("python -m venv", runner_os, tmp_path)
    _LOG.info("exit %d, GITHUB_PATH %r", result.returncode, added)
    assert result.returncode == 0, result.stderr
    assert added == f"/runner/temp/build-env/{folder}\n"


@_NEEDS_BASH
def test_windows_build_finds_no_library_of_the_runner_image(tmp_path: Path) -> None:
    """On Windows PyInstaller runs with the environment and Windows itself on PATH, no more.

    It bundles a library it finds there, and GitHub's image has an OpenSSL of its own on
    PATH, which the notices would not name.
    Mutation: running ``pyinstaller`` on the runner's PATH fails it.
    """
    result, _added = _run_with_stubs("pyinstaller --noconfirm", "Windows", tmp_path)
    _LOG.info("exit %d, %s", result.returncode, result.stdout.strip())
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"PATH={tmp_path / 'tools'}:/win/system:/win\n"


@_NEEDS_BASH
def test_linux_build_keeps_the_path_of_the_runner(tmp_path: Path) -> None:
    """On Linux PATH names programs, not libraries: PyInstaller keeps all of it."""
    result, _added = _run_with_stubs("pyinstaller --noconfirm", "Linux", tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"PATH={tmp_path / 'tools'}:{os.environ.get('PATH', '')}\n"


def _checksum_problems(publish: list[str]) -> list[str]:
    sums = _first(publish, "> SHA256SUMS")
    upload = _first(publish, _RELEASE_UPLOAD)
    if sums is None or upload is None:
        return [f"publish: SHA256SUMS written at step {sums}, release upload at step {upload}"]
    problems: list[str] = []
    if sums > upload:
        problems.append("publish: SHA256SUMS is written after the upload")
    line = next(line for line in publish[sums].splitlines() if "> SHA256SUMS" in line)
    names = [part.strip('"') for part in line.split("> SHA256SUMS")[0].split()[1:]]
    if "cd staging" not in publish[sums] or not line.lstrip().startswith("sha256sum "):
        problems.append(f"publish: SHA256SUMS is not sha256sum run inside staging: {line.strip()}")
    if sorted(names) != sorted(_BINARIES):
        problems.append(f"publish: SHA256SUMS covers {names}, expected {list(_BINARIES)}")
    g9 = publish[_first(publish, "release_gate.py g9") or 0]
    for name in ("SHA256SUMS", *_SBOMS):
        if f"staging/{name}" not in publish[upload]:
            problems.append(f"publish's upload does not name {name}")
        if f"staging/{name}" not in g9:
            problems.append(f"G9 does not check {name}")
    return problems


def _sbom_problems(build: list[str]) -> list[str]:
    verify = next(
        (i for i, text in enumerate(build) if "sha256sum --check" in text and "syft" in text), None
    )
    sbom = _first(build, "spdx-json=")
    staged = _first(build, "mkdir -p staging")
    artifact = _first(build, "actions/upload-artifact@")
    order = [verify, staged, sbom, artifact]
    if None in order or order != sorted(i for i in order if i is not None):
        return [f"build: syft verified, staging, SBOM, artifact at steps {order}"]
    target = "staging/DocSummarizer-${TAG}-${SUFFIX}.spdx.json"
    if "syft" not in build[sbom or 0] or target not in build[sbom or 0]:
        return [f"build: the SBOM step does not run syft into {target}"]
    return []


def test_release_ships_checksums_and_sboms() -> None:
    """A downloader can check each asset: SHA256SUMS over both binaries, an SPDX SBOM per binary.

    Checked: ``publish`` writes ``SHA256SUMS`` with ``sha256sum`` inside ``staging``
    (bare names) over exactly the two binaries, before its one release upload,
    which names it and both SBOMs, and G9 checks all three; ``build`` verifies
    syft's archive by sha256 before running it, and writes the SBOM into
    ``staging`` before the artifact upload.
    Mutation: dropping ``SHA256SUMS`` from the upload, or the SBOM step, fails it.
    """
    jobs = _workflow(_WORKFLOW)
    publish = _texts(jobs.get("publish", {}))
    build = _texts(jobs.get("build", {}))
    _LOG.info("publish steps: %d, build steps: %d", len(publish), len(build))
    assert publish
    assert build
    assert [*_checksum_problems(publish), *_sbom_problems(build)] == []


def test_attest_job_contract() -> None:
    """Build provenance is signed in its own job, the only one holding an OIDC token.

    Checked: ``attest`` needs ``build``, runs under ``publish``'s condition, holds
    exactly ``contents: read``, ``id-token: write`` and ``attestations: write``,
    attests both binaries with the commit-pinned provenance action; ``publish``
    waits for it, so no asset is published without its attestation; no other job
    gets ``id-token``.
    Mutation: granting ``id-token: write`` to ``publish`` fails it.
    """
    jobs = _workflow(_WORKFLOW)
    attest = jobs.get("attest", {})
    publish = jobs.get("publish", {})
    problems: list[str] = []
    if attest.get("permissions") != _ATTEST_PERMISSIONS:
        problems.append(f"attest: permissions {attest.get('permissions')!r}")
    if "build" not in _seq(attest.get("needs")):
        problems.append(f"attest needs {attest.get('needs')!r}, expected build")
    if "attest" not in _seq(publish.get("needs")):
        problems.append(f"publish needs {publish.get('needs')!r}, expected attest among them")
    if not publish.get("if") or attest.get("if") != publish.get("if"):
        problems.append(f"attest.if {attest.get('if')!r} is not publish's {publish.get('if')!r}")
    steps = [step for step in _steps(attest) if _ATTEST_ACTION.match(_text(step.get("uses")))]
    paths = {
        line.strip()
        for step in steps
        for line in _text(_obj(step.get("with")).get("subject-path")).splitlines()
        if line.strip()
    }
    expected = {"staging/DocSummarizer-*-linux-x64", "staging/DocSummarizer-*-windows-x64.exe"}
    if len(steps) != 1 or paths != expected:
        problems.append(f"attest: {len(steps)} provenance steps over {sorted(paths)}")
    problems.extend(
        f"{name} holds id-token"
        for name, job in jobs.items()
        if name != "attest" and "id-token" in _obj(job.get("permissions"))
    )
    _LOG.info("jobs scanned: %d", len(jobs))
    assert problems == []


def test_every_action_is_pinned_to_a_commit() -> None:
    """Both workflows run each action at a full commit SHA, its version in a comment.

    Mutation: replacing one SHA by its tag fails it.
    """
    uses = [
        (path.name, number, line.strip())
        for path in (_WORKFLOW, _CI_WORKFLOW)
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if "uses:" in line
    ]
    _LOG.info("uses lines: %d", len(uses))
    assert uses
    assert [use for use in uses if not _PINNED_USES.match(use[2])] == []


def test_ci_binary_builds_from_the_release_lock() -> None:
    """CI's binary is built from the same hash-locked install as the release's.

    Checked: staging, the locked install, the verified CPU wheel, the package
    without dependencies, PyInstaller and the binary check, in that order; no
    ``uv sync``; every install hashed or dependency-free; checkout and
    setup-python as the release sets them.
    Mutation: restoring ``uv sync --extra gui --extra runtime`` fails it.
    """
    build = _workflow(_CI_WORKFLOW).get("build", {})
    texts = _texts(build)
    _LOG.info("ci build steps: %d", len(texts))
    assert texts
    markers = (
        "stage_native.py",
        "--require-hashes -r release-requirements.txt",
        "--print-wheel cpu",
        "--no-deps -e .",
        "pyinstaller --noconfirm DocSummarizer.spec",
        "check_binary.py",
    )
    found = [_first(texts, marker) for marker in markers]
    pairs = list(zip(markers, found, strict=True))
    problems = [f"no step runs {marker!r}" for marker, i in pairs if i is None]
    if None not in found and found != sorted(i for i in found if i is not None):
        problems.append(f"steps out of order: {pairs}")
    problems.extend(f"step runs uv sync: {text}" for text in texts if "uv sync" in text)
    problems.extend(_step_problems({"build": build}))
    assert problems == []


def _checkout_options(job: Node) -> Node:
    steps = _steps(job)
    return _obj(steps[0].get("with")) if steps else {}


def test_ci_mutation_tests_each_changed_module_in_its_own_job() -> None:
    """CI mutation-tests each changed module in a job of its own, on every core.

    Checked: ``mutation-modules`` lists the changed modules on a push or pull
    request, from the whole history; ``mutation`` is a matrix over that list,
    skipped when it is empty, each job one ``--module`` on ``nproc`` children;
    both read-only, keeping no credentials; ``ci-ok`` needs both. No job may
    take longer than 45 minutes, and none waits for another's end.
    Mutation: restoring the one job running ``--changed "$BASE"`` fails it.
    """
    jobs = _workflow(_CI_WORKFLOW)
    lister, runner = jobs.get("mutation-modules", {}), jobs.get("mutation", {})
    pair = (lister, runner)
    found = {
        "lister if": _text(lister.get("if")),
        "lister depth": _checkout_options(lister).get("fetch-depth"),
        "lister lists": any('mutation.py --modules "$BASE"' in text for text in _texts(lister)),
        "runner needs": runner.get("needs"),
        "runner if": _text(runner.get("if")),
        "strategy": _obj(runner.get("strategy")),
        "limit": runner.get("timeout-minutes"),
        "runs": [text for text in _texts(runner) if "mutation.py" in text],
        "credentials": [_checkout_options(job).get("persist-credentials") for job in pair],
        "permissions": [_obj(job.get("permissions")) for job in pair],
        "ci-ok needs both": {"mutation-modules", "mutation"}
        <= set(_seq(jobs.get("ci-ok", {}).get("needs"))),
        "step problems": _step_problems({"mutation-modules": lister, "mutation": runner}),
    }
    _LOG.info("mutation jobs: %s", found)
    assert found == {
        "lister if": "github.event_name != 'workflow_dispatch'",
        "lister depth": 0,
        "lister lists": True,
        "runner needs": "mutation-modules",
        "runner if": "needs.mutation-modules.outputs.modules != '[]'",
        "strategy": {
            "fail-fast": False,
            "matrix": {"module": "${{ fromJSON(needs.mutation-modules.outputs.modules) }}"},
        },
        "limit": 45,
        "runs": ['python scripts/mutation.py --module "$MODULE" --max-children "$(nproc)"'],
        "credentials": [False, False],
        "permissions": [{"contents": "read"}, {"contents": "read"}],
        "ci-ok needs both": True,
        "step problems": [],
    }


def test_the_weekly_run_shards_every_mutant_exactly_once() -> None:
    """The weekly matrix lists each of its N shards once, and one job judges their counts.

    Checked: each shard runs on every core and uploads the counts it left, or
    fails; ``mutation-score`` waits for all of them, downloads what they
    uploaded and judges it; both read-only, keeping no credentials.
    Mutation: dropping a shard from the matrix fails it.
    """
    jobs = _workflow(_CI_WORKFLOW.with_name("weekly.yml"))
    runner, judge = jobs["mutation"], jobs["mutation-score"]
    pair = (runner, judge)
    shards = _seq(_obj(_obj(runner.get("strategy")).get("matrix")).get("shard"))
    artifacts = [
        _obj(step.get("with"))
        for step in _steps(runner) + _steps(judge)
        if "-artifact@" in _text(step.get("uses"))
    ]
    found = {
        "runs": [text.strip() for job in pair for text in _texts(job) if "mutation.py" in text],
        "artifacts": [(a.get("name", a.get("pattern")), a.get("path")) for a in artifacts],
        "no counts": artifacts[0].get("if-no-files-found"),
        "judge needs": judge.get("needs"),
        "judge if": judge.get("if"),
        "credentials": [_checkout_options(job).get("persist-credentials") for job in pair],
        "permissions": [_obj(job.get("permissions")) for job in pair],
        "step problems": _step_problems({"mutation": runner, "mutation-score": judge}),
    }
    _LOG.info("weekly mutation jobs: %s", found)
    assert shards == [f"{index}/{len(shards)}" for index in range(1, len(shards) + 1)]
    assert found == {
        "runs": [
            'python scripts/mutation.py --shard "$SHARD" --max-children "$(nproc)"',
            "python3 scripts/mutation.py --judge counts",
        ],
        "artifacts": [
            ("mutation-counts-${{ strategy.job-index }}", "mutants/shard-counts.json"),
            ("mutation-counts-*", "counts"),
        ],
        "no counts": "error",
        "judge needs": "mutation",
        "judge if": None,
        "credentials": [False, False],
        "permissions": [{"contents": "read"}, {"contents": "read"}],
        "step problems": [],
    }


def _readme_section(text: str, title: str) -> list[str]:
    """The lines under README's heading ``title``, up to the next heading of its level or above."""
    heading = re.search(rf"^(#+) {re.escape(title)}$", text, re.MULTILINE)
    assert heading, f"README has no {title!r} section"
    lines: list[str] = []
    fenced = False
    for line in text[heading.end() :].splitlines():
        fenced ^= line.startswith("```")
        if not fenced and re.match(rf"#{{1,{len(heading[1])}}} ", line):
            break
        lines.append(line)
    return lines


def test_readme_download_line_names_the_workflow_assets() -> None:
    """README's "Download the app" sends each system to the file the build stages for it.

    The names come from the build job's own staging line and matrix. Renaming an
    asset on either side, or swapping README's two systems, fails this test.
    """
    build = _workflow(_WORKFLOW).get("build", {})
    staged = re.findall(r'DEST="staging/(\S+)"', "\n".join(_texts(build)))
    assert len(staged) == 1, f"the build stages its asset as {staged}"
    template = cast("str", staged[0]).replace("${TAG}", "vX.Y.Z")
    rows = [
        _obj(row) for row in _seq(_obj(_obj(build.get("strategy")).get("matrix")).get("include"))
    ]
    assets = {
        _text(row.get("os_label")).partition("-")[0]: template.replace(
            "${SUFFIX}", _text(row.get("asset_suffix"))
        )
        for row in rows
    }
    section = "\n".join(_readme_section(_README.read_text(encoding="utf-8"), "Download the app"))
    named = {
        system.lower(): name
        for name, system in cast(
            "list[tuple[str, str]]", re.findall(r"`(DocSummarizer-[^`]+)` \((\w+)\)", section)
        )
    }
    _LOG.info("workflow assets: %s; README names: %s", assets, named)
    assert assets
    assert named == assets


def test_readme_tells_how_to_verify_a_download() -> None:
    """README's "Verify a download" names the checksums, the attestation check and the SBOMs."""
    text = _README.read_text(encoding="utf-8")
    lines = _readme_section(text, "Verify a download")
    section = "\n".join(lines)
    repo = re.search(r"github\.com/([\w.-]+/[\w.-]+)/releases", text)
    assert repo, "README links no releases page"
    required = (
        "sha256sum -c SHA256SUMS",
        "Get-FileHash",
        f"gh attestation verify DocSummarizer-vX.Y.Z-linux-x64 --repo {repo[1]}",
        "DocSummarizer-vX.Y.Z-linux-x64.spdx.json",
        "DocSummarizer-vX.Y.Z-windows-x64.exe.spdx.json",
    )
    _LOG.info("section: %d lines", section.count("\n"))
    assert [part for part in required if part not in section] == []
    assert "DEVELOPMENT" not in section
    # Without both flags any workflow of the repository, run from any branch,
    # signs an attestation the check accepts.
    flags = (
        f"--signer-workflow {repo[1]}/{_WORKFLOW.relative_to(_REPO).as_posix()}",
        "--source-ref refs/tags/vX.Y.Z",
    )
    verifies = [line for line in lines if line.startswith("gh attestation verify ")]
    assert len(verifies) == len(_BINARIES)
    assert [(line, flag) for line in verifies for flag in flags if flag not in line] == []


# Tag runs publish; a dispatch publishes only when started from the tag it names,
# so the workflow that signs and uploads is the tagged commit's own.
_PUBLISH_IF = (
    "(github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v'))"
    " || (github.event_name == 'workflow_dispatch' && inputs.publish_tag != ''"
    " && github.ref == format('refs/tags/{0}', inputs.publish_tag))"
)
_EXPRESSION = re.compile(r"^\$\{\{\s*([\w.]+)\s*\}\}$")
_FROM_THE_TAG = "run the workflow from the tag"
_TAG_RUNS = {
    "branch dispatch": {
        "github.event_name": "workflow_dispatch",
        "github.ref": "refs/heads/topic",
        "github.ref_name": "topic",
        "inputs.publish_tag": "v1.2.3",
        "github.sha": "0123456789abcdef",
    },
    "tag dispatch": {
        "github.event_name": "workflow_dispatch",
        "github.ref": "refs/tags/v1.2.3",
        "github.ref_name": "v1.2.3",
        "inputs.publish_tag": "v1.2.3",
        "github.sha": "0123456789abcdef",
    },
    "tag push": {
        "github.event_name": "push",
        "github.ref": "refs/tags/v1.2.3",
        "github.ref_name": "v1.2.3",
        "inputs.publish_tag": "",
        "github.sha": "0123456789abcdef",
    },
    "dry run": {
        "github.event_name": "workflow_dispatch",
        "github.ref": "refs/heads/topic",
        "github.ref_name": "topic",
        "inputs.publish_tag": "",
        "github.sha": "0123456789abcdef",
    },
}


def test_attest_and_publish_run_only_from_the_tag() -> None:
    """A dispatch naming a tag attests and publishes only when it runs from that tag.

    Mutation: restoring ``startsWith(github.ref, 'refs/tags/v') ||
    inputs.publish_tag != ''`` fails it.
    """
    jobs = _workflow(_WORKFLOW)
    conditions = {
        name: " ".join(_text(jobs.get(name, {}).get("if")).split())
        for name in ("attest", "publish")
    }
    _LOG.info("conditions: %s", conditions)
    assert conditions == dict.fromkeys(conditions, _PUBLISH_IF)


def _resolve_tag(job: Node, run: dict[str, str], output: Path) -> subprocess.CompletedProcess[str]:
    """Run a job's ``tag`` step in bash, its env expressions read from ``run``."""
    step = next(step for step in _steps(job) if step.get("id") == "tag")
    env = {"PATH": os.environ.get("PATH", ""), "GITHUB_OUTPUT": str(output)}
    for name, value in _obj(step.get("env")).items():
        expression = _EXPRESSION.match(_text(value))
        assert expression, f"env {name} = {value!r} is not one expression"
        env[str(name)] = run[expression[1]]
    bash = shutil.which("bash")
    assert bash is not None, "bash is not on PATH"
    script = _text(step.get("run"))
    return subprocess.run(
        [bash, "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@_NEEDS_BASH
def test_tag_resolution_refuses_a_dispatch_from_another_ref(tmp_path: Path) -> None:
    """``build``, ``pins`` and ``publish`` refuse a tag dispatched from another ref.

    Each job's ``tag`` step runs in bash: a dispatch naming ``v1.2.3`` from a
    branch exits non-zero naming the fix; the same dispatch from the tag, a tag
    push and (outside ``publish``) a dry run pass, a dispatch from the tag
    checking out that tag.
    Mutation: dropping the ref check from ``pins`` fails it.
    """
    jobs = _workflow(_WORKFLOW)
    problems: list[str] = []
    for name in ("build", "pins", "publish"):
        for case, run in _TAG_RUNS.items():
            if name == "publish" and case == "dry run":
                continue
            output = tmp_path / f"{name}-{case.replace(' ', '-')}.txt"
            output.touch()
            result = _resolve_tag(jobs.get(name, {}), run, output)
            written = output.read_text(encoding="utf-8")
            refused = result.returncode != 0
            if case == "branch dispatch":
                if not refused or _FROM_THE_TAG not in result.stderr:
                    problems.append(f"{name}: {case} exit {result.returncode}: {result.stderr!r}")
            elif refused:
                problems.append(f"{name}: {case} refused: {result.stderr!r}")
            elif case == "tag dispatch" and "ref=refs/tags/v1.2.3" not in written.splitlines():
                problems.append(f"{name}: {case} wrote {written!r}")
    _LOG.info("tag steps run: %d jobs x %d cases", 3, len(_TAG_RUNS))
    assert problems == []
