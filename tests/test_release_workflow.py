# SPDX-License-Identifier: MIT
"""The release's native pins, its locked install and the workflow that builds and publishes it."""

from __future__ import annotations

import json
import logging
import re
import tomllib
from pathlib import Path
from typing import cast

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
# What each build step runs, in the order the build must run it; the last is the
# artifact upload, so every gate and the binary check come before it.
_BUILD_ORDER = (
    "stage_native.py --legacy",
    "--require-hashes -r release-requirements.txt",
    "--print-wheel cpu",
    "--no-deps -e .",
    "release_gate.py g1",
    "release_gate.py g2",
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
        want = {"contents": "write" if name == "publish" else "read"}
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
    ``build`` and ``pins`` and runs only for a tag; the build order stage, locked
    install, wheel and package without dependencies, G1/G2, PyInstaller, G3-G8,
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
