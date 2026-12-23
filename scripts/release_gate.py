#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The release gates: checks a release build must pass before its assets upload.

Each subcommand runs one gate and prints its lines, ``scanned: N`` and every
failure, and exits 1 when the gate failed or scanned nothing.

- ``g1``: the instruction sets of each staged CPU library, from ``objdump -d``:
  no AVX-512 or VNNI in the CPU and Vulkan sets, nothing past SSE4.2 in the
  legacy set (on Linux not even a VEX encoding).
- ``g2``: one llama-cpp-python version in the installed package, the staged
  Vulkan wheel, the sdist, the manifest and the ``runtime`` extra; the
  installed libraries equal to the staged CPU set; the build environment's
  ``pip freeze`` equal to the release lock's lines for this platform.
- ``g3``: every staged library in the built archive as staged, and no copy of
  one, mtmd library or Vulkan loader where the loader could find it first.
- ``g4``: the download stack ``pyproject.toml`` declares is bundled and the one
  it dropped is not; of Qt the archive holds the parts ``stage_native`` lists and
  no library, plugin or module besides; the licence notices hold the licence of every bundled
  distribution, Qt, llama.cpp, the interpreter and the fonts, and on Linux
  of every library bundled from the build machine's packages.
- ``g5``: the asset's size, by the binary budget of the OS its magic names.
- ``g6``: the newest glibc the asset's ELF files need, held to the oldest
  supported build image and, on a tag run, to the floor README states.
- ``g7``: the asset boots offscreen once per library set, still runs after
  40 s and logs the native line of the set it was asked for, with no llama or
  ggml module loaded from outside that set.
- ``g8``: the asset's self-test passes once per set, with the versions and
  modules this checkout expects; with ``--emulator``, the legacy set passes on
  the emulated CPU and the CPU set must fail there.
- ``g9``: every uploaded file is on the release with its built size.
- ``g10``: every catalog pin's sha256 and size still match what the hub serves.

Usage:
    python scripts/release_gate.py g1 [--native-root build/native] [--objdump PATH]
    python scripts/release_gate.py g2 [--native-root build/native]
        [--manifest native-libs.json] [--lock release-requirements.txt]
    python scripts/release_gate.py g3|g4|g5|g6|g7 --asset dist/DocSummarizer[.exe]
        [--native-root build/native] [--manifest native-libs.json] [--tag-run]
    python scripts/release_gate.py g8 --asset dist/DocSummarizer[.exe] [--emulator CMD]
    python scripts/release_gate.py g9 --tag vX.Y.Z --asset FILE [--asset FILE ...]
    python scripts/release_gate.py g10
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib
import importlib.util
import json
import os
import pkgutil
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

import httpx
from packaging.markers import Marker

import check_binary
import docsummarizer
import stage_native
from docsummarizer import native, selftest
from docsummarizer.acquisition import download_url
from docsummarizer.model_manager import CATALOG
from stage_native import HOST_PLATFORM, SET_DIRS, sha256_file

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

    from docsummarizer.model_manager import ModelConfig

    ToolLines = Callable[[list[str]], Iterable[str]]
    Entries = Mapping[str, Callable[[], bytes]]
    # Runs a command with an environment for at most a timeout; returns its exit code.
    Run = Callable[[list[str], Mapping[str, str], float], int]

_PACKAGE = "llama-cpp-python"
_PROJECT = "pyproject.toml"
_README = "README.md"

# objdump: an instruction line starts with its address; LLVM puts the raw bytes
# in a field of their own.
_ADDRESS = re.compile(r"^\s*[0-9a-f]+:\s")
_RAW_BYTES = re.compile(r"^(?:[0-9a-f]{2} ?)+$")
_PSEUDO_PREFIX = re.compile(r"^\{[a-z0-9]+\}$")
_PREFIXES = frozenset({"lock", "data16", "notrack", "bnd", "cs", "ds"})
_YMM = re.compile(r"%ymm\d|\bymm\d")
_ZMM = re.compile(r"%zmm\d|\bzmm\d")
_OPMASK = re.compile(r"%k[0-7]\b|\{k[0-7]\}")
_FMA = re.compile(r"^vfn?m(?:add|sub)")
_F16C = re.compile(r"^(?:vcvtph2ps|vcvtps2ph)")
_VNNI = re.compile(r"^vpdp(?:bus|wss)ds?$")
_BMI1 = frozenset({"andn", "bextr", "blsi", "blsmsk", "blsr"})
_BMI2 = frozenset({"pdep", "pext", "shlx", "shrx", "sarx", "bzhi", "mulx", "rorx"})
_NOT_VEX = frozenset(
    {
        "verr",
        "verw",
        "vmcall",
        "vmlaunch",
        "vmresume",
        "vmxoff",
        "vmxon",
        "vmread",
        "vmwrite",
        "vmptrld",
        "vmptrst",
        "vmclear",
        "vmfunc",
    }
)
# What each set must not hold. The CPU and Vulkan sets target AVX2 without AVX-512.
_CPU_RULES = ("zmm", "opmask", "vnni")
_LEGACY_RULES = (*_CPU_RULES, "fma", "f16c", "bmi2")
_LEGACY_LINUX_RULES = (*_LEGACY_RULES, "ymm", "vex")
_JUDGED = ("ggml-cpu", "libggml-cpu")

# Requirement lines: `name==version`, and pip freeze's `name @ <url>` for a file install.
_PIN_LINE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*==\s*([^\s;\\]+)")
_URL_LINE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*@\s*\S*?([^/\s]+)$")
_NAME = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*(.*)$")
_VERSION_ASSIGN = re.compile(r"""^__version__\s*=\s*["']([^"']+)["']""", re.MULTILINE)
_VERSION_FIELD = re.compile(r"^Version:\s*(\S+)", re.MULTILINE)
_SDIST_INFO = re.compile(r"^[^/]+/PKG-INFO$")


class ToolError(Exception):
    """An external tool the gate runs exited non-zero."""


@dataclass(frozen=True)
class GateResult:
    """What one gate printed, how many things it scanned and what failed."""

    name: str
    scanned: int
    lines: list[str]
    failures: list[str]

    @property
    def ok(self) -> bool:
        """A gate passes only when it scanned something and nothing failed."""
        return self.scanned > 0 and not self.failures


@dataclass
class IsaCounts:
    """Instructions of one disassembly, by the instruction-set class each needs."""

    insns: int = 0
    ymm: int = 0
    zmm: int = 0
    opmask: int = 0
    fma: int = 0
    f16c: int = 0
    vnni: int = 0
    bmi2: int = 0
    vex: int = 0

    def by_class(self) -> dict[str, int]:
        """Every count by its name, ``insns`` first."""
        return {
            "insns": self.insns,
            "ymm": self.ymm,
            "zmm": self.zmm,
            "opmask": self.opmask,
            "fma": self.fma,
            "f16c": self.f16c,
            "vnni": self.vnni,
            "bmi2": self.bmi2,
            "vex": self.vex,
        }

    def summary(self) -> str:
        """``name=count`` for every class, in a fixed order."""
        return " ".join(f"{name}={count}" for name, count in self.by_class().items())


def _is_prefix(token: str) -> bool:
    return (
        token in _PREFIXES
        or token.startswith(("rex", "rep"))
        or _PSEUDO_PREFIX.match(token) is not None
    )


def _instruction(line: str) -> tuple[str, str] | None:
    """``(mnemonic, operands)`` of an objdump instruction line, or None for any other line."""
    address = _ADDRESS.match(line)
    if address is None:
        return None
    parts = (part.strip() for part in line[address.end() :].split("\t"))
    text = " ".join(part for part in parts if part and not _RAW_BYTES.match(part))
    tokens = text.split("#", 1)[0].split()
    while tokens and _is_prefix(tokens[0]):
        _ = tokens.pop(0)
    if not tokens:
        return None
    return tokens[0].lower(), " ".join(tokens[1:])


def _bmi_name(mnemonic: str) -> str:
    """The BMI mnemonic without the operand-size suffix AT&T syntax may add."""
    base = mnemonic[:-1]
    return base if mnemonic[-1:] in {"l", "q"} and base in _BMI1 | _BMI2 else mnemonic


def _is_vex(mnemonic: str, bmi: str) -> bool:
    if mnemonic.startswith("v"):
        return mnemonic not in _NOT_VEX
    return mnemonic.startswith("k") or bmi in _BMI1 | _BMI2


def _count(counts: IsaCounts, mnemonic: str, operands: str) -> None:
    bmi = _bmi_name(mnemonic)
    counts.insns += 1
    counts.ymm += _YMM.search(operands) is not None
    counts.zmm += _ZMM.search(operands) is not None
    counts.opmask += _OPMASK.search(operands) is not None
    counts.fma += _FMA.match(mnemonic) is not None
    counts.f16c += _F16C.match(mnemonic) is not None
    counts.vnni += _VNNI.match(mnemonic) is not None
    counts.bmi2 += bmi in _BMI2
    counts.vex += _is_vex(mnemonic, bmi)


def scan_disassembly(lines: Iterable[str]) -> IsaCounts:
    """Count the instruction-set classes of GNU or LLVM ``objdump -d`` output.

    The mnemonic is the first token of the instruction field after the
    prefixes; a line without one (a label, a header, a raw-byte continuation)
    is skipped.

    Returns:
        The counts, one instruction at most once per class.
    """
    counts = IsaCounts()
    for line in lines:
        instruction = _instruction(line)
        if instruction is not None:
            _count(counts, *instruction)
    return counts


def g1_failures(set_name: str, platform: str, counts: IsaCounts) -> list[str]:
    """What ``counts`` of a ``ggml-cpu`` library in ``set_name`` must not hold.

    The CPU and Vulkan sets fail on AVX-512 registers, opmasks or VNNI. The
    legacy set also fails on FMA, F16C or BMI2, and on Linux on any ymm
    register or VEX encoding. No instruction at all means the tool read nothing.

    Returns:
        One ``<class> <count>`` line per class over its limit.
    """
    if not counts.insns:
        return ["no instruction read"]
    if set_name != "legacy":
        rules = _CPU_RULES
    else:
        rules = _LEGACY_LINUX_RULES if platform == "linux" else _LEGACY_RULES
    found = counts.by_class()
    return [f"{name} {found[name]}" for name in rules if found[name] > 0]


def _tool_lines(command: list[str]) -> Iterator[str]:
    """Stream a tool's standard output line by line.

    Raises:
        ToolError: the tool exited non-zero.
    """
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace"
    ) as child:
        yield from child.stdout or ()
    if child.returncode:
        msg = f"{' '.join(command)} exited {child.returncode}"
        raise ToolError(msg)


def _set_files(native_root: Path, dir_name: str) -> list[Path]:
    set_dir = native_root / dir_name
    return sorted(path for path in set_dir.iterdir() if path.is_file()) if set_dir.is_dir() else []


def g1(native_root: Path, platform: str, objdump: str, tool_lines: ToolLines) -> GateResult:
    """G1: disassemble every staged library and judge each ``ggml-cpu`` one by its set's rules.

    Returns:
        The gate's result; ``scanned`` counts the files disassembled.
    """
    version = [line.strip() for line in tool_lines([objdump, "--version"])]
    lines = [f"objdump: {objdump} {version[0] if version else '(no version line)'}"]
    failures: list[str] = []
    scanned = 0
    for set_name, dir_name in SET_DIRS.items():
        files = _set_files(native_root, dir_name)
        for path in files:
            scanned += 1
            label = f"{dir_name}/{path.name}"
            try:
                counts = scan_disassembly(
                    tool_lines([objdump, "-d", "--no-show-raw-insn", str(path)])
                )
            except ToolError as exc:
                failures.append(f"{label}: {exc}")
                continue
            judged = path.name.lower().startswith(_JUDGED)
            lines.append(f"{label}: {counts.summary()}{'' if judged else ' (not judged)'}")
            if judged:
                failures.extend(f"{label}: {f}" for f in g1_failures(set_name, platform, counts))
        lines.append(f"{dir_name}: {len(files)} files")
    return GateResult("g1", scanned, lines, failures)


def normalize(name: str) -> str:
    """A distribution name in its PEP 503 form."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _pip_freeze() -> list[str]:
    """``pip freeze --all --exclude-editable`` of the running interpreter."""
    command = [sys.executable, "-m", "pip", "freeze", "--all", "--exclude-editable"]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.splitlines()


def _marker_environment() -> dict[str, str]:
    """Overrides of the running interpreter's marker environment; none outside the tests."""
    return {}


def _applies(line: str) -> bool:
    """Whether a requirement line's ``; <marker>``, when it has one, holds for this interpreter."""
    _, separator, marker = line.partition(";")
    return not separator or Marker(marker.strip().rstrip("\\").strip()).evaluate(
        _marker_environment()
    )


def _pins(lines: Iterable[str]) -> dict[str, tuple[str, str]]:
    """``{normalized name: (name, version)}`` of requirement or freeze lines.

    A ``name @ <url>`` line takes its version from the wheel file name it ends in.
    A line whose environment marker does not hold here is skipped: one lock
    serves every platform the release builds on.
    """
    pins: dict[str, tuple[str, str]] = {}
    for raw in lines:
        line = raw.strip()
        pin = _PIN_LINE.match(line)
        url = None if pin else _URL_LINE.match(line)
        if (pin or url) and not _applies(line):
            continue
        if pin:
            pins[normalize(pin[1])] = (pin[1], pin[2])
        elif url:
            parts = url[2].split("-")
            pins[normalize(url[1])] = (url[1], parts[1] if len(parts) > 1 else url[2])
    return pins


def _member_text(path: Path, pattern: re.Pattern[str]) -> str:
    """The text of the first member of a wheel or ``.tar.gz`` whose name matches ``pattern``."""
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as wheel:
            names = [name for name in wheel.namelist() if pattern.match(name)]
            return wheel.read(names[0]).decode("utf-8") if names else ""
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            if pattern.match(member.name):
                source = archive.extractfile(member)
                return source.read().decode("utf-8") if source else ""
    return ""


def _download_version(native_root: Path, kind: str, glob: str, pattern: str) -> str:
    found = sorted((native_root / "downloads" / kind).glob(glob))
    if len(found) != 1:
        return f"(expected 1 {glob} in downloads/{kind}, found {len(found)})"
    version = _VERSION_FIELD.search(_member_text(found[0], re.compile(pattern)))
    return version[1] if version else f"(no Version in {found[0].name})"


def _installed_package() -> Path | None:
    spec = importlib.util.find_spec("llama_cpp")
    return Path(spec.origin).parent if spec is not None and spec.origin else None


def _runtime_specifier(pyproject: Path) -> str:
    project = cast("dict[str, object]", tomllib.loads(pyproject.read_text(encoding="utf-8"))).get(
        "project", {}
    )
    extras = cast("dict[str, dict[str, list[str]]]", project).get("optional-dependencies", {})
    for requirement in extras.get("runtime", []):
        name = _NAME.match(requirement)
        if name and normalize(name[1]) == _PACKAGE:
            return name[2].strip()
    return "(none)"


def _project_name(pyproject: Path) -> str:
    project = cast(
        "dict[str, dict[str, str]]", tomllib.loads(pyproject.read_text(encoding="utf-8"))
    )
    return normalize(project.get("project", {}).get("name", ""))


def _version_checks(
    pin: str, package: Path | None, native_root: Path, pyproject: Path
) -> tuple[list[str], list[str]]:
    origin = package / "__init__.py" if package else None
    assigned = _VERSION_ASSIGN.search(origin.read_text(encoding="utf-8")) if origin else None
    versions = {
        "installed llama_cpp": assigned[1] if assigned else "(not installed)",
        "Vulkan wheel": _download_version(
            native_root, "vulkan", "*.whl", r"^[^/]+\.dist-info/METADATA$"
        ),
        "sdist": _download_version(native_root, "sdist", "*.tar.gz", _SDIST_INFO.pattern),
    }
    lines = [f"manifest pin {pin}", *(f"{what} {version}" for what, version in versions.items())]
    failures = [
        f"{what} {version}, the pin is {pin}"
        for what, version in versions.items()
        if version != pin
    ]
    specifier = _runtime_specifier(pyproject)
    lines.append(f"runtime specifier {specifier}")
    if specifier != f"=={pin}":
        failures.append(f"runtime specifier {specifier} is not =={pin}")
    return lines, failures


def _lib_checks(package: Path | None, native_root: Path) -> tuple[list[str], list[str]]:
    lines: list[str] = []
    failures: list[str] = []
    places = (package / "lib", package.parent / "llama_cpp_python.libs") if package else ()
    for staged in _set_files(native_root, SET_DIRS["cpu"]):
        installed = next(
            (place / staged.name for place in places if (place / staged.name).is_file()), None
        )
        if installed is None:
            failures.append(f"{staged.name} is not installed")
        elif sha256_file(installed) != sha256_file(staged):
            failures.append(f"{staged.name} differs from the installed copy")
        else:
            lines.append(f"{staged.name} equal")
    return lines, failures


def _lock_checks(
    pin: str, freeze: list[str], lock: Path, project: str
) -> tuple[list[str], list[str], int]:
    installed = _pins(freeze)
    locked = _pins(lock.read_text(encoding="utf-8").splitlines())
    for name in ("pip", project):
        _ = installed.pop(name, None)
    lines = [f"freeze: {line}" for line in freeze]
    failures: list[str] = []
    native = installed.pop(_PACKAGE, None)
    if native is None or native[1] != pin:
        failures.append(
            f"{_PACKAGE} installed {native[1] if native else 'absent'}, the pin is {pin}"
        )
    if locked.pop(_PACKAGE, None) is not None:
        failures.append(f"{_PACKAGE} is locked; compile the lock with --no-emit-package {_PACKAGE}")
    for name in sorted(installed.keys() | locked.keys()):
        have = installed.get(name, (name, "absent"))[1]
        want = locked.get(name, (name, "absent"))[1]
        if have != want:
            failures.append(f"{name}: installed {have}, locked {want}")
    lines.append(f"locked: {len(locked)}")
    return lines, failures, len(locked)


def g2(
    native_root: Path,
    manifest: Path,
    pyproject: Path,
    lock: Path,
    freeze: Callable[[], list[str]] = _pip_freeze,
) -> GateResult:
    """G2: one llama-cpp-python version everywhere, its libraries staged, the environment locked.

    Returns:
        The gate's result; ``scanned`` counts the lock's pins (other than llama-cpp-python).
    """
    pin = _manifest_pin(manifest)
    package = _installed_package()
    lines, failures = _version_checks(pin, package, native_root, pyproject)
    lib_lines, lib_failures = _lib_checks(package, native_root)
    lock_lines, lock_failures, scanned = _lock_checks(pin, freeze(), lock, _project_name(pyproject))
    return GateResult(
        "g2", scanned, [*lines, *lib_lines, *lock_lines], [*failures, *lib_failures, *lock_failures]
    )


# The built archive. These name rules are the gate's own, not the bundling
# filter's, so a fault in the filter is not repeated by its check.
_ELF_MAGIC = b"\x7fELF"
_PE_MAGIC = b"MZ"
_PYZ_TYPE = "z"
_SET_DIR = re.compile(r"^llama_cpp/(lib[^/]*)/[^/]+$")
_NATIVE_PREFIXES = ("ggml", "llama", "libggml", "libllama")
_MTMD_PREFIXES = ("mtmd", "libmtmd")
# What Qt's xcb platform plugin links (DT_NEEDED of libqxcb.so and libQt6XcbQpa.so.6)
# and PyInstaller bundles if the build machine has it. It never bundles libxcb.so.1,
# which every X11 desktop has; any other one missing there aborts the app at start.
_X11_LIBS = (
    "libX11.so.6",
    "libX11-xcb.so.1",
    "libxcb-cursor.so.0",
    "libxcb-icccm.so.4",
    "libxcb-image.so.0",
    "libxcb-keysyms.so.1",
    "libxcb-randr.so.0",
    "libxcb-render-util.so.0",
    "libxcb-render.so.0",
    "libxcb-shape.so.0",
    "libxcb-shm.so.0",
    "libxcb-sync.so.1",
    "libxcb-util.so.1",
    "libxcb-xfixes.so.0",
    "libxcb-xkb.so.1",
    "libxkbcommon-x11.so.0",
    "libxkbcommon.so.0",
)
# Qt's parts in the archive, and every library it may hold for them: what the listed
# QML modules, plugins and Python modules link, on either system.
_QT_HOME = "PySide6/"
_QT_PLACE = re.compile(r"^PySide6/(?:Qt/)?(qml|plugins)/(.+)/[^/]+$")
_QT_LIBRARY = re.compile(
    r"^(?:PySide6/(?:Qt/lib/)?)?(?:lib)?([^/.]+)(?:\.abi3)?\.(?:so|dll|pyd)\b", re.IGNORECASE
)
_QT_LIBRARIES = frozenset(
    {
        "MSVCP140",
        "MSVCP140_1",
        "MSVCP140_2",
        "Qt6Core",
        "Qt6DBus",
        "Qt6Gui",
        "Qt6LabsFolderListModel",
        "Qt6Network",
        "Qt6OpenGL",
        "Qt6Qml",
        "Qt6QmlMeta",
        "Qt6QmlModels",
        "Qt6QmlWorkerScript",
        "Qt6Quick",
        "Qt6QuickControls2",
        "Qt6QuickControls2Basic",
        "Qt6QuickControls2BasicStyleImpl",
        "Qt6QuickControls2Impl",
        "Qt6QuickDialogs2",
        "Qt6QuickDialogs2QuickImpl",
        "Qt6QuickDialogs2Utils",
        "Qt6QuickLayouts",
        "Qt6QuickShapes",
        "Qt6QuickTemplates2",
        "Qt6Svg",
        "Qt6WaylandClient",
        "Qt6XcbQpa",
        "VCRUNTIME140",
        "VCRUNTIME140_1",
        "icudata",
        "icui18n",
        "icuuc",
        "pyside6",
        "pyside6qml",
    }
)
_EXAMPLES = 5
_DOWNLOAD_STACK = ("huggingface_hub", "hf_xet", "tqdm")
_LANGID_DATA = "py3langid/data/"
_CACERT = "certifi/cacert.pem"
_NOTICES = "THIRD_PARTY_NOTICES.txt"
_HEADER = re.compile(r"^== .* ==$")
_DIST_HEADER = re.compile(r"^== (\S+) (\S+) ==$")
# What stands under a distribution whose licence is not there: none, or in Qt's section.
_NO_LICENCE = "(no licence file in its metadata)"
_QT_NOTICE = "(its licence is in the section on Qt for Python and Qt)"
_QT_SECTION = "== Qt for Python and Qt "
_QT_FILES = "Bundled distributions: "
_OWN_SECTIONS = (
    "llama.cpp",
    "CPython",
    "Bundled fonts",
    "Qt for Python and Qt",
    "Qt licence LGPL-3.0",
    "Qt licence GPL-3.0",
)
_SYSTEM_HEADER = re.compile(r"^== \S+ \S+ \(system library\) ==$")
_SYSTEM_FILES = "Bundled files: "
_COMMON_LICENCE = "== Licence text of "
_SHARED_LIB = re.compile(r"\.so(\.\d+)*$")
_EXTENSION_DIR = re.compile(r"^python3\.\d+/lib-dynload/")
_GLIBC = re.compile(r"\b(GLIBC|GLIBCXX)_(\d+(?:\.\d+)*)\b")
_README_FLOOR = re.compile(r"glibc\s*(?:≥|>=)\s*(\d+(?:\.\d+)+)", re.IGNORECASE)
# The glibc of the oldest build image the release supports (ubuntu-22.04). When
# that image is retired, this and README's floor move in one commit.
GLIBC_TARGET = (2, 35)


class _Embedded(Protocol):
    """PyInstaller's reader of the PYZ inside the archive."""

    toc: dict[str, object]


class _CArchive(Protocol):
    """PyInstaller's reader of an executable's archive."""

    toc: dict[str, tuple[int, int, int, int, str]]

    def extract(self, name: str) -> bytes:
        """The entry's bytes, decompressed."""
        ...

    def open_embedded_archive(self, name: str) -> _Embedded:
        """A reader of the embedded archive ``name``."""
        ...


class _Readers(Protocol):
    """``PyInstaller.archive.readers``."""

    CArchiveReader: Callable[[str], _CArchive]


def _import(name: str) -> object:
    return importlib.import_module(name)


def _carchive(asset: Path) -> _CArchive:
    """PyInstaller's reader of ``asset``, loaded by name: PyInstaller is a build tool."""
    readers = cast("_Readers", _import("PyInstaller.archive.readers"))
    return readers.CArchiveReader(str(asset))


def archive_entries(asset: Path) -> dict[str, Callable[[], bytes]]:
    """Every entry of the asset's archive by its ``/``-separated name, read on demand."""
    reader = _carchive(asset)
    return {name.replace("\\", "/"): functools.partial(reader.extract, name) for name in reader.toc}


def pyz_names(asset: Path) -> set[str]:
    """The module names in the asset's embedded PYZ archives."""
    reader = _carchive(asset)
    return {
        module
        for name, entry in reader.toc.items()
        if entry[4] == _PYZ_TYPE
        for module in reader.open_embedded_archive(name).toc
    }


def _basename(name: str) -> str:
    return name.rsplit("/", 1)[-1].lower()


def _is_vulkan_loader(name: str) -> bool:
    base = _basename(name)
    return base == "vulkan-1.dll" or base.startswith("libvulkan.so")


def _staged_checks(
    entries: Entries, native_root: Path, shipped: Iterable[str]
) -> tuple[list[str], list[str]]:
    lines: list[str] = []
    failures: list[str] = []
    for dir_name in shipped:
        files = _set_files(native_root, dir_name)
        equal = 0
        for path in files:
            key = f"llama_cpp/{dir_name}/{path.name}"
            read = entries.get(key)
            if read is None:
                failures.append(f"{key} is staged but not in the archive")
            elif hashlib.sha256(read()).hexdigest() != sha256_file(path):
                failures.append(f"{key} differs from the staged file")
            else:
                equal += 1
        lines.append(f"{dir_name}: {equal} of {len(files)} staged files shipped as staged")
    return lines, failures


def _set_duplicates(entries: Entries) -> list[str]:
    """Entries of one set dir with the same bytes as an earlier one (a soname copy)."""
    seen: dict[tuple[str, str], str] = {}
    found: list[str] = []
    for name in sorted(entries):
        match = _SET_DIR.match(name)
        if match:
            key = (match[1], hashlib.sha256(entries[name]()).hexdigest())
            if key in seen:
                found.append(f"{name} = {seen[key]}")
            else:
                seen[key] = name
    return found


def _archive_counts(entries: Entries, staged: set[str], platform: str) -> dict[str, list[str]]:
    names = sorted(entries)
    outside = [name for name in names if not _SET_DIR.match(name)]
    counts = {
        "native outside the set dirs": [
            name for name in outside if _basename(name).startswith(_NATIVE_PREFIXES)
        ],
        "mtmd": [name for name in names if _basename(name).startswith(_MTMD_PREFIXES)],
        "Vulkan loader": [name for name in names if _is_vulkan_loader(name)],
    }
    if platform == "linux":
        staged_copies = [name for name in outside if _basename(name) in staged]
        counts["duplicates"] = [*_set_duplicates(entries), *staged_copies]
    return counts


def g3(entries: Entries, native_root: Path, manifest: Path, platform: str) -> GateResult:
    """G3: the archive ships each staged set as staged, and nothing the loader could find first.

    On Linux it also ships the libraries Qt needs to start on X11: the boots run
    offscreen and cannot miss them.

    Returns:
        The gate's result; ``scanned`` counts the archive's entries.
    """
    fields = cast("dict[str, object]", json.loads(manifest.read_text(encoding="utf-8")))
    linux_vulkan = fields.get("linux_vulkan") is True
    skipped = SET_DIRS["vulkan"] if platform == "linux" and not linux_vulkan else None
    shipped = [dir_name for dir_name in SET_DIRS.values() if dir_name != skipped]
    staged = {path.name.lower() for d in SET_DIRS.values() for path in _set_files(native_root, d)}
    lines, failures = _staged_checks(entries, native_root, shipped)
    for what, found in _archive_counts(entries, staged, platform).items():
        lines.append(f"{what}: {len(found)}")
        if found:
            failures.append(f"{what}: {len(found)} ({', '.join(found[:_EXAMPLES])})")
    present = {match[1] for name in entries if (match := _SET_DIR.match(name))}
    lines.append(f"set dirs in the archive: {', '.join(sorted(present)) or 'none'}")
    if SET_DIRS["legacy"] not in present:
        failures.append("no legacy set in the archive")
    if platform == "linux" and (SET_DIRS["vulkan"] in present) != linux_vulkan:
        failures.append(
            f"lib_vulkan in the archive: {SET_DIRS['vulkan'] in present}, "
            f"the manifest's linux_vulkan: {linux_vulkan}"
        )
    if platform == "linux":
        missing = [name for name in _X11_LIBS if name not in entries]
        lines.append(f"X11 libraries: {len(_X11_LIBS) - len(missing)} of {len(_X11_LIBS)}")
        if missing:
            failures.append(f"X11 libraries not bundled: {', '.join(missing)}")
    return GateResult("g3", len(entries), lines, failures)


def _declared(pyproject: Path) -> set[str]:
    data = cast("dict[str, dict[str, list[str]]]", tomllib.loads(pyproject.read_text("utf-8")))
    names = (_NAME.match(dep) for dep in data.get("project", {}).get("dependencies", []))
    return {normalize(name[1]) for name in names if name}


def _top_count(names: Iterable[str], top: str) -> int:
    return sum(1 for name in names if re.split(r"[/.]", name, maxsplit=1)[0] == top)


def _stack_checks(
    entries: Entries, pyz: set[str], declared: set[str]
) -> tuple[list[str], list[str]]:
    """The data the language classifier loads, and the download stack the app ships."""
    data = sum(1 for name in entries if name.startswith(_LANGID_DATA))
    lines = [f"py3langid data files: {data}"]
    failures: list[str] = []
    if "py3langid" in declared and not data:
        failures.append(f"py3langid is declared but no {_LANGID_DATA} file is bundled")
    dropped = "huggingface-hub" not in declared
    for top in _DOWNLOAD_STACK:
        count = _top_count(entries, top) + _top_count(pyz, top)
        lines.append(f"{top}: {count}")
        if dropped and count:
            failures.append(f"{top}: {count}, expected 0")
    httpx = _top_count(pyz, "httpx")
    cacert = sum(1 for name in entries if name == _CACERT or name.endswith(f"/{_CACERT}"))
    lines += [f"httpx: {httpx}", f"{_CACERT}: {cacert}"]
    if dropped and not httpx:
        failures.append("httpx: 0 modules in the PYZ")
    if dropped and not cacert:
        failures.append(f"{_CACERT}: 0 entries")
    return lines, failures


def _qt_part(name: str, qml_folders: set[str]) -> str | None:
    """The part of Qt the archive's file ``name`` belongs to, or None for a file not Qt's.

    A QML file belongs to the nearest folder above it that is a module's.
    """
    place = _QT_PLACE.match(name)
    if place and place[1] == "plugins":
        stem = name.rsplit("/", 1)[-1].split(".", 1)[0]
        return f"plugin {place[2]}/{stem.removeprefix('lib')}"
    if place:
        folder = place[2]
        while folder not in qml_folders and "/" in folder:
            folder = folder.rpartition("/")[0]
        return f"QML module {folder if folder in qml_folders else place[2]}"
    library = _QT_LIBRARY.match(name)
    if library and (name.startswith(_QT_HOME) or library[1].startswith("Qt6")):
        return f"library {library[1]}"
    return f"file {name}" if name.startswith(_QT_HOME) else None


def _qt_checks(entries: Entries, platform: str) -> tuple[list[str], list[str]]:
    """Qt's parts in the archive against those the app uses: none besides, and none missing.

    A missing QML module or plugin shows only when the app reaches for it.
    """
    wanted = {f"QML module {name}" for name in stage_native.QT_QML_MODULES}
    wanted |= {f"plugin {name}" for name in stage_native.QT_PLUGINS[platform]}
    wanted |= {f"library {name}" for name in stage_native.QT_PYTHON_MODULES}
    folders = {
        place[2]
        for name in entries
        if name.endswith("/qmldir") and (place := _QT_PLACE.match(name)) and place[1] == "qml"
    }
    parts = {part for name in entries if (part := _qt_part(name, folders))}
    other = parts - wanted - {f"library {name}" for name in _QT_LIBRARIES}
    failures = [f"Qt {part} is bundled but not on the list of what the app uses" for part in other]
    if parts:
        failures += [f"Qt {part} is on the list but not bundled" for part in wanted - parts]
    return [f"Qt parts: {len(parts)}, {len(other)} outside the list"], sorted(failures)


def _sections(text: str) -> list[tuple[str, str]]:
    """``(header, body)`` of each ``== … ==`` section of a notices file."""
    sections: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        if _HEADER.match(line):
            sections.append((line, []))
        elif sections:
            sections[-1][1].append(line)
    return [(header, "\n".join(body).strip()) for header, body in sections]


def _section_failures(sections: list[tuple[str, str]]) -> list[str]:
    failures: list[str] = []
    for name in _OWN_SECTIONS:
        bodies = [body for header, body in sections if header.startswith(f"== {name} ")]
        if not bodies:
            failures.append(f"no {name} section in the notices")
        elif not bodies[0]:
            failures.append(f"the {name} section is empty")
    return failures


def _qt_names(sections: list[tuple[str, str]]) -> set[str]:
    """The distributions whose licence the section on Qt gives, by its first line."""
    return {
        normalize(entry.split(" ", 1)[0])
        for header, body in sections
        if header.startswith(_QT_SECTION)
        for entry in body.split("\n", 1)[0].removeprefix(_QT_FILES).split(", ")
    }


def _notice_checks(entries: Entries, pyz: set[str]) -> tuple[list[str], list[str]]:
    """The notices' distributions against the archive's, by the bundling step's own mapping."""
    found = stage_native.distributions_for(sorted({*entries, *pyz}))
    bundled = {normalize(name): name for name in found}
    read = entries.get(_NOTICES)
    if read is None:
        return [f"distributions: {len(bundled)}"], [f"no {_NOTICES} in the archive"]
    sections = _sections(read().decode("utf-8"))
    heads = [(match[1], body) for header, body in sections if (match := _DIST_HEADER.match(header))]
    noticed = {normalize(name): name for name, _body in heads}
    counts = f"distributions: {len(bundled)} / notices: {len(noticed)}"
    lines = [counts]
    failures = [counts] if not bundled or bundled.keys() != noticed.keys() else []
    failures += [
        f"{bundled[k]} is bundled but has no notice"
        for k in sorted(bundled.keys() - noticed.keys())
    ]
    failures += [
        f"{noticed[k]} has a notice but is not bundled"
        for k in sorted(noticed.keys() - bundled.keys())
    ]
    bare = [name for name, body in heads if body in {"", _NO_LICENCE, _QT_NOTICE}]
    by_qt = _qt_names(sections)
    covered = [name for name in bare if normalize(name) in by_qt]
    lines.append(f"licence in the Qt section: {', '.join(covered) or 'none'}")
    failures += [
        f"the notice of {name} holds no licence text" for name in bare if name not in covered
    ]
    return lines, [*failures, *_section_failures(sections)]


def _is_system_library(name: str, entries: Entries) -> bool:
    """Whether nothing but the build machine accounts for the archive's library ``name``.

    A staged set, the interpreter's extension modules, a distribution's files, a
    link to another entry and a library equal to the interpreter's own are
    accounted for.
    """
    if not _SHARED_LIB.search(name) or _SET_DIR.match(name) or _EXTENSION_DIR.match(name):
        return False
    if stage_native.distributions_for([name]):
        return False
    data = entries[name]()
    if data.rstrip(b"\0") in {entry.encode() for entry in entries}:
        return False
    own = Path(sys.base_prefix) / "lib" / name
    return not (own.is_file() and own.read_bytes() == data)


def _system_checks(entries: Entries) -> tuple[list[str], list[str]]:
    """The notices' system libraries against those the archive holds, each with its licence.

    A package's section is its file list and source, an empty line, then its licence.
    """
    bundled = {name for name in entries if _is_system_library(name, entries)}
    read = entries.get(_NOTICES)
    sections = _sections(read().decode("utf-8") if read else "")
    packages = [(header, body) for header, body in sections if _SYSTEM_HEADER.match(header)]
    noticed = {
        name
        for _header, body in packages
        for name in body.split("\n", 1)[0].removeprefix(_SYSTEM_FILES).split(", ")
    }
    lines = [
        f"system libraries: {len(bundled)} / in notices: {len(noticed)}, {len(packages)} packages"
    ]
    failures = [
        f"{name} is a bundled system library but no notice names it"
        for name in sorted(bundled - noticed)
    ]
    failures += [
        f"{name} has a system library notice but is not bundled"
        for name in sorted(noticed - bundled)
    ]
    failures += [
        f"the {header.strip('= ')} section holds no licence text"
        for header, body in packages
        if not body.partition("\n\n")[2].strip()
    ]
    failures += [
        f"the {header.strip('= ')} section is empty"
        for header, body in sections
        if header.startswith(_COMMON_LICENCE) and not body
    ]
    if not bundled:
        failures.append("no system library found in the archive")
    return lines, failures


def g4(entries: Entries, pyz: set[str], pyproject: Path, platform: str) -> GateResult:
    """G4: what other changes own is bundled as they left it, and the notices cover the bundle.

    Of Qt it holds the parts the app uses and no other.

    A Linux build bundles libraries of the build machine's packages; one without
    any was misread, so it fails.

    Returns:
        The gate's result; ``scanned`` counts archive entries and PYZ modules.
    """
    stack_lines, stack_failures = _stack_checks(entries, pyz, _declared(pyproject))
    qt_lines, qt_failures = _qt_checks(entries, platform)
    notice_lines, notice_failures = _notice_checks(entries, pyz)
    system_lines, system_failures = _system_checks(entries) if platform == "linux" else ([], [])
    return GateResult(
        "g4",
        len(entries) + len(pyz),
        [*stack_lines, *qt_lines, *notice_lines, *system_lines],
        [*stack_failures, *qt_failures, *notice_failures, *system_failures],
    )


def g5(asset: Path) -> GateResult:
    """G5: the asset's size within the budget of the OS its magic bytes name.

    Returns:
        The gate's result; ``scanned`` is 1.
    """
    with asset.open("rb") as source:
        magic = source.read(len(_ELF_MAGIC))
    platform = "linux" if magic == _ELF_MAGIC else "win32" if magic.startswith(_PE_MAGIC) else None
    size = asset.stat().st_size
    lines = [f"{asset.name}: {size} bytes, {platform or 'neither PE nor ELF'}"]
    if platform is None:
        return GateResult("g5", 1, lines, [f"{asset.name} is neither a PE nor an ELF file"])
    return GateResult("g5", 1, lines, check_binary.size_problems(size, platform))


def readme_glibc_floor(text: str) -> str | None:
    """The one glibc floor README states (``glibc ≥ 2.35``); None for none or several."""
    found = [match[1] for match in _README_FLOOR.finditer(text)]
    return found[0] if len(found) == 1 else None


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split("."))


def _dotted(version: tuple[int, ...] | None) -> str:
    return ".".join(str(part) for part in version) if version else "none"


def _glibc_maxima(lines: Iterable[str], into: dict[str, tuple[int, ...]]) -> None:
    for line in lines:
        for match in _GLIBC.finditer(line):
            version = _version(match[2])
            into[match[1]] = max(into.get(match[1], version), version)


def _elf_files(entries: Entries, asset: Path, tmp: Path) -> Iterator[tuple[str, Path]]:
    """``(set dir or other, path)`` of every ELF entry, written to ``tmp``, and of the asset."""
    for index, name in enumerate(sorted(entries)):
        data = entries[name]()
        if data.startswith(_ELF_MAGIC):
            path = tmp / f"{index}.elf"
            _ = path.write_bytes(data)
            match = _SET_DIR.match(name)
            yield (f"llama_cpp/{match[1]}" if match else "other"), path
    with asset.open("rb") as source:
        if source.read(len(_ELF_MAGIC)) == _ELF_MAGIC:
            yield "other", asset


def _readme_failures(readme: Path, top: tuple[int, ...] | None) -> tuple[list[str], list[str]]:
    floor = readme_glibc_floor(readme.read_text(encoding="utf-8"))
    lines = [f"{readme.name} glibc floor: {floor or 'none'}"]
    if floor is None or _version(floor) != top:
        return lines, [
            f"{readme.name} states glibc floor {floor or 'none'}; the asset needs {_dotted(top)}"
        ]
    return lines, []


def g6(
    entries: Entries, asset: Path, readme: Path | None, objdump: str, tool_lines: ToolLines
) -> GateResult:
    """G6: the newest glibc any ELF file needs, held to the target and, on a tag run, to README.

    Returns:
        The gate's result; ``scanned`` counts the ELF files read.
    """
    per_set: dict[str, dict[str, tuple[int, ...]]] = {}
    scanned = 0
    with tempfile.TemporaryDirectory(prefix="release-gate-") as tmp:
        for set_name, path in _elf_files(entries, asset, Path(tmp)):
            scanned += 1
            _glibc_maxima(tool_lines([objdump, "-T", str(path)]), per_set.setdefault(set_name, {}))
    overall: dict[str, tuple[int, ...]] = {}
    for maxima in per_set.values():
        for kind, version in maxima.items():
            overall[kind] = max(overall.get(kind, version), version)
    lines = [f"ELF files: {scanned}"]
    lines += [f"{name}: {_format(maxima)}" for name, maxima in sorted(per_set.items())]
    lines.append(f"overall: {_format(overall)}")
    failures: list[str] = []
    top = overall.get("GLIBC")
    if top is None:
        failures.append(f"no GLIBC version read from any of {scanned} ELF files")
    elif top > GLIBC_TARGET:
        holders = [name for name, maxima in sorted(per_set.items()) if maxima.get("GLIBC") == top]
        failures.append(
            f"GLIBC_{_dotted(top)} is above the target {_dotted(GLIBC_TARGET)} "
            f"(needed in {', '.join(holders)})"
        )
    if readme is not None:
        readme_lines, readme_failures = _readme_failures(readme, top)
        lines += readme_lines
        failures += readme_failures
    return GateResult("g6", scanned, lines, failures)


def _format(maxima: dict[str, tuple[int, ...]]) -> str:
    return " ".join(f"{kind}_{_dotted(v)}" for kind, v in sorted(maxima.items())) or "none"


# Runs of the built binary: a boot that must outlive its window, and the self-test.
STILL_RUNNING = 124
_BOOT_TIMEOUT_S = 40.0
# The self-test imports every module, under an emulator that models the CPU in software.
_SELF_TEST_TIMEOUT_S = 900.0
_APP_DATA_ENV = ("LOCALAPPDATA", "XDG_DATA_HOME", "HOME", "USERPROFILE")
_LOG_GLOB = "docsummarizer_*.log"
_BOOT_SETS = (native.SET_VULKAN, native.SET_CPU, native.SET_LEGACY)
_NOT_REACHED = "emulation did not reach the child process"
_SOURCE_PKG = "src/docsummarizer"
_HUB_HEADERS = {"Accept-Encoding": "identity"}


def _kill_tree(pid: int) -> None:
    if sys.platform == "win32":
        taskkill = shutil.which("taskkill") or "taskkill"
        _ = subprocess.run(
            [taskkill, "/F", "/T", "/PID", str(pid)], capture_output=True, check=False
        )
    else:
        os.killpg(pid, signal.SIGKILL)


def _run_bounded(cmd: list[str], env: Mapping[str, str], timeout: float = _BOOT_TIMEOUT_S) -> int:
    """Run ``cmd`` for at most ``timeout`` seconds.

    Returns:
        Its exit code, or 124 when it still ran at the timeout and its process
        tree was killed (a onefile binary runs as a parent and a child).
    """
    with subprocess.Popen(
        cmd,
        env=dict(env),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=sys.platform != "win32",
    ) as child:
        try:
            return child.wait(timeout)
        except subprocess.TimeoutExpired:
            _kill_tree(child.pid)
            _ = child.wait()
            return STILL_RUNNING


def _boot_env(app_data: Path, set_name: str) -> dict[str, str]:
    """This environment with fresh app data, offscreen Qt and the set to request."""
    return {
        **os.environ,
        **dict.fromkeys(_APP_DATA_ENV, str(app_data)),
        "QT_QPA_PLATFORM": "offscreen",
        "QT_QUICK_BACKEND": "software",
        native.NATIVE_SET_ENV: set_name,
    }


def _case(requested: str, answer: Mapping[str, object], *, emulated: bool = False) -> str | None:
    """Which accepted answer a request for ``requested`` got; None for a wrong one.

    A Vulkan request on a machine without the Vulkan loader answers with the
    CPU set; with the loader and no device it keeps the Vulkan set. On an
    emulated CPU without AVX2 the CPU check outranks any override, so the one
    accepted answer is the legacy set for that reason.
    """
    got = (answer.get("set"), answer.get("reason"))
    if emulated:
        lacks_avx2 = got == (native.SET_LEGACY, native.REASON_CPU_LACKS_AVX2)
        return f"{requested} case: cpu lacks avx2" if lacks_avx2 else None
    if got == (requested, native.REASON_OVERRIDE):
        if requested != native.SET_VULKAN:
            return f"{requested} case: override"
        return f"vulkan case: loader, {answer.get('gpu_device_count')} devices"
    if requested == native.SET_VULKAN and got == (native.SET_CPU, native.REASON_VULKAN_LOAD_FAILED):
        return "vulkan case: no loader"
    return None


def _native_record(app_data: Path) -> dict[str, object] | str | None:
    """The last native line the app logs under ``app_data`` hold.

    Returns:
        The selection it records, or the line itself when it is no record: the
        app logs a set that did not load in plain words. None without a line.
    """
    record: dict[str, object] | str | None = None
    for log in sorted(app_data.rglob(_LOG_GLOB)):
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            _, found, text = line.partition(native.NATIVE_LOG_PREFIX)
            if found:
                record = (
                    cast("dict[str, object]", json.loads(text))
                    if text.startswith("{")
                    else native.NATIVE_LOG_PREFIX + text
                )
    return record


def _foreign(record: Mapping[str, object]) -> list[str]:
    """The loaded llama/ggml modules outside the record's set dir."""
    home = Path(os.path.normcase(str(record.get("lib_dir", ""))))
    return [
        module
        for module in cast("list[str]", record.get("modules", []))
        if Path(module).name.lower().startswith(_NATIVE_PREFIXES)
        and not Path(os.path.normcase(module)).is_relative_to(home)
    ]


def _boot_verdict(
    set_name: str, code: int, record: Mapping[str, object] | str | None
) -> tuple[list[str], list[str]]:
    lines = [f"{set_name}: exit {code}"]
    failures: list[str] = []
    if code != STILL_RUNNING:
        failures.append(f"{set_name}: exited {code} inside the {_BOOT_TIMEOUT_S:g} s boot window")
    if record is None:
        failures.append(f"{set_name}: no {native.NATIVE_LOG_PREFIX.strip()} line in the log")
        return lines, failures
    if isinstance(record, str):
        failures.append(f"{set_name}: {record}")
        return lines, failures
    case = _case(set_name, record)
    answer = f"{record.get('set')}/{record.get('reason')}"
    lines.append(f"{case or 'wrong set'}: {answer}, modules {record.get('module_count')}")
    if case is None:
        failures.append(f"{set_name}: answered {answer}")
    foreign = [f"{set_name}: foreign module {module}" for module in _foreign(record)]
    return [*lines, *foreign], [*failures, *foreign]


def g7(asset: Path) -> GateResult:
    """G7: boot the binary once per library set; it must still run and log its set's native line.

    Returns:
        The gate's result; ``scanned`` counts the boots.
    """
    lines: list[str] = []
    failures: list[str] = []
    for set_name in _BOOT_SETS:
        with tempfile.TemporaryDirectory(
            prefix="release-gate-boot-", ignore_cleanup_errors=True
        ) as tmp:
            app_data = Path(tmp)
            code = _run_bounded(
                [str(asset.resolve())], _boot_env(app_data, set_name), _BOOT_TIMEOUT_S
            )
            record = _native_record(app_data)
        boot_lines, boot_failures = _boot_verdict(set_name, code, record)
        lines += boot_lines
        failures += boot_failures
    return GateResult("g7", len(_BOOT_SETS), lines, failures)


def source_modules(package_dir: Path, prefix: str | None = None) -> list[str]:
    """Every module of the package in ``package_dir``, from its source tree, importing nothing."""
    prefix = f"{package_dir.name}." if prefix is None else prefix
    names: list[str] = []
    for info in pkgutil.iter_modules([str(package_dir)], prefix):
        names.append(info.name)
        if info.ispkg:
            names += source_modules(package_dir / info.name.rpartition(".")[2], f"{info.name}.")
    return sorted(names)


def _manifest_pin(manifest: Path) -> str:
    return str(
        cast("dict[str, object]", json.loads(manifest.read_text(encoding="utf-8")))[
            "llama_cpp_python"
        ]
    )


@dataclass(frozen=True)
class _SelfTest:
    """One binary's self-test runs, with the versions the build expects."""

    asset: Path
    pin: str
    app_version: str
    run: Run

    def report(
        self, set_name: str, emulator: Sequence[str] = ()
    ) -> tuple[int, dict[str, object] | None]:
        """The exit code and the report of one self-test run with ``set_name`` requested."""
        with tempfile.TemporaryDirectory(
            prefix="release-gate-self-test-", ignore_cleanup_errors=True
        ) as tmp:
            app_data = Path(tmp)
            report = app_data / "report.json"
            env = {
                **_boot_env(app_data, set_name),
                selftest.SELF_TEST_ENV: str(report),
                selftest.LLAMA_CPP_ENV: self.pin,
                selftest.APP_VERSION_ENV: self.app_version,
            }
            code = self.run([*emulator, str(self.asset.resolve())], env, _SELF_TEST_TIMEOUT_S)
            text = report.read_text(encoding="utf-8") if report.is_file() else None
        return code, None if text is None else cast("dict[str, object]", json.loads(text))


def _check_failures(label: str, code: int, report: Mapping[str, object]) -> list[str]:
    checks = cast("dict[str, dict[str, object]]", report.get("checks", {}))
    failures: list[str] = []
    if code != 0:
        failures.append(f"{label}: the self-test exited {code}")
    failed = sorted(name for name, check in checks.items() if check.get("ok") is not True)
    if report.get("ok") is not True:
        failures.append(f"{label}: the report is not ok (failed: {', '.join(failed) or 'none'})")
    language = checks.get("language", {}).get("language")
    if language != "German":
        failures.append(f"{label}: German text detected as {language}")
    imports = checks.get("modules", {}).get("failures")
    if imports != []:
        failures.append(f"{label}: module imports failed: {imports}")
    return failures


def _report_verdict(
    label: str,
    set_name: str,
    run: tuple[int, dict[str, object] | None],
    expected: list[str],
    *,
    emulated: bool = False,
) -> tuple[list[str], list[str]]:
    """What one self-test run printed and how it failed, against the source walk ``expected``."""
    code, report = run
    if report is None:
        return [f"{label}: exit {code}, no report"], [f"{label}: exited {code}, no report"]
    checks = cast("dict[str, dict[str, object]]", report.get("checks", {}))
    case = _case(set_name, checks.get("native", {}), emulated=emulated)
    found = set(cast("list[str]", checks.get("modules", {}).get("found", [])))
    missing = sorted(set(expected) - found)
    extra = sorted(found - set(expected))
    lines = [f"{label}: exit {code}, {case or 'wrong set'}, modules {len(found)}"]
    lines += [f"{label}: missing module {name}" for name in missing]
    lines += [f"{label}: extra module {name}" for name in extra]
    failures = _check_failures(label, code, report)
    if case is None:
        native_check = checks.get("native", {})
        failures.append(f"{label}: answered {native_check.get('set')}/{native_check.get('reason')}")
    if missing or extra:
        failures.append(
            f"{label}: modules differ from the source ({len(missing)} missing, {len(extra)} extra)"
        )
    return lines, failures


def g8(
    asset: Path,
    *,
    emulator: list[str] | None,
    manifest: Path,
    app_version: str,
    source_pkg: Path,
) -> GateResult:
    """G8: the binary's self-test passes once per library set.

    With ``emulator``, the legacy set must also pass under it, and the CPU set
    must fail under it: an emulated CPU without AVX that still runs the CPU set
    never reached the child process.

    Returns:
        The gate's result; ``scanned`` counts the self-test runs.
    """
    expected = source_modules(source_pkg)
    tests = _SelfTest(asset, _manifest_pin(manifest), app_version, _run_bounded)
    lines = [f"source modules: {len(expected)}"]
    failures: list[str] = []
    runs = [(set_name, set_name, False, tests.report(set_name)) for set_name in _BOOT_SETS]
    if emulator:
        legacy = native.SET_LEGACY
        runs.append((f"{legacy} emulated", legacy, True, tests.report(legacy, emulator)))
    for label, set_name, emulated, result in runs:
        run_lines, run_failures = _report_verdict(
            label, set_name, result, expected, emulated=emulated
        )
        lines += run_lines
        failures += run_failures
    if emulator:
        control = tests.report(native.SET_CPU, emulator)
        _, control_failures = _report_verdict("cpu emulated", native.SET_CPU, control, expected)
        lines.append(
            f"cpu emulated (must fail): exit {control[0]}, failures {len(control_failures)}"
        )
        if not control_failures:
            failures.append(_NOT_REACHED)
        runs.append(("cpu emulated", native.SET_CPU, True, control))
    return GateResult("g8", len(runs), lines, failures)


def _run_text(command: list[str]) -> str:
    """A tool's standard output.

    Raises:
        ToolError: the tool is not on ``PATH``.
    """
    tool = shutil.which(command[0])
    if tool is None:
        msg = f"{command[0]} is not on PATH"
        raise ToolError(msg)
    return subprocess.run(
        [tool, *command[1:]], capture_output=True, text=True, encoding="utf-8", check=True
    ).stdout


def g9(tag: str, assets: list[Path], run: Callable[[list[str]], str] = _run_text) -> GateResult:
    """G9: each uploaded file is published on the release with the size it was built with.

    Returns:
        The gate's result; ``scanned`` counts the local files compared.
    """
    view = cast(
        "dict[str, list[dict[str, object]]]",
        json.loads(run(["gh", "release", "view", tag, "--json", "assets"])),
    )
    published = {str(asset.get("name")): asset.get("size") for asset in view.get("assets", [])}
    lines: list[str] = []
    failures: list[str] = []
    for path in assets:
        built = path.stat().st_size
        size = published.get(path.name)
        lines.append(f"{path.name}: built {built}, published {'absent' if size is None else size}")
        if size is None:
            failures.append(f"{path.name} is not published on {tag}")
        elif size != built:
            failures.append(f"{path.name}: published {size} bytes, built {built}")
    return GateResult("g9", len(assets), lines, failures)


def _header(headers: Mapping[str, str], name: str) -> str:
    return headers.get(name, "")


def g10(entries: Sequence[ModelConfig] | None = None) -> GateResult:
    """G10: every catalog pin still names the file the hub serves, by its sha256 and size.

    Returns:
        The gate's result; ``scanned`` counts the entries checked.
    """
    checked = CATALOG if entries is None else entries
    lines: list[str] = []
    failures: list[str] = []
    for entry in checked:
        response = httpx.head(download_url(entry), follow_redirects=False, headers=_HUB_HEADERS)
        etag = _header(response.headers, "x-linked-etag").strip('"')
        size = _header(response.headers, "x-linked-size")
        lines.append(
            f"{entry.id}: x-linked-etag {etag or 'absent'}, x-linked-size {size or 'absent'}"
        )
        if etag != entry.sha256:
            failures.append(
                f"{entry.id}: the hub serves sha256 {etag or 'none'}, pinned {entry.sha256}"
            )
        if not size.isdigit() or int(size) != entry.size_bytes:
            failures.append(
                f"{entry.id}: the hub serves {size or 'no'} bytes, pinned {entry.size_bytes}"
            )
    lines.append(f"entries checked: {len(checked)}")
    return GateResult("g10", len(checked), lines, failures)


class _Args(argparse.Namespace):
    """The parsed command line."""

    gate: str = ""
    native_root: Path = Path("build/native")
    manifest: Path = Path("native-libs.json")
    assets: list[Path] | None = None
    lock: Path = Path("release-requirements.txt")
    objdump: str | None = None
    tag_run: bool = False
    emulator: str | None = None
    tag: str | None = None
    platform: str = ""


def _objdump(args: _Args) -> str:
    """The objdump to run.

    Raises:
        SystemExit: none was given and none is on ``PATH``.
    """
    objdump = args.objdump or shutil.which("objdump") or shutil.which("llvm-objdump")
    if objdump is None:
        msg = "FAILED: no objdump on PATH; pass --objdump"
        raise SystemExit(msg)
    return objdump


def _asset(args: _Args) -> Path:
    """The one ``--asset`` path.

    Raises:
        SystemExit: no asset, or more than one, was given.
    """
    if not args.assets or len(args.assets) > 1:
        msg = f"FAILED: {args.gate} reads one built binary; pass --asset once"
        raise SystemExit(msg)
    return args.assets[0]


def _tag(args: _Args) -> str:
    """The ``--tag``.

    Raises:
        SystemExit: no tag was given.
    """
    if not args.tag:
        msg = f"FAILED: {args.gate} reads a published release; pass --tag"
        raise SystemExit(msg)
    return args.tag


def _run_g1(args: _Args) -> GateResult:
    return g1(args.native_root, args.platform, _objdump(args), _tool_lines)


def _run_g2(args: _Args) -> GateResult:
    return g2(args.native_root, args.manifest, Path(_PROJECT), args.lock)


def _run_g3(args: _Args) -> GateResult:
    return g3(archive_entries(_asset(args)), args.native_root, args.manifest, args.platform)


def _run_g4(args: _Args) -> GateResult:
    asset = _asset(args)
    return g4(archive_entries(asset), pyz_names(asset), Path(_PROJECT), args.platform)


def _run_g5(args: _Args) -> GateResult:
    return g5(_asset(args))


def _run_g6(args: _Args) -> GateResult:
    asset = _asset(args)
    readme = Path(_README) if args.tag_run else None
    return g6(archive_entries(asset), asset, readme, _objdump(args), _tool_lines)


def _run_g7(args: _Args) -> GateResult:
    return g7(_asset(args))


def _run_g8(args: _Args) -> GateResult:
    return g8(
        _asset(args),
        emulator=shlex.split(args.emulator) if args.emulator else None,
        manifest=args.manifest,
        app_version=docsummarizer.__version__,
        source_pkg=Path(_SOURCE_PKG),
    )


def _run_g9(args: _Args) -> GateResult:
    return g9(_tag(args), args.assets or [], _run_text)


def _run_g10(_args: _Args) -> GateResult:
    return g10()


_GATES: dict[str, Callable[[_Args], GateResult]] = {
    "g1": _run_g1,
    "g2": _run_g2,
    "g3": _run_g3,
    "g4": _run_g4,
    "g5": _run_g5,
    "g6": _run_g6,
    "g7": _run_g7,
    "g8": _run_g8,
    "g9": _run_g9,
    "g10": _run_g10,
}


def main(argv: list[str] | None = None) -> int:
    """Run the gate the command line names; 0 when it scanned something and nothing failed."""
    parser = argparse.ArgumentParser(description="Run one release gate.")
    _ = parser.add_argument("gate", choices=sorted(_GATES))
    _ = parser.add_argument("--native-root", type=Path, default=_Args.native_root)
    _ = parser.add_argument("--manifest", type=Path, default=_Args.manifest)
    _ = parser.add_argument(
        "--asset",
        dest="assets",
        type=Path,
        action="append",
        help="the built binary (g3-g8); g9: each uploaded file, once per file",
    )
    _ = parser.add_argument("--lock", type=Path, default=_Args.lock)
    _ = parser.add_argument("--objdump", help="the objdump to run (default: objdump on PATH)")
    _ = parser.add_argument(
        "--tag-run", action="store_true", help="g6: also hold README's glibc floor to the asset"
    )
    _ = parser.add_argument(
        "--emulator", help="g8: an emulator command line the legacy set must also pass under"
    )
    _ = parser.add_argument("--tag", help="g9: the release the files were uploaded to")
    args = parser.parse_args(argv, namespace=_Args())
    if HOST_PLATFORM is None:
        print(f"FAILED: no native sets are built for {sys.platform}")
        return 1
    args.platform = HOST_PLATFORM
    result = _GATES[args.gate](args)
    for line in result.lines:
        print(line)
    print(f"scanned: {result.scanned}")
    for failure in result.failures:
        print(f"FAILED: {failure}")
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
