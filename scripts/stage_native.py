#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Fetch, verify and stage the pinned llama.cpp library sets.

Reads ``native-libs.json``, downloads this OS's CPU and Vulkan wheels and the
sdist into ``<out>/downloads/``, and checks every sha256 and size before it
extracts anything. From each wheel it keeps only the libraries the loader
reaches from ``llama`` (the import table on Windows, ``DT_NEEDED`` on Linux),
never ``mtmd`` or a Vulkan loader, and writes them to ``<out>/lib`` (CPU) and
``<out>/lib_vulkan``. ``--legacy`` also builds the SSE4.2 set from the sdist
into ``<out>/lib_legacy``. It records the pinned version in
``native-version.txt`` and copies llama.cpp's LICENSE out of the sdist.

``DocSummarizer.spec`` imports its bundle helpers: the staged files to ship,
the filter for the copies dependency analysis hoists to the bundle root, the
list of the parts of Qt the app uses and the filter that leaves the others out,
and the licence notices of everything bundled: Qt's from ``assets/licences``,
since its wheels bring none, and on Linux those of the build machine's own
libraries too.

Standard library only: it runs before the package is installed.

Usage:
    python scripts/stage_native.py [--legacy] [--out build/native]
        [--manifest native-libs.json] [--print-wheel cpu|vulkan]
"""

from __future__ import annotations

import argparse
import fnmatch
import functools
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import sysconfig
import tarfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from platform import python_version
from typing import TYPE_CHECKING, BinaryIO, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

# Mirrors of docsummarizer.native's names: this script cannot import the package.
SET_DIRS = {"vulkan": "lib_vulkan", "cpu": "lib", "legacy": "lib_legacy"}
VERSION_RECORD = "native-version.txt"
LLAMA_LIB_NAMES = {"windows": "llama.dll", "linux": "libllama.so"}
LLAMA_LICENSE = "llama.cpp-LICENSE"
HOST_PLATFORM = {"win32": "windows", "linux": "linux"}.get(sys.platform)

_WHEEL_SETS = ("cpu", "vulkan")
_WHEEL_LIB = "llama_cpp/lib/"
_WHEEL_LIBS = "llama_cpp_python.libs/"
_REQUIRED_STEMS = ("llama", "ggml", "ggml-base", "ggml-cpu")
_LICENSE_PATTERN = "*/vendor/llama.cpp/LICENSE"
_ORIGIN = ("$ORIGIN", "${ORIGIN}")
_DOWNLOAD_TIMEOUT_S = 300
_CHUNK = 1 << 20
# The bundle's set folders, and the names of the libraries only a set folder may hold.
_SET_FOLDERS = "llama_cpp/lib*"
_NATIVE_PREFIXES = ("ggml", "llama", "libggml", "libllama")
_LICENCE_FILES = ("licen[cs]e*", "copying*", "notice*")
# Qt for Python's distributions, by the start of their names. Their wheels hold no
# licence text (Linux) or only a pointer to Qt's commercial terms (Windows), which
# are not the ones this app ships Qt under.
_QT_DISTRIBUTIONS = ("pyside6", "shiboken6")
_QT_COMMERCIAL = "licenseref-qt-commercial"
_QT_NOTICE = "(its licence is in the section on Qt for Python and Qt)"
QT_LICENCES = Path(__file__).resolve().parents[1] / "assets" / "licences"
# The parts of Qt for Python the app uses. PyInstaller's hooks collect every QML module
# and plugin of Qt; a build ships these and G4 fails on any other, so a new Qt release
# brings no part unseen. QML modules by folder: what the app's QML imports and what
# those import in turn. The folder list model is for the file dialog Qt draws itself
# on a Linux desktop that offers none.
QT_QML_MODULES = (
    "Qt/labs/folderlistmodel",
    "QtQml",
    "QtQml/Models",
    "QtQml/WorkerScript",
    "QtQuick",
    "QtQuick/Controls",
    "QtQuick/Controls/Basic",
    "QtQuick/Controls/Basic/impl",
    "QtQuick/Controls/impl",
    "QtQuick/Dialogs",
    "QtQuick/Dialogs/quickimpl",
    "QtQuick/Layouts",
    "QtQuick/Shapes",
    "QtQuick/Templates",
)
# Plugins by folder and name: the windows, Linux's typing and native file dialogs.
QT_PLUGINS = {
    "linux": (
        "platforminputcontexts/composeplatforminputcontextplugin",
        "platforminputcontexts/ibusplatforminputcontextplugin",
        "platforms/qoffscreen",
        "platforms/qwayland",
        "platforms/qxcb",
        "platformthemes/qgtk3",
        "platformthemes/qxdgdesktopportal",
        "wayland-decoration-client/adwaita",
        "wayland-decoration-client/bradient",
        "wayland-graphics-integration-client/qt-plugin-wayland-egl",
        "wayland-shell-integration/xdg-shell",
        "xcbglintegrations/qxcb-egl-integration",
        "xcbglintegrations/qxcb-glx-integration",
    ),
    "windows": ("platforms/qoffscreen", "platforms/qwindows"),
}
# QtQuick's own import of QtOpenGL is the only one of these the app does not make.
QT_PYTHON_MODULES = ("QtCore", "QtGui", "QtNetwork", "QtOpenGL", "QtQml", "QtQuick")
_QT_FILE = re.compile(r"^PySide6/(?:Qt/)?(?:(qml|plugins)/)?(?:(.+)/)?([^/]+)$")
_LIBRARY_FILE = re.compile(r"^PySide6/(?:Qt/lib/)?[^/]+\.(?:dll|so)(?:\.|$)", re.IGNORECASE)

# A package's version and the source package it was built from, as dpkg-query prints them.
_PACKAGE_FIELDS = "${Package}\t${Version}\t${source:Package}\t${source:Version}\n"
_SHARE = Path("/usr/share")
_COMMON_LICENCE = re.compile(r"/usr/share/common-licenses/([A-Za-z0-9.+-]*[A-Za-z0-9])")

# ELF64 little-endian: header fields, section header layout, dynamic tags.
_ELF_SHOFF = struct.Struct("<Q")
_ELF_SHENT = struct.Struct("<HH")
_ELF_SECTION = struct.Struct("<IIQQQQIIQQ")
_ELF_DYN = struct.Struct("<qQ")
_SHT_DYNAMIC = 6
_DT_NULL, _DT_NEEDED, _DT_RPATH, _DT_RUNPATH = 0, 1, 15, 29
# PE32+: the optional header's import directory entry and a section's address fields.
_PE32_PLUS = 0x20B
_PE_IMPORT_DIR = 120
_PE_SECTION = 40
_PE_DESCRIPTOR = 20


class StageError(Exception):
    """Staging cannot go on; the message names the file or field at fault."""


@dataclass(frozen=True)
class Artifact:
    """One downloadable file of the manifest."""

    url: str
    sha256: str
    size: int

    @property
    def filename(self) -> str:
        """The file name the URL ends in."""
        return self.url.rsplit("/", 1)[-1]


def _child(node: object, key: str) -> object | None:
    return cast("dict[str, object]", node).get(key) if isinstance(node, dict) else None


def _field(manifest: Mapping[str, object], *path: str) -> object:
    node: object = manifest
    for key in path:
        node = _child(node, key)
        if node is None:
            msg = f"manifest has no {'.'.join(path)}"
            raise StageError(msg)
    return node


def _artifact(manifest: Mapping[str, object], *path: str) -> Artifact:
    url, sha256, size = (_field(manifest, *path, key) for key in ("url", "sha256", "bytes"))
    if not (isinstance(url, str) and isinstance(sha256, str) and isinstance(size, int)):
        msg = f"manifest {'.'.join(path)} needs a string url and sha256 and an int bytes"
        raise StageError(msg)
    return Artifact(url, sha256, size)


def _cstr(data: bytes, offset: int) -> str:
    return data[offset : data.index(b"\0", offset)].decode("utf-8")


def elf_dynamic(data: bytes) -> tuple[list[str], list[str]]:
    """The ``DT_NEEDED`` names and the ``DT_RPATH`` / ``DT_RUNPATH`` entries of an ELF file.

    Raises:
        StageError: the bytes are not a 64-bit little-endian ELF file.
    """
    if data[:4] != b"\x7fELF" or data[4:6] != b"\x02\x01":
        msg = "not a 64-bit little-endian ELF file"
        raise StageError(msg)
    (table,) = cast("tuple[int]", _ELF_SHOFF.unpack_from(data, 0x28))
    entry, count = cast("tuple[int, int]", _ELF_SHENT.unpack_from(data, 0x3A))
    sections = [
        cast("tuple[int, ...]", _ELF_SECTION.unpack_from(data, table + index * entry))
        for index in range(count)
    ]
    needed: list[str] = []
    rpath: list[str] = []
    for section in sections:
        if section[1] != _SHT_DYNAMIC:
            continue
        strings = sections[section[6]][4]
        for pos in range(section[4], section[4] + section[5], _ELF_DYN.size):
            tag, value = cast("tuple[int, int]", _ELF_DYN.unpack_from(data, pos))
            if tag == _DT_NULL:
                break
            if tag == _DT_NEEDED:
                needed.append(_cstr(data, strings + value))
            elif tag in {_DT_RPATH, _DT_RUNPATH}:
                rpath.extend(_cstr(data, strings + value).split(":"))
    return needed, rpath


def pe_imports(data: bytes) -> list[str]:
    """The DLL names in a PE32+ file's import directory.

    Raises:
        StageError: the bytes are not a PE32+ file, or an address lies outside every section.
    """
    (header,) = struct.unpack_from("<I", data, 0x3C)
    if data[:2] != b"MZ" or data[header : header + 4] != b"PE\0\0":
        msg = "not a PE file"
        raise StageError(msg)
    count, optional_size = struct.unpack_from("<2xH12xH", data, header + 4)
    optional = header + 24
    (magic,) = struct.unpack_from("<H", data, optional)
    if magic != _PE32_PLUS:
        msg = "not a PE32+ file"
        raise StageError(msg)
    (directory,) = struct.unpack_from("<I", data, optional + _PE_IMPORT_DIR)
    table = optional + optional_size
    sections = [
        struct.unpack_from("<4I", data, table + index * _PE_SECTION + 8) for index in range(count)
    ]

    def offset(rva: int) -> int:
        for virtual_size, address, raw_size, raw in sections:
            if address <= rva < address + max(virtual_size, raw_size):
                return rva - address + raw
        msg = f"address {rva:#x} lies outside every section"
        raise StageError(msg)

    names: list[str] = []
    pos = offset(directory) if directory else -1
    while pos >= 0 and any(data[pos : pos + _PE_DESCRIPTOR]):
        (name,) = struct.unpack_from("<I", data, pos + 12)
        names.append(_cstr(data, offset(name)))
        pos += _PE_DESCRIPTOR
    return names


def _elf_needed(data: bytes, _name: str) -> list[str]:
    return elf_dynamic(data)[0]


def _pe_needed(data: bytes, _name: str) -> list[str]:
    return pe_imports(data)


def sha256_file(path: Path) -> str:
    """The hex sha256 of the file at ``path``, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _problem(path: Path, artifact: Artifact) -> str | None:
    size = path.stat().st_size
    if size != artifact.size:
        return f"{artifact.filename} is {size} bytes, the manifest says {artifact.size}"
    digest = sha256_file(path)
    if digest != artifact.sha256:
        return f"{artifact.filename} has sha256 {digest}, the manifest says {artifact.sha256}"
    return None


def _fetch(artifact: Artifact, dest: Path) -> Path:
    if dest.exists():
        problem = _problem(dest, artifact)
        if problem:
            msg = f"cached {problem}; delete {dest} to download it again"
            raise StageError(msg)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    try:
        # The manifest's fixed release URLs; tests serve file: URLs.
        with (
            cast(
                "BinaryIO", urllib.request.urlopen(artifact.url, timeout=_DOWNLOAD_TIMEOUT_S)
            ) as response,
            part.open("wb") as sink,
        ):
            shutil.copyfileobj(response, sink, _CHUNK)
    except OSError as exc:
        part.unlink(missing_ok=True)
        msg = f"downloading {artifact.url} failed: {exc}"
        raise StageError(msg) from exc
    problem = _problem(part, artifact)
    if problem:
        part.unlink()
        msg = f"downloaded {problem}"
        raise StageError(msg)
    return part.replace(dest)


def _key(name: str, platform: str) -> str:
    return name.lower() if platform == "windows" else name


def _is_loader(name: str) -> bool:
    lower = name.lower()
    return lower == "vulkan-1.dll" or lower.startswith("libvulkan.so")


def _stem(name: str) -> str:
    return name.removeprefix("lib").split(".", 1)[0]


def _members(wheel: zipfile.ZipFile, platform: str) -> tuple[dict[str, str], dict[str, str]]:
    names = [name for name in wheel.namelist() if not name.endswith("/")]
    lib = {_key(n.removeprefix(_WHEEL_LIB), platform): n for n in names if n.startswith(_WHEEL_LIB)}
    libs = {
        _key(n.removeprefix(_WHEEL_LIBS), platform): n for n in names if n.startswith(_WHEEL_LIBS)
    }
    return lib, libs


def _require_origin(name: str, data: bytes, needed: list[str], private: set[str]) -> None:
    """A library that needs a private dep must find it beside itself in the set dir."""
    wants = [dep for dep in needed if dep in private]
    if wants and not any(entry in _ORIGIN for entry in elf_dynamic(data)[1]):
        msg = f"{name} needs {', '.join(wants)} but its RPATH/RUNPATH lacks $ORIGIN"
        raise StageError(msg)


def _closure(
    wheel_path: Path, platform: str, needed_of: Callable[[bytes, str], list[str]]
) -> dict[str, bytes]:
    """The libraries the loader reaches from llama, by the name each was needed by.

    A needed name outside the wheel is the host's and is not followed.
    """
    staged: dict[str, bytes] = {}
    with zipfile.ZipFile(wheel_path) as wheel:
        lib, libs = _members(wheel, platform)
        private = set(libs) - set(lib)
        queue = [LLAMA_LIB_NAMES[platform]]
        while queue:
            key = _key(queue.pop(), platform)
            member = lib.get(key) or libs.get(key)
            if member is None:
                continue
            # The member's own spelling: Windows matches import names case-blind.
            name = member.rsplit("/", 1)[-1]
            if name in staged or _stem(name).startswith("mtmd"):
                continue
            if _is_loader(name):
                print(f"skipped the Vulkan loader {member} inside {wheel_path.name}")
                continue
            data = wheel.read(member)
            try:
                needed = needed_of(data, name)
                if platform == "linux":
                    _require_origin(name, data, needed, private)
            except (struct.error, ValueError, IndexError) as exc:
                msg = f"{wheel_path.name}: cannot read {member}'s dependencies: {exc}"
                raise StageError(msg) from exc
            staged[name] = data
            queue.extend(needed)
    return staged


def _require_stems(set_name: str, files: Mapping[str, bytes]) -> None:
    required = (*_REQUIRED_STEMS, "ggml-vulkan") if set_name == "vulkan" else _REQUIRED_STEMS
    stems = {_stem(name) for name in files}
    missing = [stem for stem in required if stem not in stems]
    if missing:
        msg = f"the {set_name} set lacks {', '.join(missing)}"
        raise StageError(msg)


def _extract_license(sdist: Path, out: Path) -> Path:
    try:
        with tarfile.open(sdist, "r:gz") as archive:
            matches = [
                m
                for m in archive.getmembers()
                if m.isfile() and fnmatch.fnmatchcase(m.name, _LICENSE_PATTERN)
            ]
            if len(matches) != 1:
                msg = f"{sdist.name}: {len(matches)} members match {_LICENSE_PATTERN}, expected 1"
                raise StageError(msg)
            source = archive.extractfile(matches[0])
            data = source.read() if source else b""
    except (tarfile.TarError, EOFError, OSError) as exc:
        msg = f"cannot read the sdist {sdist.name}: {exc}"
        raise StageError(msg) from exc
    print(f"llama.cpp licence: {matches[0].name}")
    target = out / LLAMA_LICENSE
    _ = target.write_bytes(data)
    return target


def _build_legacy(manifest: Mapping[str, object], sdist: Path, out: Path) -> Path:
    """Build the SSE4.2 wheel from the verified sdist with the manifest's CMake flags."""
    flags = _field(manifest, "legacy_cmake_args")
    if not isinstance(flags, list) or not all(
        isinstance(flag, str) for flag in cast("list[object]", flags)
    ):
        msg = "manifest legacy_cmake_args must be a list of strings"
        raise StageError(msg)
    if importlib.util.find_spec("pip") is None:
        msg = "--legacy builds with pip, which this interpreter lacks; use a venv that has pip"
        raise StageError(msg)
    wheel_dir = out / "legacy-wheel"
    shutil.rmtree(wheel_dir, ignore_errors=True)
    env = {**os.environ, "CMAKE_ARGS": " ".join(cast("list[str]", flags))}
    command = [sys.executable, "-m", "pip", "wheel", "--no-deps", "-w", str(wheel_dir), str(sdist)]
    result = subprocess.run(command, env=env, check=False)
    wheels = sorted(wheel_dir.glob("*.whl"))
    if result.returncode or len(wheels) != 1:
        msg = f"pip wheel exited {result.returncode} and left {len(wheels)} wheels in {wheel_dir}"
        raise StageError(msg)
    return wheels[0]


def _write_set(out: Path, set_name: str, files: Mapping[str, bytes]) -> list[Path]:
    target = out / SET_DIRS[set_name]
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    written: list[Path] = []
    for name, data in sorted(files.items()):
        _ = (target / name).write_bytes(data)
        written.append(target / name)
    return written


def _download_all(manifest: Mapping[str, object], out: Path, platform: str) -> dict[str, Path]:
    """Every artifact this OS needs, downloaded and verified before any is opened."""
    wanted = {name: _artifact(manifest, "wheels", platform, name) for name in _WHEEL_SETS}
    wanted["sdist"] = _artifact(manifest, "sdist")
    return {
        name: _fetch(item, out / "downloads" / name / item.filename)
        for name, item in wanted.items()
    }


def stage(
    manifest: dict[str, object],
    out: Path,
    *,
    platform: str,
    legacy: bool,
    needed_of: Callable[[bytes, str], list[str]] | None = None,
) -> list[Path]:
    """Download, verify and stage the sets of ``platform`` (``windows`` or ``linux``) under ``out``.

    Returns:
        Every staged library file.

    Raises:
        StageError: a download, a hash, a size, a required library or the licence is wrong.
    """
    pin = _field(manifest, "llama_cpp_python")
    if not isinstance(pin, str):
        msg = "manifest llama_cpp_python must be a string"
        raise StageError(msg)
    downloads = _download_all(manifest, out, platform)
    reader = needed_of or (_pe_needed if platform == "windows" else _elf_needed)
    sets = {name: _closure(downloads[name], platform, reader) for name in _WHEEL_SETS}
    if legacy:
        sets["legacy"] = _closure(
            _build_legacy(manifest, downloads["sdist"], out), platform, reader
        )
    for set_name, files in sets.items():
        _require_stems(set_name, files)
    _ = _extract_license(downloads["sdist"], out)
    staged = [path for set_name, files in sets.items() for path in _write_set(out, set_name, files)]
    _ = (out / VERSION_RECORD).write_text(pin + "\n", encoding="utf-8")
    for path in staged:
        print(f"{path.parent.name}/{path.name}  {sha256_file(path)}  {path.stat().st_size}")
    print(f"staged files: {len(staged)}")
    return staged


def bundle_binaries(
    native_root: Path, *, platform: str, linux_vulkan: bool
) -> list[tuple[str, str]]:
    """``(source, bundle dir)`` for every staged library the build ships on ``platform``.

    Raises:
        SystemExit: the CPU set, or the Vulkan set where it ships, is not staged.
    """
    binaries: list[tuple[str, str]] = []
    for set_name, dir_name in SET_DIRS.items():
        if set_name == "vulkan" and platform == "linux" and not linux_vulkan:
            continue
        set_dir = native_root / dir_name
        files = (
            sorted(path for path in set_dir.iterdir() if path.is_file()) if set_dir.is_dir() else []
        )
        if not files:
            if set_name == "legacy":
                print(f"warning: no legacy set in {set_dir}; the bundle ships without it")
                continue
            msg = f"no {set_name} set in {set_dir}; run scripts/stage_native.py first"
            raise SystemExit(msg)
        binaries.extend((str(path), f"llama_cpp/{dir_name}") for path in files)
    return binaries


def _foreign(dest: str, staged_names: set[str]) -> bool:
    folder, _, name = dest.replace("\\", "/").rpartition("/")
    lower = name.lower()
    if _is_loader(name) or _stem(lower).startswith("mtmd"):
        return True
    if fnmatch.fnmatchcase(folder, _SET_FOLDERS):
        return False
    return lower.startswith(_NATIVE_PREFIXES) or name in staged_names


def drop_foreign_native(
    entries: list[tuple[str, str, str]], staged_names: set[str]
) -> list[tuple[str, str, str]]:
    """``entries`` without the copies of the native libraries the loader must not find first.

    Drops a llama/ggml library or a copy of a staged file outside ``llama_cpp/lib*/``
    (where dependency analysis hoists them), every mtmd library and every Vulkan loader.
    """
    kept = [entry for entry in entries if not _foreign(entry[0], staged_names)]
    print(f"dropped: {len(entries) - len(kept)}")
    return kept


def _qt_listed(path: str, qml_folders: set[str]) -> bool:
    """Whether the file ``path`` under ``PySide6/`` belongs to a part the app uses.

    A QML file belongs to the nearest folder above it that is a module's.
    """
    match = _QT_FILE.match(path)
    if match is None:
        return False
    kind, folder, stem = match[1], match[2] or "", _stem(match[3])
    if kind == "plugins":
        return any(f"{folder}/{stem}" in names for names in QT_PLUGINS.values())
    if kind == "qml":
        while folder and folder not in qml_folders:
            folder = folder.rpartition("/")[0]
        return folder in QT_QML_MODULES
    return not folder and stem in QT_PYTHON_MODULES


def _links(entries: Iterable[tuple[str, str, str]]) -> dict[str, set[str]]:
    """The libraries each bundled file asks the loader for, both by lower-case file name."""
    links: dict[str, set[str]] = {}
    for dest, source, kind in entries:
        if kind == "SYMLINK":
            needed = [source]
        else:
            data = Path(source).read_bytes()
            needed = (
                elf_dynamic(data)[0]
                if data.startswith(b"\x7fELF")
                else pe_imports(data)
                if data.startswith(b"MZ")
                else []
            )
        links.setdefault(_file_name(dest), set()).update(_file_name(name) for name in needed)
    return links


def _file_name(path: str) -> str:
    return path.replace("\\", "/").rsplit("/", 1)[-1].lower()


def _reached(links: Mapping[str, set[str]], names: Iterable[str]) -> set[str]:
    """``names`` and every bundled library they need, directly or through another."""
    found: set[str] = set()
    queue = list(names)
    while queue:
        name = queue.pop()
        if name in links and name not in found:
            found.add(name)
            queue.extend(links[name])
    return found


def keep_used_qt(
    binaries: list[tuple[str, str, str]], datas: list[tuple[str, str, str]]
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """``binaries`` and ``datas`` without the parts of Qt the app does not use.

    Of Qt's QML modules, plugins and Python modules the listed ones stay. A library
    stays if a kept file needs it. Only the libraries a dropped part brought in are
    judged, so one that is loaded by name alone, as the interpreter's is, stays too.
    """
    paths = [dest.replace("\\", "/") for dest, _source, _kind in (*binaries, *datas)]
    qml_folders = {
        match[2]
        for match in map(_QT_FILE.match, paths)
        if match and match[1] == "qml" and match[3] == "qmldir"
    }
    unlisted = {
        path for path in paths if path.startswith("PySide6/") and not _qt_listed(path, qml_folders)
    }
    links = _links(binaries)
    judged = _reached(links, map(_file_name, unlisted))
    others = {_file_name(path) for path in paths if path not in unlisted} - judged
    unused = judged - _reached(links, others)

    def stays(entry: tuple[str, str, str]) -> bool:
        path = entry[0].replace("\\", "/")
        if path in unlisted and not _LIBRARY_FILE.match(path):
            return False
        return _file_name(path) not in unused

    kept = [entry for entry in binaries if stays(entry)], [entry for entry in datas if stays(entry)]
    print(f"unused Qt files dropped: {len(paths) - len(kept[0]) - len(kept[1])}")
    return kept


def _module_key(path: str) -> str:
    """``a/b/c`` for ``a/b/c.py``, ``a/b/c.abi3.so`` or ``a/b/c.pyd``."""
    head, _, base = path.rpartition("/")
    stem = base.split(".", 1)[0]
    return f"{head}/{stem}" if head else stem


@functools.cache
def _installed_index(
    search_path: tuple[str, ...],
) -> tuple[dict[str, set[str]], dict[str, set[str]], Mapping[str, list[str]]]:
    """Who records each installed file, and who provides each top-level package.

    Files are keyed by path and by module path. Reading every installed-files
    record takes seconds; the search path decides what is installed, so one
    index serves every call with the same path.
    """
    by_path: dict[str, set[str]] = {}
    by_module: dict[str, set[str]] = {}
    for dist in importlib.metadata.distributions(path=list(search_path)):
        for file in dist.files or []:
            path = file.as_posix()
            by_path.setdefault(path, set()).add(dist.name)
            by_module.setdefault(_module_key(path), set()).add(dist.name)
    return by_path, by_module, importlib.metadata.packages_distributions()


def _named_provider(top: str, providers: Mapping[str, list[str]]) -> list[str]:
    """The one distribution providing ``top``, else the distribution named ``top``, else none."""
    candidates = providers.get(top, [])
    if len(candidates) == 1:
        return candidates
    try:
        return [importlib.metadata.distribution(top).name] if top else []
    except importlib.metadata.PackageNotFoundError:
        return []


def distributions_for(names: Iterable[str]) -> list[str]:
    """The installed distributions that provide ``names``.

    ``names`` are bundle entry names: dotted module names or paths with either
    separator. Each is credited to the distributions whose installed-files
    record holds it, so a package directory several distributions share is not
    credited to all of them. A file several distributions record (each split
    wheel of one package ships its ``__init__.py``) is covered when one of them
    is credited for another file, and credits all of them otherwise. A name no
    record holds goes to the one distribution providing its top-level package,
    or to the distribution named like that package (an editable install
    records no package files); a package several distributions share and none
    records is credited to none.
    """
    by_path, by_module, providers = _installed_index(tuple(sys.path))
    shared: list[set[str]] = []
    found: set[str] = set()
    unrecorded: set[str] = set()
    for name in names:
        path = name.replace("\\", "/")
        owners = by_path.get(path, set())
        if not owners and "/" not in path:
            module = path.replace(".", "/")
            owners = by_module.get(module, set()) | by_module.get(f"{module}/__init__", set())
        if len(owners) == 1:
            found |= owners
        elif owners:
            shared.append(owners)
        else:
            unrecorded.add(path.split("/", 1)[0] if "/" in path else path.split(".", 1)[0])
    for top in unrecorded:
        found.update(_named_provider(top, providers))
    for owners in shared:
        if not owners & found:
            found |= owners
    return sorted(found)


def python_license() -> Path:
    """The build interpreter's CPython licence file.

    Raises:
        SystemExit: neither the Windows nor the POSIX layout holds one.
    """
    candidates = (
        Path(sys.base_prefix) / "LICENSE.txt",
        Path(sysconfig.get_path("stdlib")) / "LICENSE.txt",
    )
    for path in candidates:
        if path.is_file():
            return path
    msg = f"no CPython licence at {candidates[0]} or {candidates[1]}"
    raise SystemExit(msg)


def _licence_texts(dist: importlib.metadata.Distribution) -> list[str]:
    """The texts of the licence files ``dist`` ships in its ``.dist-info``, each once.

    Qt's commercial terms are left out: this app does not ship Qt under them.
    """
    texts: dict[str, str] = {}
    for entry in cast("list[str]", dist.metadata.get_all("License-File") or []):
        for key in (f"licenses/{entry}", entry):
            text = dist.read_text(key)
            if text is not None:
                _ = texts.setdefault(key, text)
                break
    for file in dist.files or []:
        key = "/".join(file.parts[1:])
        if file.parts[0].endswith(".dist-info") and any(
            fnmatch.fnmatch(file.name.lower(), pattern) for pattern in _LICENCE_FILES
        ):
            text = dist.read_text(key)
            if text is not None:
                _ = texts.setdefault(key, text)
    return [text for key, text in texts.items() if _QT_COMMERCIAL not in key.lower()]


def _is_qt(name: str) -> bool:
    return name.lower().startswith(_QT_DISTRIBUTIONS)


def _qt_sections(dists: Sequence[str]) -> list[str]:
    """The section on the Qt distributions ``dists``, then the two licence texts it names.

    The LGPL is written as additions to the GPL, so it needs both.

    Raises:
        SystemExit: a licence text is missing or empty.
    """
    # Every Qt for Python distribution needs shiboken6 of its own release; Qt's
    # version is the first three numbers of that.
    version = importlib.metadata.version("shiboken6")
    qt_version = ".".join(version.split(".")[:3])
    named = ", ".join(f"{name} {importlib.metadata.version(name)}" for name in dists)
    return [
        f"== Qt for Python and Qt {qt_version} (bundled libraries) ==",
        (
            f"Bundled distributions: {named}\n"
            f"They hold Qt for Python {version} and the libraries of Qt {qt_version}."
        ),
        (
            "This app uses them under the GNU Lesser General Public License, version 3\n"
            "(LGPL-3.0), which adds to the GNU General Public License, version 3. Both texts\n"
            "follow."
        ),
        (
            "Qt holds code of others under licences of their own. Qt lists it, by module, at\n"
            "https://doc.qt.io/qt-6/licenses-used-in-qt.html."
        ),
        (
            f"Source of Qt for Python {version}: "
            f"https://code.qt.io/cgit/pyside/pyside-setup.git/tag/?h=v{version}\n"
            f"Source of Qt {qt_version}: https://code.qt.io/cgit/qt/qt5.git/tag/?h=v{qt_version}"
        ),
        (
            "The source of this app is public, at https://github.com/Wintersta7e/Doc-Summarizer,\n"
            "and builds with another Qt."
        ),
        "== Qt licence LGPL-3.0 (full text) ==",
        _copyright_text(QT_LICENCES / "LGPL-3.txt", "LGPL-3.0 text for Qt"),
        "== Qt licence GPL-3.0 (full text) ==",
        _copyright_text(QT_LICENCES / "GPL-3.txt", "GPL-3.0 text for Qt"),
    ]


def write_notices(
    dists: Sequence[str],
    llama_license: Path,
    python_license: Path,
    fonts_license: Path,
    out: Path,
) -> int:
    """Write the licence notices of ``dists``, llama.cpp, CPython and the fonts to ``out``.

    The Qt distributions among them share one section of their own.

    Returns:
        The number of distributions written.

    Raises:
        SystemExit: a licence file is missing, one of Qt's is empty, or ``dists`` is.
    """
    for path in (llama_license, python_license, fonts_license):
        if not path.is_file():
            msg = f"licence file {path} is missing"
            raise SystemExit(msg)
    if not dists:
        msg = "no distributions to write notices for"
        raise SystemExit(msg)
    sections: list[str] = []
    files = 0
    for name in dists:
        dist = importlib.metadata.distribution(name)
        texts = _licence_texts(dist)
        files += len(texts)
        sections.append(f"== {dist.name} {dist.version} ==")
        if _is_qt(name):
            sections.append(_QT_NOTICE)
        sections.extend(text.strip() for text in texts)
        if not texts and not _is_qt(name):
            sections.append("(no licence file in its metadata)")
    sections += [
        "== llama.cpp (bundled native libraries) ==",
        llama_license.read_text(encoding="utf-8").strip(),
        f"== CPython {python_version()} (bundled interpreter) ==",
        python_license.read_text(encoding="utf-8").strip(),
        "== Bundled fonts (SIL Open Font License 1.1) ==",
        fonts_license.read_text(encoding="utf-8").strip(),
    ]
    qt = [name for name in dists if _is_qt(name)]
    if qt:
        sections += _qt_sections(qt)
    out.parent.mkdir(parents=True, exist_ok=True)
    _ = out.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    print(f"notices: {len(dists)} distributions, {files} licence files")
    return len(dists)


def _dpkg_query(*args: str) -> str:
    """The build machine's package record on ``args``; what it does not know is left out."""
    command = ["dpkg-query", *args]
    result = subprocess.run(command, capture_output=True, encoding="utf-8", check=False)
    return result.stdout


def _system_libraries(
    entries: Iterable[tuple[str, str, str]], native_root: Path
) -> dict[str, Path]:
    """The source of each bundled library that comes from the build machine's own packages.

    That is every one from outside the Python environment, the interpreter and
    the staged sets. An interpreter installed in ``/usr`` shares that folder with
    the system's libraries, so its prefix rules none of them out.
    """
    prefixes = {Path(sys.prefix), Path(sys.base_prefix)} - {Path("/usr")}
    roots = {form for root in (*prefixes, native_root) for form in (root, root.resolve())}
    return {
        name: Path(source)
        for name, source, kind in entries
        if kind != "SYMLINK"
        and not any(
            path.is_relative_to(root)
            for path in (Path(source), Path(source).resolve())
            for root in roots
        )
    }


def _owning_packages(libraries: Mapping[str, Path]) -> dict[str, list[str]]:
    """The names in ``libraries`` by the installed package that owns their files.

    A package may record a file under ``/lib`` that is now in ``/usr/lib``.

    Raises:
        SystemExit: no package owns one of them.
    """
    real = {name: str(source.resolve()) for name, source in libraries.items()}
    asked = {form for path in real.values() for form in (path, path.removeprefix("/usr"))}
    owners: dict[str, str] = {}
    for line in _dpkg_query("--search", *sorted(asked)).splitlines():
        packages, _, path = line.rpartition(": ")
        first = packages.split(", ", 1)[0]
        if " " not in first:  # else "diversion by <package> from"
            owners[path] = first
    owned: dict[str, list[str]] = {}
    strays: list[str] = []
    for name, path in sorted(real.items()):
        package = owners.get(path) or owners.get(path.removeprefix("/usr"))
        if package:
            owned.setdefault(package, []).append(name)
        else:
            strays.append(f"{name} ({libraries[name]})")
    if strays:
        msg = f"no installed package owns the bundled {', '.join(strays)}"
        raise SystemExit(msg)
    return owned


def _copyright_text(path: Path, what: str) -> str:
    if not path.is_file():
        msg = f"no {what}: {path} is missing"
        raise SystemExit(msg)
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        msg = f"no {what}: {path} is empty"
        raise SystemExit(msg)
    return text


def add_system_notices(
    entries: Iterable[tuple[str, str, str]],
    native_root: Path,
    out: Path,
    share: Path = _SHARE,
) -> int:
    """Append to ``out`` the notices of the system libraries among a Linux build's ``entries``.

    One section per package: the bundled files, where its source is and its
    copyright file. The common licence texts those files refer to follow, once each.

    Returns:
        The number of system libraries the sections name.

    Raises:
        SystemExit: there is none, or one has no owning package, copyright file
            or licence text, or an empty one.
    """
    libraries = _system_libraries(entries, native_root)
    if not libraries:
        msg = "no system library among the bundled files"
        raise SystemExit(msg)
    owned = _owning_packages(libraries)
    record = _dpkg_query("--show", f"--showformat={_PACKAGE_FIELDS}", *sorted(owned))
    fields = {line.split("\t", 1)[0]: line.split("\t") for line in record.splitlines()}
    sections: list[str] = []
    for package, files in sorted(owned.items()):
        name, version, source, source_version = fields[package.split(":", 1)[0]]
        sections += [
            f"== {name} {version} (system library) ==",
            (
                f"Bundled files: {', '.join(files)}\n"
                f"Source: Ubuntu source package {source} {source_version}, "
                f"from packages.ubuntu.com or https://launchpad.net/ubuntu/+source/{source}"
            ),
            _copyright_text(share / "doc" / name / "copyright", f"copyright file of {name}"),
        ]
    common: dict[Path, set[str]] = {}
    for name in sorted({ref[1] for ref in _COMMON_LICENCE.finditer("\n".join(sections))}):
        path = share / "common-licenses" / name
        names = {name}
        # Some packages name GPL-2.0, which the system keeps as GPL-2. The title gets both.
        plain = path.with_name(name.removesuffix(".0"))
        if not path.exists() and plain.exists():
            path = plain
            names.add(plain.name)
        common.setdefault(path.resolve(), set()).update(names)
    for path, names in common.items():
        title = ", ".join(sorted(names))
        sections += [
            f"== Licence text of {title} ==",
            _copyright_text(path, f"common licence {title}"),
        ]
    with out.open("a", encoding="utf-8") as notices:
        _ = notices.write("\n" + "\n\n".join(sections) + "\n")
    print(
        f"system libraries: {len(libraries)} from {len(owned)} packages, "
        f"{len(common)} common licences"
    )
    return len(libraries)


class _Args(argparse.Namespace):
    """The parsed command line."""

    legacy: bool = False
    out: Path = Path("build/native")
    manifest: Path = Path("native-libs.json")
    print_wheel: str | None = None


def main(argv: list[str] | None = None) -> int:
    """Stage the sets the command line asks for; 0 when every file verified and staged."""
    parser = argparse.ArgumentParser(
        description="Fetch, verify and stage the pinned llama.cpp library sets."
    )
    _ = parser.add_argument(
        "--legacy", action="store_true", help="also build the SSE4.2 set from the sdist"
    )
    _ = parser.add_argument("--out", type=Path, default=_Args.out)
    _ = parser.add_argument("--manifest", type=Path, default=_Args.manifest)
    _ = parser.add_argument(
        "--print-wheel", choices=_WHEEL_SETS, help="fetch one wheel and print its path"
    )
    args = parser.parse_args(argv, namespace=_Args())
    if HOST_PLATFORM is None:
        print(f"FAILED: no native sets are pinned for {sys.platform}")
        return 1
    try:
        manifest = cast("dict[str, object]", json.loads(args.manifest.read_text(encoding="utf-8")))
        if args.print_wheel:
            item = _artifact(manifest, "wheels", HOST_PLATFORM, args.print_wheel)
            print(_fetch(item, args.out / "downloads" / args.print_wheel / item.filename))
            return 0
        staged = stage(manifest, args.out, platform=HOST_PLATFORM, legacy=args.legacy)
    except (StageError, OSError, ValueError) as exc:
        print(f"FAILED: {exc}")
        return 1
    return 0 if staged else 1


if __name__ == "__main__":
    sys.exit(main())
