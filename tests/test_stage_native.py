# SPDX-License-Identifier: MIT
"""``scripts/stage_native.py``: verify first, the library closure, the record and the licence.

The wheels and the sdist are project-written stand-ins served from ``file:``
URLs; their Linux libraries are minimal ELF files carrying real dynamic
sections, so the script's own parser reads them.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import platform
import struct
import sys
import sysconfig
import tarfile
import zipfile
from pathlib import Path

import pytest

import stage_native
from docsummarizer import native

_LOG = logging.getLogger(__name__)
_PIN = "0.3.35"
_LICENSE = b"MIT License\n\nstand-in licence text\n"
_GOMP = "libgomp-0a1b2c3d.so.1.0.0"
_NEEDS = {
    "libllama.so": ["libggml.so.0", "libggml-base.so.0", "libc.so.6"],
    "libggml.so.0": ["libggml-cpu.so.0", "libggml-base.so.0", "libggml-vulkan.so.0"],
    "libggml-cpu.so.0": ["libggml-base.so.0", _GOMP],
    "libggml-vulkan.so.0": ["libggml-base.so.0", "libvulkan.so.1"],
}
_LINUX_LIBS = (
    "libllama.so",
    "libggml.so.0",
    "libggml-base.so.0",
    "libggml-cpu.so.0",
    "libggml.so",
    "libmtmd.so",
)
_ORIGIN_RUNPATH = "$ORIGIN:$ORIGIN/../../llama_cpp_python.libs"
_SECTION = struct.Struct("<IIQQQQIIQQ")
_SHT_STRTAB, _SHT_DYNAMIC = 3, 6
_DT_NEEDED, _DT_RUNPATH = 1, 29


def _elf(needed: list[str], runpath: str) -> bytes:
    """A minimal ELF64 file whose ``.dynamic`` names ``needed`` and ``runpath``."""
    strings = bytearray(b"\0")
    offsets: list[int] = []
    for name in [*needed, runpath]:
        offsets.append(len(strings))
        strings += name.encode() + b"\0"
    tags = [(_DT_NEEDED, offset) for offset in offsets[:-1]] + [(_DT_RUNPATH, offsets[-1]), (0, 0)]
    dynamic = b"".join(struct.pack("<qQ", tag, value) for tag, value in tags)
    strings_at = 64
    dynamic_at = strings_at + len(strings)
    header = bytearray(64)
    header[:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<Q", header, 0x28, dynamic_at + len(dynamic))
    struct.pack_into("<HH", header, 0x3A, _SECTION.size, 3)
    sections = (
        _SECTION.pack(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        + _SECTION.pack(0, _SHT_STRTAB, 0, 0, strings_at, len(strings), 0, 0, 0, 0)
        + _SECTION.pack(0, _SHT_DYNAMIC, 0, 0, dynamic_at, len(dynamic), 1, 0, 0, 0)
    )
    return bytes(header) + bytes(strings) + dynamic + sections


def _lib(name: str, runpath: str = _ORIGIN_RUNPATH) -> bytes:
    return _elf(_NEEDS.get(name, []), runpath)


def _zip(path: Path, members: dict[str, bytes]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return path


def _linux_wheel(path: Path, *, vulkan: bool, replace: dict[str, bytes] | None = None) -> Path:
    members = {f"llama_cpp/lib/{name}": _lib(name) for name in _LINUX_LIBS}
    if vulkan:
        members["llama_cpp/lib/libggml-vulkan.so.0"] = _lib("libggml-vulkan.so.0")
    members[f"llama_cpp_python.libs/{_GOMP}"] = _lib(_GOMP)
    members["llama_cpp_python.libs/libggml-0f0f0f0f.so.0.20.0"] = _lib("libggml.so.0")
    return _zip(path, {**members, **(replace or {})})


def _sdist(path: Path, *, license_member: bool = True) -> Path:
    members = {"pkg-0.3.35/README.md": b"readme\n"}
    if license_member:
        members["pkg-0.3.35/vendor/llama.cpp/LICENSE"] = _LICENSE
    with tarfile.open(path, "w:gz") as archive:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return path


def _entry(path: Path) -> dict[str, object]:
    data = path.read_bytes()
    return {"url": path.as_uri(), "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def _manifest(
    cpu: Path, vulkan: dict[str, object], sdist: Path, platform: str = "linux"
) -> dict[str, object]:
    return {
        "llama_cpp_python": _PIN,
        "wheels": {platform: {"cpu": _entry(cpu), "vulkan": vulkan}},
        "sdist": _entry(sdist),
        "legacy_cmake_args": ["-DGGML_NATIVE=OFF"],
        "linux_vulkan": False,
    }


def _linux_inputs(
    tmp_path: Path,
    *,
    cpu_replace: dict[str, bytes] | None = None,
    vulkan_set: bool = True,
    sdist: Path | None = None,
) -> dict[str, object]:
    src = tmp_path / "src"
    cpu = _linux_wheel(src / "cpu.whl", vulkan=False, replace=cpu_replace)
    vulkan = _linux_wheel(src / "vulkan.whl", vulkan=vulkan_set)
    return _manifest(cpu, _entry(vulkan), sdist or _sdist(src / "sdist.tar.gz"))


def _run(tmp_path: Path, manifest: dict[str, object], monkeypatch: pytest.MonkeyPatch) -> int:
    """``main`` as on a Linux host, on ``manifest`` written to ``tmp_path``."""
    monkeypatch.setattr(stage_native, "HOST_PLATFORM", "linux")
    path = tmp_path / "native-libs.json"
    _ = path.write_text(json.dumps(manifest), encoding="utf-8")
    return stage_native.main(["--manifest", str(path), "--out", str(tmp_path / "out")])


def _set_dirs(out: Path) -> list[Path]:
    return [out / name for name in stage_native.SET_DIRS.values() if (out / name).exists()]


def test_stage_extracts_closure_and_records_version(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Catches an unreached library staged, a reached private dep left out, or no record."""
    out = tmp_path / "out"
    staged = stage_native.stage(
        _linux_inputs(tmp_path),
        out,
        platform="linux",
        legacy=False,
        needed_of=lambda _data, name: _NEEDS.get(name, []),
    )
    printed = capsys.readouterr().out
    _LOG.info("%s", printed)
    common = {"libllama.so", "libggml.so.0", "libggml-base.so.0", "libggml-cpu.so.0", _GOMP}
    vulkan = {*common, "libggml-vulkan.so.0"}
    assert {f"{path.parent.name}/{path.name}" for path in staged} == {
        f"lib/{name}" for name in common
    } | {f"lib_vulkan/{name}" for name in vulkan}
    assert {path.name for path in (out / "lib").iterdir()} == common
    assert {path.name for path in (out / "lib_vulkan").iterdir()} == vulkan
    assert (out / stage_native.VERSION_RECORD).read_text(encoding="utf-8") == f"{_PIN}\n"
    for path in staged:
        assert (
            f"{path.parent.name}/{path.name}  {hashlib.sha256(path.read_bytes()).hexdigest()}  "
            in printed
        )
    assert f"staged files: {len(staged)}" in printed


def test_hash_mismatch_extracts_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Catches extraction before every artifact verified (the Vulkan wheel is fetched second)."""
    src = tmp_path / "src"
    vulkan = _entry(_linux_wheel(src / "vulkan.whl", vulkan=True))
    digest = str(vulkan["sha256"])
    vulkan["sha256"] = ("1" if digest[0] != "1" else "2") + digest[1:]
    manifest = _manifest(
        _linux_wheel(src / "cpu.whl", vulkan=False), vulkan, _sdist(src / "sdist.tar.gz")
    )
    assert _run(tmp_path, manifest, monkeypatch) == 1
    printed = capsys.readouterr().out
    _LOG.info("%s", printed)
    assert "vulkan.whl has sha256" in printed
    assert _set_dirs(tmp_path / "out") == []
    assert not (tmp_path / "out" / stage_native.LLAMA_LICENSE).exists()
    assert not list((tmp_path / "out" / "downloads").rglob("*.part"))


def test_cached_file_failing_verification_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Catches a stale cached download replaced silently instead of named."""
    manifest = _linux_inputs(tmp_path)
    cached = tmp_path / "out" / "downloads" / "cpu" / "cpu.whl"
    cached.parent.mkdir(parents=True)
    _ = cached.write_bytes(b"stale")
    assert _run(tmp_path, manifest, monkeypatch) == 1
    printed = capsys.readouterr().out
    _LOG.info("%s", printed)
    assert "cached cpu.whl is 5 bytes" in printed
    assert cached.read_bytes() == b"stale"
    assert _set_dirs(tmp_path / "out") == []


def test_missing_required_stem_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Catches a Vulkan set staged without its Vulkan backend."""
    assert _run(tmp_path, _linux_inputs(tmp_path, vulkan_set=False), monkeypatch) == 1
    printed = capsys.readouterr().out
    _LOG.info("%s", printed)
    assert "the vulkan set lacks ggml-vulkan" in printed
    assert _set_dirs(tmp_path / "out") == []


def test_private_dep_without_origin_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Catches a library staged beside a private dep its search path would never find."""
    broken = {
        "llama_cpp/lib/libggml-cpu.so.0": _lib("libggml-cpu.so.0", runpath="/usr/lib/stand-in")
    }
    assert _run(tmp_path, _linux_inputs(tmp_path, cpu_replace=broken), monkeypatch) == 1
    printed = capsys.readouterr().out
    _LOG.info("%s", printed)
    assert f"libggml-cpu.so.0 needs {_GOMP} but its RPATH/RUNPATH lacks $ORIGIN" in printed


def test_main_stages_with_its_own_elf_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Catches the default reader following different names than the stand-in libraries carry."""
    assert _run(tmp_path, _linux_inputs(tmp_path), monkeypatch) == 0
    printed = capsys.readouterr().out
    _LOG.info("%s", printed)
    assert "staged files: 11" in printed
    assert (tmp_path / "out" / "lib" / _GOMP).exists()


def test_vulkan_loader_never_staged(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Catches the host's Vulkan loader shipped from a wheel, or an import matched by exact case."""
    needs = {
        "llama.dll": ["ggml.dll", "GGML-BASE.dll", "KERNEL32.dll"],
        "ggml.dll": ["ggml-cpu.dll", "ggml-base.dll", "ggml-vulkan.dll"],
        "ggml-vulkan.dll": ["vulkan-1.dll", "ggml-base.dll"],
    }
    names = ["llama.dll", "ggml.dll", "ggml-base.dll", "ggml-cpu.dll", "mtmd.dll"]
    src = tmp_path / "src"
    cpu = _zip(src / "cpu.whl", {f"llama_cpp/lib/{name}": name.encode() for name in names})
    vulkan = _zip(
        src / "vulkan.whl",
        {
            f"llama_cpp/lib/{name}": name.encode()
            for name in [*names, "ggml-vulkan.dll", "vulkan-1.dll"]
        },
    )
    manifest = _manifest(cpu, _entry(vulkan), _sdist(src / "sdist.tar.gz"), platform="windows")
    out = tmp_path / "out"
    _ = stage_native.stage(
        manifest,
        out,
        platform="windows",
        legacy=False,
        needed_of=lambda _data, name: needs.get(name, []),
    )
    printed = capsys.readouterr().out
    _LOG.info("%s", printed)
    staged = ["ggml-base.dll", "ggml-cpu.dll", "ggml-vulkan.dll", "ggml.dll", "llama.dll"]
    assert sorted(path.name for path in (out / "lib_vulkan").iterdir()) == staged
    assert "skipped the Vulkan loader llama_cpp/lib/vulkan-1.dll inside vulkan.whl" in printed


def test_stage_extracts_llama_license(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Catches the licence not copied, a missing member passed over, or two failures conflated."""
    assert _run(tmp_path, _linux_inputs(tmp_path), monkeypatch) == 0
    assert (tmp_path / "out" / stage_native.LLAMA_LICENSE).read_bytes() == _LICENSE
    _ = capsys.readouterr()

    bare = tmp_path / "bare"
    bare.mkdir()
    no_member = _sdist(bare / "sdist.tar.gz", license_member=False)
    assert _run(bare, _linux_inputs(bare, sdist=no_member), monkeypatch) == 1
    missing = capsys.readouterr().out
    _LOG.info("%s", missing)
    assert "0 members match */vendor/llama.cpp/LICENSE, expected 1" in missing

    cut = tmp_path / "cut"
    cut.mkdir()
    whole = _sdist(cut / "whole.tar.gz").read_bytes()
    truncated = cut / "sdist.tar.gz"
    _ = truncated.write_bytes(whole[: len(whole) // 2])
    assert _run(cut, _linux_inputs(cut, sdist=truncated), monkeypatch) == 1
    unreadable = capsys.readouterr().out
    _LOG.info("%s", unreadable)
    assert "cannot read the sdist sdist.tar.gz" in unreadable
    assert "members match" not in unreadable


@pytest.mark.skipif(sys.platform != "linux", reason="reads this interpreter's ELF file")
def test_elf_dynamic_real() -> None:
    """Catches the parser reading a real dynamic section wrong."""
    needed, _rpath = stage_native.elf_dynamic(Path(sys.executable).resolve().read_bytes())
    _LOG.info("needed: %s", needed)
    assert "libc.so.6" in needed


@pytest.mark.windows
@pytest.mark.skipif(sys.platform != "win32", reason="reads this interpreter's PE file")
def test_pe_imports_real() -> None:
    """Catches the parser reading a real import directory wrong."""
    imports = stage_native.pe_imports(Path(sys.executable).resolve().read_bytes())
    _LOG.info("imports: %s", imports)
    assert any(
        name.lower().startswith("python3") or name.upper() == "KERNEL32.DLL" for name in imports
    )


def test_set_dirs_match_native() -> None:
    """Catches the script staging into a directory the selector never looks in."""
    assert stage_native.SET_DIRS == native.SET_DIRS
    assert stage_native.VERSION_RECORD == native.VERSION_RECORD
    assert (
        stage_native.LLAMA_LIB_NAMES["windows" if sys.platform == "win32" else "linux"]
        == native.LLAMA_LIB_NAME
    )


def _staged_root(root: Path, sets: tuple[str, ...]) -> Path:
    for dir_name in sets:
        (root / dir_name).mkdir(parents=True)
        _ = (root / dir_name / f"{dir_name}.so").write_bytes(b"\0")
    _ = (root / stage_native.VERSION_RECORD).write_text(f"{_PIN}\n", encoding="utf-8")
    _ = (root / stage_native.LLAMA_LICENSE).write_bytes(_LICENSE)
    return root


def test_bundle_binaries_sets(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Catches a set shipped where it must not, a missing set passed over, or a record bundled."""
    root = _staged_root(tmp_path / "all", ("lib", "lib_vulkan", "lib_legacy"))

    def dirs(platform: str, *, linux_vulkan: bool = False) -> list[str]:
        pairs = stage_native.bundle_binaries(root, platform=platform, linux_vulkan=linux_vulkan)
        assert all(Path(src).parent.parent == root for src, _dest in pairs)
        return sorted(dest for _src, dest in pairs)

    assert dirs("linux") == ["llama_cpp/lib", "llama_cpp/lib_legacy"]
    assert dirs("linux", linux_vulkan=True) == [
        "llama_cpp/lib",
        "llama_cpp/lib_legacy",
        "llama_cpp/lib_vulkan",
    ]
    assert dirs("windows") == ["llama_cpp/lib", "llama_cpp/lib_legacy", "llama_cpp/lib_vulkan"]

    no_cpu = _staged_root(tmp_path / "no-cpu", ("lib_vulkan", "lib_legacy"))
    with pytest.raises(SystemExit, match="no cpu set"):
        _ = stage_native.bundle_binaries(no_cpu, platform="linux", linux_vulkan=False)
    no_vulkan = _staged_root(tmp_path / "no-vulkan", ("lib", "lib_legacy"))
    with pytest.raises(SystemExit, match="no vulkan set"):
        _ = stage_native.bundle_binaries(no_vulkan, platform="windows", linux_vulkan=False)
    _ = capsys.readouterr()

    no_legacy = _staged_root(tmp_path / "no-legacy", ("lib", "lib_vulkan"))
    pairs = stage_native.bundle_binaries(no_legacy, platform="windows", linux_vulkan=False)
    printed = capsys.readouterr().out
    _LOG.info("%s", printed)
    assert sorted(dest for _src, dest in pairs) == ["llama_cpp/lib", "llama_cpp/lib_vulkan"]
    assert printed.count("warning: no legacy set") == 1


def test_drop_foreign_native(capsys: pytest.CaptureFixture[str]) -> None:
    """Catches a hoisted copy left where the loader finds it before the chosen set's file."""
    entries = [
        ("libggml.so.0", "/stage/lib/libggml.so.0", "BINARY"),
        ("ggml.dll", "/stage/lib/ggml.dll", "BINARY"),
        ("llama_cpp/lib/libggml.so.0", "/stage/lib/libggml.so.0", "BINARY"),
        ("PySide6/plugins/mtmd.dll", "/elsewhere/mtmd.dll", "BINARY"),
        ("vulkan-1.dll", "/host/vulkan-1.dll", "BINARY"),
        ("libgomp-x.so.1", "/stage/lib/libgomp-x.so.1", "BINARY"),
        ("libssl.so.3", "/host/libssl.so.3", "BINARY"),
    ]
    kept = stage_native.drop_foreign_native(entries, {"libggml.so.0", "libgomp-x.so.1"})
    printed = capsys.readouterr().out
    _LOG.info("%s", printed)
    assert [entry[0] for entry in kept] == ["llama_cpp/lib/libggml.so.0", "libssl.so.3"]
    assert "dropped: 5" in printed


def test_keep_used_qt(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Catches an unused part of Qt left in the bundle, or a library a kept part needs left out.

    Mutations: following only a kept file's own links loses ``libdeep``, needed by
    a library it needs; judging every library, not only those a dropped part
    brought in, loses ``libbyname``, which is loaded by name alone.
    """
    needs = {
        "PySide6/QtQuick.abi3.so": ["libQt6Quick.so.6"],
        "PySide6/QtCharts.abi3.so": ["libQt6Charts.so.6"],
        "PySide6/Qt/lib/libQt6Quick.so.6": ["libdeep.so.1"],
        "PySide6/Qt/lib/libQt6Charts.so.6": ["libQt6Quick.so.6", "libchartsonly.so.1"],
        "PySide6/Qt/plugins/platforms/libqxcb.so": ["libX11.so.6"],
        "PySide6/Qt/plugins/platforms/libqvnc.so": ["libX11.so.6", "libvnconly.so.1"],
        "PySide6/Qt/qml/QtQuick/libqtquick2plugin.so": ["libQt6Quick.so.6"],
        "PySide6/Qt/qml/QtQuick/Timeline/libtimelineplugin.so": ["libQt6Timeline.so.6"],
        "PySide6/Qt/lib/libQt6Timeline.so.6": [],
        "libdeep.so.1": [],
        "libchartsonly.so.1": [],
        "libvnconly.so.1": [],
        "libX11.so.6": [],
        "libbyname.so.1": [],
    }
    binaries: list[tuple[str, str, str]] = []
    for number, (dest, needed) in enumerate(needs.items()):
        source = tmp_path / f"{number}.so"
        _ = source.write_bytes(_elf(needed, _ORIGIN_RUNPATH))
        binaries.append((dest, str(source), "BINARY"))
    binaries += [
        (f"libQt6{name}.so.6", f"PySide6/Qt/lib/libQt6{name}.so.6", "SYMLINK")
        for name in ("Quick", "Charts")
    ]
    datas = [
        (name, str(tmp_path / "none"), "DATA")
        for name in (
            "PySide6/Qt/qml/QtQuick/qmldir",
            "PySide6\\Qt\\qml\\QtQuick\\Dialogs\\quickimpl\\qmldir",
            "PySide6/Qt/qml/QtQuick/Dialogs/quickimpl/qml/FileDialog.qml",
            "PySide6/Qt/qml/QtQuick/Timeline/qmldir",
            "PySide6/Qt/qml/QtQuick/Timeline/Key.qml",
            "PySide6/Qt/translations/qt_de.qm",
            "docsummarizer/ui/qml/App/qmldir",
        )
    ]
    kept, kept_datas = stage_native.keep_used_qt(binaries, datas)
    printed = capsys.readouterr().out
    _LOG.info("%s%s\n%s", printed, kept, kept_datas)
    assert [entry[0] for entry in kept] == [
        "PySide6/QtQuick.abi3.so",
        "PySide6/Qt/lib/libQt6Quick.so.6",
        "PySide6/Qt/plugins/platforms/libqxcb.so",
        "PySide6/Qt/qml/QtQuick/libqtquick2plugin.so",
        "libdeep.so.1",
        "libX11.so.6",
        "libbyname.so.1",
        "libQt6Quick.so.6",
    ]
    assert kept_datas == [datas[0], datas[1], datas[2], datas[6]]
    assert "unused Qt files dropped: 11" in printed


def _sections(text: str) -> list[tuple[str, str]]:
    """``(header, body)`` pairs of a notices file."""
    pairs: list[tuple[str, str]] = []
    for block in text.removesuffix("\n").split("\n\n"):
        if block.startswith("== "):
            pairs.append((block, ""))
        else:
            header, body = pairs[-1]
            pairs[-1] = (header, f"{body}\n\n{block}" if body else block)
    return pairs


def _licences(tmp_path: Path) -> tuple[Path, Path, Path]:
    llama = tmp_path / "llama-licence.txt"
    _ = llama.write_text("stand-in llama.cpp licence\n", encoding="utf-8")
    cpython = tmp_path / "cpython-licence.txt"
    _ = cpython.write_text("stand-in interpreter licence\n", encoding="utf-8")
    fonts = tmp_path / "fonts-licence.txt"
    _ = fonts.write_text("stand-in font licence\n", encoding="utf-8")
    return llama, cpython, fonts


def test_third_party_notices(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Catches a distribution, llama.cpp, the interpreter or the fonts without their licence."""
    found = stage_native.distributions_for(
        ["pytest", "_pytest.main", "pluggy._hooks", "PySide6.QtCore", "libssl.so.3"]
    )
    _LOG.info("distributions: %s", found)
    assert {"pytest", "pluggy"} <= set(found)
    assert any(name.lower().startswith("pyside6") for name in found)
    assert not any("addons" in name.lower() for name in found)
    assert stage_native.distributions_for(["docsummarizer.native"]) == ["docsummarizer"]
    assert found == sorted(set(found))
    assert stage_native.distributions_for(["libssl.so.3"]) == []

    llama, cpython, fonts = _licences(tmp_path)
    out = tmp_path / "build" / "notices.txt"
    assert stage_native.write_notices(["pytest", "pluggy"], llama, cpython, fonts, out) == 2
    printed = capsys.readouterr().out
    _LOG.info("%s", printed)
    sections = _sections(out.read_text(encoding="utf-8"))
    headers = [header for header, _body in sections]
    assert headers[0].startswith("== pytest ")
    assert headers[1].startswith("== pluggy ")
    assert all(body and "no licence file" not in body for _header, body in sections[:2])
    assert sections[2] == (
        "== llama.cpp (bundled native libraries) ==",
        "stand-in llama.cpp licence",
    )
    assert sections[3] == (
        f"== CPython {platform.python_version()} (bundled interpreter) ==",
        "stand-in interpreter licence",
    )
    assert sections[4:] == [
        ("== Bundled fonts (SIL Open Font License 1.1) ==", "stand-in font licence")
    ]
    assert "notices: 2 distributions, " in printed

    missing = tmp_path / "absent.txt"
    for args in ((missing, cpython, fonts), (llama, missing, fonts), (llama, cpython, missing)):
        with pytest.raises(SystemExit, match=r"absent\.txt"):
            _ = stage_native.write_notices(["pytest"], *args, out)
    with pytest.raises(SystemExit, match="no distributions"):
        _ = stage_native.write_notices([], llama, cpython, fonts, out)


def _dist_info(
    site: Path,
    name: str,
    files: dict[str, str],
    *,
    license_files: tuple[str, ...],
    package_files: tuple[str, ...] = (),
) -> None:
    """A stand-in installed distribution; ``package_files`` are written beside it and recorded.

    ``name`` may end in a version after a space; else it is 1.0.
    """
    name, _, version = name.partition(" ")
    version = version or "1.0"
    info = site / f"{name}-{version}.dist-info"
    fields = ["Metadata-Version: 2.4", f"Name: {name}", f"Version: {version}"]
    fields += [f"License-File: {entry}" for entry in license_files]
    all_files = {"METADATA": "\n".join(fields) + "\n", **files}
    for relative, text in all_files.items():
        (info / relative).parent.mkdir(parents=True, exist_ok=True)
        _ = (info / relative).write_text(text, encoding="utf-8")
    for relative in package_files:
        (site / relative).parent.mkdir(parents=True, exist_ok=True)
        _ = (site / relative).write_bytes(b"")
    record = "".join(f"{info.name}/{relative},,\n" for relative in [*all_files, "RECORD"])
    record += "".join(f"{relative},,\n" for relative in package_files)
    _ = (info / "RECORD").write_text(record, encoding="utf-8")


def test_notices_read_metadata_and_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Catches a licence named only in the file list missed, one read twice, or none unmarked.

    Mutation: reading ``License-File`` only drops the NOTICE. ``COPYING`` sits
    where pre-2.4 metadata puts a ``License-File``, beside ``METADATA``.
    """
    site = tmp_path / "site"
    _dist_info(
        site,
        "standin_alpha",
        {
            "licenses/LICENSE": "alpha licence text\n",
            "COPYING": "alpha copying text\n",
            "NOTICE": "alpha notice text\n",
        },
        license_files=("LICENSE", "COPYING"),
    )
    _dist_info(site, "standin_bare", {}, license_files=())
    monkeypatch.setattr(sys, "path", [str(site), *sys.path])
    names = ["standin_alpha", "standin_bare"]
    out = tmp_path / "notices.txt"
    assert stage_native.write_notices(names, *_licences(tmp_path), out) == 2
    printed = capsys.readouterr().out
    _LOG.info("%s", printed)
    text = out.read_text(encoding="utf-8")
    assert text.count("alpha licence text") == 1
    assert text.count("alpha copying text") == 1
    assert "alpha notice text" in text
    sections = dict(_sections(text))
    assert sections["== standin_bare 1.0 =="] == "(no licence file in its metadata)"
    assert "notices: 2 distributions, 3 licence files" in printed


def test_qt_distributions_share_one_licence_section(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches Qt shipped without the licence this app uses it under, or under another one.

    Its Linux wheels bring no licence file and its Windows wheels only a pointer to
    Qt's commercial terms; a later wheel may bring texts of its own, which stay.
    Mutation: keeping the commercial pointer tells a Windows user the wrong terms.
    """
    site = tmp_path / "site"
    commercial = "LicenseRef-Qt-Commercial.txt"
    _dist_info(site, "PySide6_Bare 6.12.0.140", {}, license_files=())
    _dist_info(
        site,
        "PySide6_Texts 6.12.0.1",
        {f"licenses/{commercial}": "commercial terms\n", "licenses/LICENSE": "wheel's own text\n"},
        license_files=(commercial, "LICENSE"),
    )
    _dist_info(site, "shiboken6 6.12.0.1", {}, license_files=())
    monkeypatch.setattr(sys, "path", [str(site), *sys.path])
    texts = tmp_path / "licences"
    texts.mkdir()
    _ = (texts / "LGPL-3.txt").write_text("lesser terms\n", encoding="utf-8")
    _ = (texts / "GPL-3.txt").write_text("general terms\n", encoding="utf-8")
    monkeypatch.setattr(stage_native, "QT_LICENCES", texts)
    names = ["PySide6_Bare", "PySide6_Texts", "shiboken6"]
    out = tmp_path / "notices.txt"
    assert stage_native.write_notices(names, *_licences(tmp_path), out) == 3
    text = out.read_text(encoding="utf-8")
    _LOG.info("%s", text)
    assert "commercial terms" not in text
    sections = dict(_sections(text))
    pointer = "(its licence is in the section on Qt for Python and Qt)"
    assert sections["== PySide6_Bare 6.12.0.140 =="] == pointer
    assert sections["== PySide6_Texts 6.12.0.1 =="] == f"{pointer}\n\nwheel's own text"
    qt = sections["== Qt for Python and Qt 6.12.0 (bundled libraries) =="]
    assert qt.startswith(
        "Bundled distributions: PySide6_Bare 6.12.0.140, PySide6_Texts 6.12.0.1, "
        "shiboken6 6.12.0.1\n"
    )
    assert "(LGPL-3.0)" in qt
    assert "any of those" not in qt  # no module of the bundle is under the GPL alone
    assert "pyside-setup.git/tag/?h=v6.12.0.1\n" in qt
    assert "qt5.git/tag/?h=v6.12.0\n" in qt
    assert "https://doc.qt.io/qt-6/licenses-used-in-qt.html" in qt
    assert "builds with another Qt" in qt
    assert sections["== Qt licence LGPL-3.0 (full text) =="] == "lesser terms"
    assert sections["== Qt licence GPL-3.0 (full text) =="] == "general terms"

    _ = (texts / "GPL-3.txt").write_text("\n", encoding="utf-8")
    with pytest.raises(SystemExit, match=r"GPL-3\.txt is empty"):
        _ = stage_native.write_notices(names, *_licences(tmp_path), out)
    (texts / "LGPL-3.txt").unlink()
    with pytest.raises(SystemExit, match=r"LGPL-3\.txt is missing"):
        _ = stage_native.write_notices(names, *_licences(tmp_path), out)


_RECORD_FIELDS = {
    "libalpha1": "libalpha1\t1:2.0-3ubuntu1\talpha-src\t1:2.0-3",
    "libbeta2": "libbeta2\t4.1-1\tbeta-src\t4.1-1",
}


def _package_record(
    monkeypatch: pytest.MonkeyPatch, owners: dict[str, str]
) -> list[tuple[str, ...]]:
    """A stand-in for the build machine's package record; returns the queries it was asked."""
    asked: list[tuple[str, ...]] = []

    def query(*args: str) -> str:
        asked.append(args)
        if args[0] == "--search":
            found = [path for path in args[1:] if path in owners]
            moved = [f"diversion by standin-merge from: {path}" for path in found]
            return "\n".join([*moved, *(f"{owners[path]}: {path}" for path in found)])
        return "\n".join(_RECORD_FIELDS[name.split(":")[0]] for name in args[2:])

    monkeypatch.setattr(stage_native, "_dpkg_query", query)
    return asked


def _share(tmp_path: Path) -> Path:
    """A stand-in ``/usr/share``: two packages' copyright files and three common licences."""
    share = tmp_path / "share"
    texts = {
        "doc/libalpha1/copyright": "alpha terms: /usr/share/common-licenses/LGPL-2.1.\n",
        "doc/libbeta2/copyright": "beta terms: '/usr/share/common-licenses/LGPL-2.1' or\nGPL-9\n",
        "common-licenses/LGPL-2.1": "stand-in lesser licence\n",
        "common-licenses/BSD": "nobody refers to this one\n",
    }
    for name, text in texts.items():
        (share / name).parent.mkdir(parents=True, exist_ok=True)
        _ = (share / name).write_text(text, encoding="utf-8")
    return share


@pytest.mark.skipif(sys.platform == "win32", reason="only a Linux build bundles system libraries")
def test_system_notices_follow_the_package_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Catches a bundled system library without a notice, or a wheel's library given one.

    ``libbeta`` is recorded under ``/lib``, as packages older than the merge of
    ``/lib`` into ``/usr/lib`` record it, and the interpreter is reached through
    a linked folder. Mutation: asking for the resolved path alone leaves
    ``libbeta`` without an owner.
    """
    host = tmp_path / "host"
    python = tmp_path / "python-3.12.9"
    for folder in (host, python):
        folder.mkdir()
    (tmp_path / "python-3.12").symlink_to(python)
    _ = (host / "libalpha.so.1.2").write_bytes(b"alpha")
    (host / "libalpha.so.1").symlink_to("libalpha.so.1.2")
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "venv"))
    monkeypatch.setattr(sys, "base_prefix", str(python))
    asked = _package_record(
        monkeypatch,
        {
            str((host / "libalpha.so.1.2").resolve()): "libalpha1:amd64",
            str((host / "libalpha-extra.so.1").resolve()): "libalpha1:amd64",
            "/lib/standin/libbeta.so.2": "libbeta2",
        },
    )
    entries = [
        ("libbeta.so.2", "/usr/lib/standin/libbeta.so.2", "BINARY"),
        ("libalpha.so.1", str(host / "libalpha.so.1"), "BINARY"),
        ("libalpha-extra.so.1", str(host / "libalpha-extra.so.1"), "BINARY"),
        ("libQt6Core.so.6", "PySide6/Qt/lib/libQt6Core.so.6", "SYMLINK"),
        ("pkg/core.so", str(tmp_path / "venv" / "pkg" / "core.so"), "EXTENSION"),
        ("libpython3.12.so", str(tmp_path / "python-3.12" / "libpython3.12.so"), "BINARY"),
        ("llama_cpp/lib/libllama.so", str(tmp_path / "native" / "libllama.so"), "BINARY"),
    ]
    out = tmp_path / "notices.txt"
    _ = out.write_text("== CPython 3.12.9 (bundled interpreter) ==\n\nterms\n", encoding="utf-8")
    count = stage_native.add_system_notices(entries, tmp_path / "native", out, _share(tmp_path))
    printed = capsys.readouterr().out
    _LOG.info("%s %s", asked, printed)
    assert count == 3
    assert _sections(out.read_text(encoding="utf-8")) == [
        ("== CPython 3.12.9 (bundled interpreter) ==", "terms"),
        (
            "== libalpha1 1:2.0-3ubuntu1 (system library) ==",
            (
                "Bundled files: libalpha-extra.so.1, libalpha.so.1\n"
                "Source: Ubuntu source package alpha-src 1:2.0-3, from packages.ubuntu.com or "
                "https://launchpad.net/ubuntu/+source/alpha-src\n\n"
                "alpha terms: /usr/share/common-licenses/LGPL-2.1."
            ),
        ),
        (
            "== libbeta2 4.1-1 (system library) ==",
            (
                "Bundled files: libbeta.so.2\n"
                "Source: Ubuntu source package beta-src 4.1-1, from packages.ubuntu.com or "
                "https://launchpad.net/ubuntu/+source/beta-src\n\n"
                "beta terms: '/usr/share/common-licenses/LGPL-2.1' or\nGPL-9"
            ),
        ),
        ("== Licence text of LGPL-2.1 ==", "stand-in lesser licence"),
    ]
    assert "system libraries: 3 from 2 packages, 1 common licences" in printed


@pytest.mark.skipif(sys.platform == "win32", reason="only a Linux build bundles system libraries")
@pytest.mark.parametrize(
    ("library", "absent", "expected"),
    [
        ("libstray.so.1", None, "no installed package owns .*libstray"),
        ("libbeta.so.2", "doc/libbeta2/copyright", "no copyright file of libbeta2"),
        ("libbeta.so.2", "common-licenses/LGPL-2.1", "no common licence LGPL-2.1"),
        (None, None, "no system library"),
    ],
)
def test_system_library_without_notice_stops_the_build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    library: str | None,
    absent: str | None,
    expected: str,
) -> None:
    """Catches a system library, or a licence text one refers to, skipped in silence."""
    _ = _package_record(monkeypatch, {"/usr/lib/standin/libbeta.so.2": "libbeta2:amd64"})
    share = _share(tmp_path)
    if absent:
        (share / absent).unlink()
    out = tmp_path / "notices.txt"
    entries = [(library, f"/usr/lib/standin/{library}", "BINARY")] if library else []
    with pytest.raises(SystemExit, match=expected):
        _ = stage_native.add_system_notices(entries, tmp_path / "native", out, share)
    assert not out.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="only a Linux build bundles system libraries")
@pytest.mark.parametrize(
    ("emptied", "expected"),
    [
        ("doc/libbeta2/copyright", "no copyright file of libbeta2: .*copyright is empty"),
        ("common-licenses/LGPL-2.1", "no common licence LGPL-2.1: .*LGPL-2.1 is empty"),
    ],
)
def test_empty_licence_text_stops_the_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, emptied: str, expected: str
) -> None:
    """Catches a licence file that is there and says nothing, copied as if it did."""
    _ = _package_record(monkeypatch, {"/usr/lib/standin/libbeta.so.2": "libbeta2:amd64"})
    share = _share(tmp_path)
    _ = (share / emptied).write_text(" \n", encoding="utf-8")
    out = tmp_path / "notices.txt"
    entries = [("libbeta.so.2", "/usr/lib/standin/libbeta.so.2", "BINARY")]
    with pytest.raises(SystemExit, match=expected):
        _ = stage_native.add_system_notices(entries, tmp_path / "native", out, share)
    assert not out.exists()


def _share_naming(tmp_path: Path, texts: dict[str, str], **references: str) -> Path:
    """A stand-in ``/usr/share`` whose packages each name one common licence of ``texts``."""
    share = tmp_path / "share"
    (share / "common-licenses").mkdir(parents=True)
    for name, text in texts.items():
        _ = (share / "common-licenses" / name).write_text(text, encoding="utf-8")
    for package, licence in references.items():
        (share / "doc" / package).mkdir(parents=True)
        _ = (share / "doc" / package / "copyright").write_text(
            f"terms: /usr/share/common-licenses/{licence}.\n", encoding="utf-8"
        )
    return share


@pytest.mark.skipif(sys.platform == "win32", reason="only a Linux build bundles system libraries")
@pytest.mark.parametrize(
    ("beta_names", "texts", "expected"),
    [
        ("GPL-2", {"GPL-2": "second"}, [("GPL-2, GPL-2.0", "second")]),
        ("GPL-2.0", {"GPL-2": "second"}, [("GPL-2, GPL-2.0", "second")]),
        (
            "GPL-2",
            {"GPL-2": "second", "GPL-2.0": "its own"},
            [("GPL-2", "second"), ("GPL-2.0", "its own")],
        ),
    ],
)
def test_licence_named_with_a_trailing_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    beta_names: str,
    texts: dict[str, str],
    expected: list[tuple[str, str]],
) -> None:
    """Catches a build stopped by ``GPL-2.0``, a text the system keeps as ``GPL-2``.

    The one section is titled with the text's own name and the one the packages
    use. Mutation: dropping the ending from every name loses a ``GPL-2.0`` that
    is there.
    """
    names = {"libalpha.so.1": "libalpha1", "libbeta.so.2": "libbeta2"}
    _ = _package_record(monkeypatch, {f"/usr/lib/standin/{k}": v for k, v in names.items()})
    share = _share_naming(tmp_path, texts, libalpha1="GPL-2.0", libbeta2=beta_names)
    out = tmp_path / "notices.txt"
    _ = out.write_text("== CPython 3.12.9 (bundled interpreter) ==\n\nterms\n", encoding="utf-8")
    entries = [(name, f"/usr/lib/standin/{name}", "BINARY") for name in names]
    _ = stage_native.add_system_notices(entries, tmp_path / "native", out, share)
    found = _sections(out.read_text(encoding="utf-8"))
    _LOG.info("%s", found)
    assert found[3:] == [(f"== Licence text of {title} ==", text) for title, text in expected]


@pytest.mark.skipif(sys.platform == "win32", reason="only a Linux build bundles system libraries")
@pytest.mark.parametrize(
    ("named", "texts", "expected"),
    [
        ("GPL-2.0", {"GPL-3": "third"}, r"no common licence GPL-2\.0: .*/GPL-2\.0 is missing"),
        ("GPL-2.0", {"GPL-2": " "}, r"no common licence GPL-2, GPL-2\.0: .*/GPL-2 is empty"),
        (
            "GPL-2.0",
            {"GPL-2": "second", "GPL-2.0": " "},
            r"no common licence GPL-2\.0: .*/GPL-2\.0 is empty",
        ),
        ("GPL-2.1", {"GPL-2": "second"}, r"no common licence GPL-2\.1: .*/GPL-2\.1 is missing"),
    ],
)
def test_trailing_zero_excuses_no_other_licence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    named: str,
    texts: dict[str, str],
    expected: str,
) -> None:
    """Catches a licence text that is not there, or is empty, replaced by a near namesake's."""
    _ = _package_record(monkeypatch, {"/usr/lib/standin/libbeta.so.2": "libbeta2:amd64"})
    share = _share_naming(tmp_path, texts, libbeta2=named)
    out = tmp_path / "notices.txt"
    entries = [("libbeta.so.2", "/usr/lib/standin/libbeta.so.2", "BINARY")]
    with pytest.raises(SystemExit, match=expected):
        _ = stage_native.add_system_notices(entries, tmp_path / "native", out, share)
    assert not out.exists()


def test_distributions_follow_files_then_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches a shared package credited to every distribution, or an editable install missed.

    Mutation: mapping by top-level package alone credits ``standin_addons``
    with ``standin_pkg/core.so`` and finds no provider for ``standin_edit``,
    whose record holds no package files (an editable install's shape). Both
    stand-ins record ``standin_pkg/__init__.py``, as split wheels of one
    package do; crediting every recorder of a shared file brings
    ``standin_addons`` back.
    """
    site = tmp_path / "site"
    core = ("standin_pkg/__init__.py", "standin_pkg/core.abi3.so")
    _dist_info(site, "standin_core", {}, license_files=(), package_files=core)
    addons = ("standin_pkg/__init__.py", "standin_pkg/addon.abi3.so")
    _dist_info(site, "standin_addons", {}, license_files=(), package_files=addons)
    _dist_info(site, "standin_edit", {}, license_files=(), package_files=("standin_edit.pth",))
    monkeypatch.setattr(sys, "path", [str(site), *sys.path])
    names = ["standin_pkg/core.abi3.so", "standin_pkg", "standin_edit.module"]
    found = stage_native.distributions_for(names)
    _LOG.info("distributions: %s", found)
    assert found == ["standin_core", "standin_edit"]
    assert stage_native.distributions_for(["standin_pkg.addon"]) == ["standin_addons"]
    shared = stage_native.distributions_for(["standin_pkg"])
    assert shared == ["standin_addons", "standin_core"]
    assert stage_native.distributions_for(["standin_pkg/unrecorded.txt"]) == []


def test_python_license_layouts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches the interpreter's licence looked for in one install layout only.

    Mutation: looking only at ``sys.base_prefix``'s root fails the POSIX case.
    """
    windows = tmp_path / "windows"
    windows.mkdir()
    _ = (windows / "LICENSE.txt").write_text("root\n", encoding="utf-8")
    posix = tmp_path / "posix"
    (posix / "lib" / "python3.12").mkdir(parents=True)
    _ = (posix / "lib" / "python3.12" / "LICENSE.txt").write_text("stdlib\n", encoding="utf-8")
    real = stage_native.python_license()
    _LOG.info("this interpreter's licence: %s", real)
    assert real.is_file()

    def layout(prefix: Path) -> None:
        def stdlib(_name: str) -> str:
            return str(prefix / "lib" / "python3.12")

        monkeypatch.setattr(sys, "base_prefix", str(prefix))
        monkeypatch.setattr(sysconfig, "get_path", stdlib)

    layout(windows)
    assert stage_native.python_license() == windows / "LICENSE.txt"
    layout(posix)
    assert stage_native.python_license() == posix / "lib" / "python3.12" / "LICENSE.txt"
    empty = tmp_path / "empty"
    empty.mkdir()
    layout(empty)
    with pytest.raises(SystemExit) as raised:
        _ = stage_native.python_license()
    message = str(raised.value)
    assert str(empty / "LICENSE.txt") in message
    assert str(empty / "lib" / "python3.12" / "LICENSE.txt") in message
