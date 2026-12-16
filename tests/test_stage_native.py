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
import struct
import sys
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
