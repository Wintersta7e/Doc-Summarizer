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
  ``pip freeze`` equal to the release lock.

Usage:
    python scripts/release_gate.py g1 [--native-root build/native] [--objdump PATH]
    python scripts/release_gate.py g2 [--native-root build/native]
        [--manifest native-libs.json] [--lock release-requirements.txt]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

from stage_native import HOST_PLATFORM, SET_DIRS, sha256_file

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    ToolLines = Callable[[list[str]], Iterable[str]]

_PACKAGE = "llama-cpp-python"
_PROJECT = "pyproject.toml"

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
    register or VEX encoding.

    Returns:
        One ``<class> <count>`` line per class over its limit.
    """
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


def _pins(lines: Iterable[str]) -> dict[str, tuple[str, str]]:
    """``{normalized name: (name, version)}`` of requirement or freeze lines.

    A ``name @ <url>`` line takes its version from the wheel file name it ends in.
    """
    pins: dict[str, tuple[str, str]] = {}
    for raw in lines:
        line = raw.strip()
        pin = _PIN_LINE.match(line)
        url = None if pin else _URL_LINE.match(line)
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
    pin = str(
        cast("dict[str, object]", json.loads(manifest.read_text(encoding="utf-8")))[
            "llama_cpp_python"
        ]
    )
    package = _installed_package()
    lines, failures = _version_checks(pin, package, native_root, pyproject)
    lib_lines, lib_failures = _lib_checks(package, native_root)
    lock_lines, lock_failures, scanned = _lock_checks(pin, freeze(), lock, _project_name(pyproject))
    return GateResult(
        "g2", scanned, [*lines, *lib_lines, *lock_lines], [*failures, *lib_failures, *lock_failures]
    )


class _Args(argparse.Namespace):
    """The parsed command line."""

    gate: str = ""
    native_root: Path = Path("build/native")
    manifest: Path = Path("native-libs.json")
    asset: Path | None = None
    lock: Path = Path("release-requirements.txt")
    objdump: str | None = None


def _run_g1(args: _Args) -> GateResult:
    objdump = args.objdump or shutil.which("objdump") or shutil.which("llvm-objdump")
    if objdump is None or HOST_PLATFORM is None:
        return GateResult(
            "g1", 0, [], [f"no objdump on PATH, or no native sets for {sys.platform}"]
        )
    return g1(args.native_root, HOST_PLATFORM, objdump, _tool_lines)


def _run_g2(args: _Args) -> GateResult:
    return g2(args.native_root, args.manifest, Path(_PROJECT), args.lock)


_GATES: dict[str, Callable[[_Args], GateResult]] = {"g1": _run_g1, "g2": _run_g2}


def main(argv: list[str] | None = None) -> int:
    """Run the gate the command line names; 0 when it scanned something and nothing failed."""
    parser = argparse.ArgumentParser(description="Run one release gate.")
    _ = parser.add_argument("gate", choices=sorted(_GATES))
    _ = parser.add_argument("--native-root", type=Path, default=_Args.native_root)
    _ = parser.add_argument("--manifest", type=Path, default=_Args.manifest)
    _ = parser.add_argument("--asset", type=Path, help="the built binary (g3 and later)")
    _ = parser.add_argument("--lock", type=Path, default=_Args.lock)
    _ = parser.add_argument("--objdump", help="the objdump to run (default: objdump on PATH)")
    args = parser.parse_args(argv, namespace=_Args())
    result = _GATES[args.gate](args)
    for line in result.lines:
        print(line)
    print(f"scanned: {result.scanned}")
    for failure in result.failures:
        print(f"FAILED: {failure}")
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
