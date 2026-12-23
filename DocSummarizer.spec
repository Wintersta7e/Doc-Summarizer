# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec for DocSummarizer (Qt/QML "Abstract Console" UI).

Build a single portable executable with:
    pyinstaller DocSummarizer.spec        # -> dist/DocSummarizer[.exe]

Builds for the HOST platform (PyInstaller does not cross-compile): run it on
Windows to produce the portable .exe. The ~2.5 GB model is NOT bundled — it is
downloaded into the app-data dir on first run.

Stage the pinned llama.cpp library sets first:
    python scripts/stage_native.py --out build/native
"""

import json
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

spec_dir = Path(SPECPATH)
src_dir = spec_dir / "src"
native_root = spec_dir / "build" / "native"
notices = spec_dir / "build" / "THIRD_PARTY_NOTICES.txt"

sys.path.insert(0, str(spec_dir / "scripts"))
from stage_native import (
    HOST_PLATFORM,
    LLAMA_LICENSE,
    add_system_notices,
    bundle_binaries,
    distributions_for,
    drop_foreign_native,
    keep_used_qt,
    python_license,
    write_notices,
)

# The staged sets ship as llama_cpp/{lib,lib_vulkan,lib_legacy}; the app picks
# one at start-up. The manifest says whether Linux ships the Vulkan set.
manifest = json.loads((spec_dir / "native-libs.json").read_text(encoding="utf-8"))
llama_binaries = bundle_binaries(
    native_root, platform=HOST_PLATFORM, linux_vulkan=bool(manifest["linux_vulkan"])
)
staged_names = {Path(source).name for source, _dest in llama_binaries}

# Ship the QML sources as data, preserving the package-relative layout so
# app.py's ``Path(__file__).parent / "qml"`` resolves inside the bundle.
qml_root = src_dir / "docsummarizer" / "ui" / "qml"
qml_datas = [
    (str(f), str(f.parent.relative_to(src_dir)))
    for f in qml_root.rglob("*")
    if f.is_file()
]


a = Analysis(
    [str(spec_dir / "run.py")],
    pathex=[str(src_dir)],
    binaries=llama_binaries,
    # py3langid loads its model file at run time; PyInstaller does not see it.
    # The app's own metadata lets importlib.metadata report its version.
    datas=qml_datas + collect_data_files("py3langid") + copy_metadata("docsummarizer"),
    # Every package module: some are imported by name at run time, which
    # PyInstaller's static analysis cannot see.
    hiddenimports=collect_submodules("docsummarizer")
    + [
        # Qt modules the UI uses. PyInstaller's hooks for them collect every QML
        # module and plugin of Qt; keep_used_qt below leaves out what the app
        # does not use.
        "PySide6.QtCore",
        "PySide6.QtGui",
        "PySide6.QtQml",
        "PySide6.QtQuick",
        # Third-party.
        "llama_cpp",
        "pypdf",
        "docx",
        "striprtf",
        "chardet",
        "psutil",
        "py3langid",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "customtkinter",
        "tkinter",
        # Heavy PySide6 modules we never import. Excluding them avoids pulling
        # in broken/irrelevant hooks and keeps the bundle smaller.
        "PySide6.QtMultimedia",
        "PySide6.QtMultimediaWidgets",
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtWebEngineQuick",
        "PySide6.Qt3DCore",
        "PySide6.Qt3DRender",
        "PySide6.QtCharts",
        "PySide6.QtDataVisualization",
        "PySide6.QtWebSockets",
        "PySide6.QtBluetooth",
        "PySide6.QtPositioning",
    ],
    noarchive=False,
)

# Dependency analysis copies the staged libraries' dependencies to the bundle
# root, where the loader would find them before the chosen set's own files.
a.binaries = drop_foreign_native(a.binaries, staged_names)

# Only the parts of Qt the app uses, listed in stage_native.py, and the libraries
# they need. Before the notices, which name what is left.
a.binaries, a.datas = keep_used_qt(a.binaries, a.datas)

# Licence notices of every bundled distribution, llama.cpp, the interpreter and
# the fonts, at the archive root.
write_notices(
    distributions_for(name for name, _source, _kind in [*a.pure, *a.binaries, *a.datas]),
    native_root / LLAMA_LICENSE,
    python_license(),
    qml_root / "App" / "fonts" / "OFL.txt",
    notices,
)
# A Linux build also bundles the build machine's own system libraries; their
# notices come from its package record.
if HOST_PLATFORM == "linux":
    add_system_notices(a.binaries, native_root, notices)
a.datas.append(("THIRD_PARTY_NOTICES.txt", str(notices), "DATA"))

pyz = PYZ(a.pure, a.zipped_data)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name="DocSummarizer",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    # UPX can corrupt Qt's shared libraries; keep it off for a reliable build.
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
)
