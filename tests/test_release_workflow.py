# SPDX-License-Identifier: MIT
"""The release's native pins: one manifest, and the install routes that must agree with it."""

from __future__ import annotations

import json
import logging
import re
import tomllib
from pathlib import Path
from typing import cast

from packaging.requirements import Requirement

_LOG = logging.getLogger(__name__)
_REPO = Path(__file__).resolve().parents[1]
_LEGACY_FLAGS = [
    "-DGGML_NATIVE=OFF",
    "-DGGML_AVX=OFF",
    "-DGGML_AVX2=OFF",
    "-DGGML_BMI2=OFF",
    "-DGGML_FMA=OFF",
    "-DGGML_F16C=OFF",
    "-DGGML_AVX512=OFF",
]


def _get(node: object, key: str) -> object:
    assert isinstance(node, dict), f"expected an object holding {key!r}, got {node!r}"
    return cast("dict[str, object]", node)[key]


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
