# SPDX-License-Identifier: MIT
"""The size of the contract between the bridge and QML.

A test beside each feature checks the names that feature adds. A member nobody
meant to add shows only in a count of the whole class. Each failure prints the
names, so it says which one is new or missing.
"""

from __future__ import annotations

from typing import cast

from PySide6.QtCore import QMetaMethod, QMetaObject

from docsummarizer.ui.bridge import ConsoleBridge

PROPERTY_TOTAL = 44
SIGNAL_TOTAL = 20
SLOT_TOTAL = 33

# The class's own members only; PySide6's type stubs do not declare the attribute.
_META = cast("QMetaObject", vars(ConsoleBridge)["staticMetaObject"])


def _methods(kind: QMetaMethod.MethodType) -> list[str]:
    """The public names of one kind: overloads count once, a leading ``_`` not at all."""
    methods = [_META.method(i) for i in range(_META.methodOffset(), _META.methodCount())]
    names = {method.name().toStdString() for method in methods if method.methodType() == kind}
    return sorted(name for name in names if not name.startswith("_"))


def test_console_bridge_property_total() -> None:
    names = sorted(
        str(_META.property(i).name()) for i in range(_META.propertyOffset(), _META.propertyCount())
    )
    assert len(names) == PROPERTY_TOTAL, ", ".join(names)


def test_console_bridge_signal_total() -> None:
    names = _methods(QMetaMethod.MethodType.Signal)
    assert len(names) == SIGNAL_TOTAL, ", ".join(names)


def test_console_bridge_slot_total() -> None:
    names = _methods(QMetaMethod.MethodType.Slot)
    assert len(names) == SLOT_TOTAL, ", ".join(names)
