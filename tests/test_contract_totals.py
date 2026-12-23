# SPDX-License-Identifier: MIT
"""The size of the contracts that need no GUI: settings, command line, two dataclasses.

A test beside each feature checks the names that feature adds. A key, an option or
a field nobody meant to add shows only in a count of all of them. Each failure
prints the names, so it says which one is new or missing.
"""

from __future__ import annotations

import dataclasses
import json
from typing import cast

from docsummarizer.cli import _build_parser
from docsummarizer.model_manager import ModelConfig, StructuredSummary
from docsummarizer.settings import Settings, save_settings, settings_path

SETTINGS_KEY_TOTAL = 7
CLI_POSITIONAL_TOTAL = 1
CLI_OPTION_TOTAL = 12
MODEL_CONFIG_FIELD_TOTAL = 13
STRUCTURED_SUMMARY_FIELD_TOTAL = 11


def test_settings_json_key_total() -> None:
    saved = save_settings(Settings())
    keys = sorted(cast("dict[str, object]", json.loads(settings_path().read_text("utf-8"))))
    assert len(keys) == SETTINGS_KEY_TOTAL, ", ".join(keys)
    assert saved is True


def test_cli_argument_totals() -> None:
    """``--help`` is argparse's own and does not count; an on/off pair is one option."""
    actions = [action for action in _build_parser()._actions if action.dest != "help"]
    positional = sorted(action.dest for action in actions if not action.option_strings)
    options = sorted(action.option_strings[-1] for action in actions if action.option_strings)
    assert len(positional) == CLI_POSITIONAL_TOTAL, ", ".join(positional)
    assert len(options) == CLI_OPTION_TOTAL, ", ".join(options)


def test_model_config_field_total() -> None:
    names = sorted(field.name for field in dataclasses.fields(ModelConfig))
    assert len(names) == MODEL_CONFIG_FIELD_TOTAL, ", ".join(names)
    assert isinstance(vars(ModelConfig)["size_gb"], property)


def test_structured_summary_field_total() -> None:
    names = sorted(field.name for field in dataclasses.fields(StructuredSummary))
    assert len(names) == STRUCTURED_SUMMARY_FIELD_TOTAL, ", ".join(names)
    assert isinstance(vars(StructuredSummary)["degraded"], property)
