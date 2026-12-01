#!/usr/bin/env python3
"""Resolve the shared stable PyTorch X.Y series for all compatibility checks."""

import argparse
import json
import os
import re
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "pytorch-versions.json"
NUMBER = r"(?:0|[1-9][0-9]*)"
SERIES = re.compile(rf"{NUMBER}\.{NUMBER}")
STABLE_BUILD = re.compile(
    rf"(?P<series>{NUMBER}\.{NUMBER})(?:\.{NUMBER})*(?:\.post{NUMBER})?"
    r"(?:\+[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*)?"
)


def validate_series(value):
    """Return an X.Y series or raise ValueError without coercion."""
    if not isinstance(value, str) or not SERIES.fullmatch(value):
        raise ValueError(
            "PyTorch series must use X.Y, such as 2.15 "
            "(no exact patch, ranges, suffixes, or whitespace)"
        )
    return value


def matches_series(actual, series):
    """Match normalized stable release/post/local builds to an X.Y series.

    Invalid actual versions and prerelease/dev builds return False.
    An invalid requested series raises ValueError.
    """
    expected = validate_series(series)
    if not isinstance(actual, str):
        return False
    match = STABLE_BUILD.fullmatch(actual)
    return match is not None and match.group("series") == expected


def validate_series_list(value):
    """Validate one to three distinct series, preserving first-seen order."""
    if not isinstance(value, list) or not value:
        raise ValueError(
            "PyTorch series must be a nonempty JSON array of strings"
        )
    series = []
    for item in value:
        item = validate_series(item)
        if item not in series:
            series.append(item)
    if len(series) > 3:
        raise ValueError("Select at most three distinct PyTorch X.Y series")
    return series


def decode_json(text, source):
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {source}: {exc.msg}") from exc


def selected_versions(override=None, config=DEFAULT_CONFIG):
    """Select the three defaults, or a complete override of one to three series."""
    if not override and (
        source_inputs := os.environ.get("BUDDY_CI_SOURCE_INPUTS")
    ):
        # A retry should test the same series as the original manual build.
        original = decode_json(source_inputs, "BUDDY_CI_SOURCE_INPUTS")
        if not isinstance(original, dict):
            raise ValueError("BUDDY_CI_SOURCE_INPUTS must be a JSON object")
        override = original.get("pytorch_versions")

    if override is not None:
        if not isinstance(override, str):
            raise ValueError("--override must be a JSON string")
        if override.strip():
            return validate_series_list(decode_json(override, "--override"))

    path = Path(config)
    try:
        data = decode_json(path.read_text(encoding="utf-8"), str(path))
    except OSError as exc:
        raise ValueError(
            f"Cannot read PyTorch series config {path}: {exc}"
        ) from exc
    if not isinstance(data, dict) or set(data) != {"series"}:
        raise ValueError("PyTorch config must contain only the series array")
    series = validate_series_list(data["series"])
    if len(data["series"]) != 3 or len(series) != 3:
        raise ValueError(
            "Default configuration must contain exactly three distinct series"
        )
    return series


def selected_dependency_version(value="", config=DEFAULT_CONFIG):
    """Resolve one build input to an X.Y series without changing install scope."""
    if value == "":
        return selected_versions(config=config)[0]
    return validate_series(value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile", choices=("compat", "smoke"), help=argparse.SUPPRESS
    )
    parser.add_argument(
        "--override",
        help="JSON array of one to three X.Y series; empty uses all three defaults",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--format", choices=("json", "lines"), default="json")
    parser.add_argument(
        "--first",
        action="store_true",
        help="Print only the first X.Y series as plain text",
    )
    args = parser.parse_args(argv)
    try:
        series = selected_versions(args.override, args.config)
    except ValueError as exc:
        parser.error(str(exc))

    if args.first:
        print(series[0])
    elif args.format == "lines":
        print("\n".join(series))
    else:
        print(json.dumps(series))


if __name__ == "__main__":
    main()
