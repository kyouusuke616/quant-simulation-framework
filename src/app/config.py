"""``--config run.toml`` support: CLI > file > default, with provenance.

The TOML file holds one table per subcommand (``[simulate]``, ``[price]``,
...). Keys are the long option names of that subcommand with ``_`` instead
of ``-`` (``--n-sims`` -> ``n_sims``). Only the table of the running
subcommand is applied; tables of other subcommands are allowed, any other
top-level key or table, and any unknown key in the applied table, is an
error. Values are converted and validated by the same ``type``/``choices``
as the command line; flags take TOML booleans. Relative paths are resolved
against the current working directory, as on the command line.

Which options came from the command line is detected with a second parse
whose defaults are all ``argparse.SUPPRESS``: an option present in that
namespace was typed on the command line (independent of its value, so an
explicit value equal to the default still counts as ``"cli"``).

Reading TOML requires ``tomllib`` (Python 3.11+). On Python 3.10 the file is
refused with a clear error; ``tomli`` is neither imported nor installed.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
from hashlib import sha256
from pathlib import Path
import sys
from typing import Any

#: Options whose TOML value may also be an array (joined with commas).
LIST_OPTIONS = frozenset({"assets", "weights"})


def option_actions(parser: argparse.ArgumentParser) -> dict[str, argparse.Action]:
    """Optional (non-positional) actions keyed by their configuration name.

    The name is the first long option string without ``--`` and with ``_``;
    ``--help`` and ``--config`` are excluded. Each action's ``dest`` equals
    that name (checked), so the parsed namespace uses the same keys.
    """
    result = {}
    for action in parser._actions:  # argparse exposes no public iterator
        longs = [option for option in action.option_strings if option.startswith("--")]
        if not longs or isinstance(action, argparse._HelpAction):
            continue
        name = longs[0][2:].replace("-", "_")
        if name == "config":
            continue
        if action.dest != name:  # pragma: no cover - guarded by the parser builders
            raise AssertionError(f"option {longs[0]} must use dest {name!r}")
        result[name] = action
    return result


def suppress_defaults(parser: argparse.ArgumentParser) -> None:
    """Make every optional action of ``parser`` default to ``SUPPRESS``."""
    for action in parser._actions:
        if action.option_strings:
            action.default = argparse.SUPPRESS


_PY310_MESSAGE = ("--config requires Python 3.11+ (standard-library tomllib); this is Python "
                  "{major}.{minor}. tomli is not used: pass the options on the command line "
                  "instead.")

if sys.version_info >= (3, 11):
    import tomllib

    def _parse_toml(content: bytes, path: Path) -> dict[str, Any]:
        try:
            return tomllib.loads(content.decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise ValueError(f"Configuration file {path} is not UTF-8 text: {exc}") from exc
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(f"Configuration file {path} is not valid TOML: {exc}") from exc
else:
    def _parse_toml(content: bytes, path: Path) -> dict[str, Any]:
        raise ValueError(_PY310_MESSAGE.format(major=3, minor=10))


def load_toml(path: Path) -> tuple[dict[str, Any], str]:
    """Return the parsed TOML document and the SHA-256 of its bytes.

    Before Python 3.11 this raises ``ValueError`` without reading the file.
    """
    version = sys.version_info
    if tuple(version[:2]) < (3, 11):
        raise ValueError(_PY310_MESSAGE.format(major=version[0], minor=version[1]))
    content = Path(path).read_bytes()
    return _parse_toml(content, path), sha256(content).hexdigest()


def config_table(document: Mapping[str, Any], subcommand: str,
                 subcommands: Iterable[str], path: Path) -> dict[str, Any]:
    """Return the ``[subcommand]`` table, rejecting unknown top-level entries."""
    known = set(subcommands)
    unknown = sorted(key for key in document if key not in known)
    if unknown:
        raise ValueError(f"Configuration file {path}: unknown top-level keys {unknown}; "
                         f"expected only tables named after subcommands {sorted(known)}.")
    for key, value in document.items():
        if not isinstance(value, dict):
            raise ValueError(f"Configuration file {path}: [{key}] must be a table.")
    if subcommand not in document:
        raise ValueError(f"Configuration file {path} has no [{subcommand}] table.")
    return dict(document[subcommand])


def convert_value(name: str, action: argparse.Action, value: Any) -> Any:
    """Convert one TOML value with the option's own ``type`` and ``choices``."""
    where = f"configuration key {name!r}"
    if action.nargs == 0:  # store_true flags
        if not isinstance(value, bool):
            raise ValueError(f"{where} must be a boolean (true/false).")
        return value
    if isinstance(value, bool):
        raise ValueError(f"{where} must not be a boolean.")
    if isinstance(value, list) and name in LIST_OPTIONS:
        if not value or any(isinstance(item, (bool, list, dict)) for item in value):
            raise ValueError(f"{where} must be a non-empty array of scalars.")
        value = ",".join(str(item) for item in value)
    if not isinstance(value, (str, int, float)):
        raise ValueError(f"{where} must be a string or a number.")
    text = value if isinstance(value, str) else repr(value)
    converter = action.type
    try:
        converted = converter(text) if callable(converter) else text
    except (argparse.ArgumentTypeError, ValueError, TypeError) as exc:
        raise ValueError(f"{where}: {exc}") from exc
    if action.choices is not None and converted not in action.choices:
        choices = ", ".join(map(str, action.choices))
        raise ValueError(f"{where}: invalid choice {converted!r} (choose from {choices}).")
    return converted


def resolve(args: argparse.Namespace, given: argparse.Namespace,
            parser: argparse.ArgumentParser, subcommand: str,
            subcommands: Iterable[str]) -> dict[str, Any]:
    """Apply CLI > file > default to ``args`` and return ``run_configuration``.

    ``args`` is the namespace parsed with real defaults; ``given`` the one
    parsed with suppressed defaults (only options typed on the command line).
    Returns ``{"config_file", "config_sha256", "sources"}``.
    """
    actions = option_actions(parser)
    from_cli = set(vars(given))
    config_path = getattr(args, "config", None)
    values: dict[str, Any] = {}
    sha = None
    if config_path is not None:
        document, sha = load_toml(config_path)
        table = config_table(document, subcommand, subcommands, config_path)
        unknown = sorted(key for key in table if key not in actions)
        if unknown:
            raise ValueError(f"Configuration file {config_path}: unknown keys {unknown} in "
                             f"[{subcommand}]; valid keys: {sorted(actions)}.")
        values = {key: convert_value(key, actions[key], value) for key, value in table.items()}
    sources = {}
    for name in actions:
        if name in from_cli:
            sources[name] = "cli"
        elif name in values:
            setattr(args, name, values[name])
            sources[name] = "file"
        else:
            sources[name] = "default"
    return {"config_file": None if config_path is None else str(config_path),
            "config_sha256": sha, "sources": sources}
