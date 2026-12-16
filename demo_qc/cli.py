"""The `demo-qc` command (I8).

Each workstream's module adds its own commands with `register(subparsers)`, so nobody edits this
file to add a command. Until a module exists, its commands are stubs that name the issue and owner.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import re
import sys
from pathlib import Path

from demo_qc import __version__

# module, owner, commands as (name, help, issue number)
PLANNED = (
    ("demo_qc.checks", "ZP", (("scan", "Score every episode; write the scan CSV and HTML report", 14),
                              ("calibrate", "Set check thresholds from human demos", 13))),
    ("demo_qc.labels", "MM", (("sample", "Draw the fixed evaluation sample", 4),
                              ("label", "Label episodes blind to the operator label", 5))),
    ("demo_qc.judge", "MM", (("judge", "Judge task success with a vision-language model", 6),)),
    ("demo_qc.evaluate", "MM", (("evaluate", "Evaluate judge setups and rule checks against labels", 9),)),
    ("demo_qc.issues", "SP", (("issues", "Draft, list and resolve issues with clips", 18),)),
    ("demo_qc.shift", "SP", (("report", "End-of-shift report", 19),)),
    ("demo_qc.app", "SP", (("app", "Launch the Gradio demo", 20),)),
)  # fmt: skip


def _stub(command: str, owner: str, issue: int):
    def run(args: argparse.Namespace) -> int:
        print(f"demo-qc {command}: not implemented yet (issue #{issue}, owner {owner})", file=sys.stderr)
        return 2

    return run


def load_env_file(path: str | Path = ".env") -> list[str]:
    """Set variables from a KEY=VALUE file (such as ANTHROPIC_API_KEY) that are not set already.

    Returns the names it set, never the values. Blank values are skipped, so a copy of
    .env.example sets nothing. The file is git-ignored; keys never go on a command line.
    """
    path = Path(path)
    if not path.is_file():
        return []
    names = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or line.startswith("#") or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        if value and key not in os.environ:
            os.environ[key] = value
            names.append(key)
    return names


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="demo-qc", description="Score robot demo episodes, judge task success, and log issues with clips."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    for module, owner, commands in PLANNED:
        mod = importlib.import_module(module) if importlib.util.find_spec(module) else None
        if mod is not None and hasattr(mod, "register"):
            mod.register(sub)
        for name, help_, issue in commands:
            if name in sub.choices:  # the module registered it
                continue
            stub = sub.add_parser(name, help=f"{help_} [not yet: #{issue}, {owner}]")
            stub.add_argument("args", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
            stub.set_defaults(func=_stub(name, owner, issue))
    return parser


def main(argv: list[str] | None = None) -> int:
    load_env_file()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 1
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
