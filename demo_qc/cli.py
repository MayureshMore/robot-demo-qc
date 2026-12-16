"""The `demo-qc` command (I8).

Each workstream's module adds its own commands with `register(subparsers)`, so nobody edits this
file to add a command. Until a module exists, its commands are stubs that name the issue and owner.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import sys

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
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 1
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
