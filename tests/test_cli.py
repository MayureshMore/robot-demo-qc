import argparse
import sys
import types

import pytest

from demo_qc import cli


def test_help_lists_every_planned_command_and_stubs_name_their_issue(capsys):
    sub = next(a for a in cli.build_parser()._actions if isinstance(a, argparse._SubParsersAction))
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    out = capsys.readouterr().out
    for _, _, commands in cli.PLANNED:
        for name, _, issue in commands:
            assert name in sub.choices and name in out
            func = sub.choices[name].get_default("func")  # None when the module sets it on sub-actions
            if func is not None and func.__qualname__.startswith("_stub"):
                assert f"#{issue}" in out


def test_stub_names_its_issue_and_owner(monkeypatch, capsys):
    # Hide every module, so this holds whichever workstreams have registered their commands.
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: None)
    assert cli.main(["scan", "armnet/armnetbench_v01_lerobot_so101"]) == 2
    assert "issue #14, owner ZP" in capsys.readouterr().err
    assert cli.main(["issues", "draft"]) == 2
    assert "issue #18, owner SP" in capsys.readouterr().err


def test_no_command_prints_help(capsys):
    assert cli.main([]) == 1
    assert "usage: demo-qc" in capsys.readouterr().out


def test_a_module_with_register_replaces_its_stub(monkeypatch, capsys):
    fake = types.ModuleType("demo_qc.shift")

    def register(sub):
        p = sub.add_parser("report", help="End-of-shift report")
        p.add_argument("--since", required=True)
        p.set_defaults(func=lambda args: print(f"since {args.since}") or 0)

    fake.register = register
    fake.__spec__ = types.SimpleNamespace(name="demo_qc.shift")
    monkeypatch.setitem(sys.modules, "demo_qc.shift", fake)
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(cli.importlib, "import_module", lambda name: sys.modules.get(name, types.ModuleType(name)))
    assert cli.main(["report", "--since", "2026-11-30"]) == 0
    assert capsys.readouterr().out.strip() == "since 2026-11-30"
