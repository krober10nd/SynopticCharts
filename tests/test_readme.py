"""The commands and settings in the documentation must be real."""

import dataclasses
import json
import re
import shlex
import sys
from pathlib import Path

import pytest
import yaml

import synoptic_charts
from synoptic_charts import Config, cli

ROOT = Path(__file__).parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
GUIDE = (ROOT / "docs" / "configuration.md").read_text(encoding="utf-8")
COMMANDS = [line for block in re.findall(r"```bash\n(.*?)```", README, re.S)
            for line in block.splitlines() if line.startswith("synoptic-charts")]


@pytest.mark.parametrize("command", COMMANDS)
def test_command_is_accepted(command, monkeypatch):
    called = []
    for name in [n for n in dir(cli) if n.startswith("cmd_")]:
        monkeypatch.setattr(cli, name, lambda args, name=name: called.append((name, args)) or 0)
    monkeypatch.setattr(sys, "argv", shlex.split(command))
    assert cli.main() == 0
    words = shlex.split(command)
    assert called[0][0] == "cmd_" + (words[1].replace("-", "_") if len(words) > 1 else "app")
    assert getattr(called[0][1], "region", "CONUS") in synoptic_charts.REGIONS


def test_python_example_runs(monkeypatch):
    calls = []
    monkeypatch.setattr(synoptic_charts, "create_chart", lambda *a, **k: calls.append((a, k)))
    for block in re.findall(r"```python\n(.*?)```", README, re.S):
        exec(compile(block, "README.md", "exec"), {})
    assert len(calls) == 1


def test_links_exist():
    for target in re.findall(r"\]\((?!http)([^)#]+)\)", README) + re.findall(r'(?:src|srcset)="(?!http)([^"]+)"', README):
        assert (ROOT / target).exists(), target


def test_configuration_files_use_real_settings():
    real = {f.name for f in dataclasses.fields(Config)}
    blocks = [(json.loads if kind == "json" else yaml.safe_load)(text)
              for kind, text in re.findall(r"```(json|yaml)\n(.*?)```", GUIDE, re.S)]
    assert blocks
    for block in blocks:
        assert not set(block) - real, set(block) - real
