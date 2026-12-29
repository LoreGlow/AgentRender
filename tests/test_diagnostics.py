import json
import sys

import pytest

from agentrender import cli
from agentrender.build_pipeline import build
from agentrender.diagnostics import inventory


def test_inventory_and_idle_status_do_not_create_workspace(tmp_path, monkeypatch):
    home = tmp_path/"workspace"
    monkeypatch.setenv("AR_BUILD_HOME", str(home))
    monkeypatch.setenv("AR_CUDA_LIB", str(tmp_path/"missing.so"))
    report = inventory()
    assert report["ok"] and report["checks"]["cuda"]["ok"] is None
    assert not report["checks"]["cuda_library"]["ok"]
    assert build("status", "cuda")["state"] == "idle"
    assert not home.exists()


def test_require_cuda_actually_probes_library(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AR_CUDA_LIB", str(tmp_path/"missing.so"))
    monkeypatch.setattr(sys, "argv", ["agentrender", "doctor", "--require", "cuda"])
    with pytest.raises(SystemExit) as ex:
        cli.main()
    result = json.loads(capsys.readouterr().out)
    assert ex.value.code == 1
    assert result["missing"] == ["cuda"]
    assert result["checks"]["cuda"]["error"]
