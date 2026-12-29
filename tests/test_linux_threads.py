"""CPU quota and explicit thread budgets for Linux Blender child processes."""
from pathlib import Path
import pytest
from agentrender import client

@pytest.mark.parametrize("quota,affinity,expected", [("2100000 100000",180,16), ("250000 100000",180,2), ("50000 100000",180,1), ("max 100000",4,4)])
def test_linux_gpu_thread_budget_respects_container_quota(monkeypatch, quota, affinity, expected):
    monkeypatch.delenv("AR_BLENDER_THREADS", raising=False)
    monkeypatch.setattr(client.sys, "platform", "linux")
    monkeypatch.setattr(client.os, "sched_getaffinity", lambda _: set(range(affinity)))
    monkeypatch.setattr(Path, "read_text", lambda self: quota)
    assert client._blender_thread_budget() == expected

@pytest.mark.parametrize("value", ["0", "-1", "bad"])
def test_invalid_explicit_threads_fail_before_spawning(monkeypatch, value):
    monkeypatch.setenv("AR_BLENDER_THREADS", value)
    with pytest.raises(ValueError, match="positive integer"):
        client._blender_thread_budget()

def test_explicit_threads_override_automatic_budget(monkeypatch):
    monkeypatch.setenv("AR_BLENDER_THREADS", "24")
    assert client._blender_thread_budget() == 24
