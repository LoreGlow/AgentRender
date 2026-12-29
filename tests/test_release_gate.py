import copy
import math
import subprocess
import sys

import pytest

from benchmark_suite.release_gate import summarize, TIERS
from agentrender.build_recipes import sync_patch
from agentrender import cli


def observations():
    metric = dict(rgba_max_abs_err=0, ssim=1.0, psnr_db=80, pct_err_gt_20=0, alpha_max_err=0)
    return [dict(engine=engine, tier=tier, scene=scene, base_ms=4, opt_ms=2,
                 repeat=metric.copy(), frames=[metric.copy()])
            for engine in ("blender", "ue") for tier in TIERS for scene in ("a", "b")
            for _ in range(6)]


def test_all_tiers_must_beat_baseline_and_pass_quality():
    rows = observations()
    assert summarize(rows)["pass"]
    assert not summarize(rows[:-1])["pass"]
    assert not summarize([])["pass"]
    for key, value in (("opt_ms", 27), ("frames", []), ("tier", "relaxed")):
        changed = copy.deepcopy(rows)
        changed[0][key] = value
        assert not summarize(changed)["pass"]
    rows[0]["frames"][0]["rgba_max_abs_err"] = 2
    result = summarize(rows)
    assert not result["pass"]
    assert result["groups"]["blender/strict"]["speedup"] is None


def test_repeats_and_nonfinite_times_block_publication():
    rows = observations()
    rows[-1]["repeat"]["ssim"] = .98
    assert not summarize(rows)["pass"]
    for elapsed in (math.inf, math.nan, 0, -1):
        rows[0]["base_ms"] = elapsed
        with pytest.raises(ValueError):
            summarize(rows)


def test_scoped_sync_generated_locally():
    src = '#include "util/time.h"\nDeviceTypeMask BlenderSession::device_override;\n'
    for name in ("render", "create_session", "reset_session", "synchronize"):
        src += "void BlenderSession::"+name+"()\n{\n}\n"
    patch = sync_patch(src)
    assert patch.count("+  const auto sync_scope = stable_sync_scope(background);") == 4
    assert "AR_CYCLES_STRICT_SYNC" in patch


def test_cli_respects_reproducible_thread_budget(monkeypatch):
    calls = []
    monkeypatch.setenv("AR_BLENDER_THREADS", "1")
    monkeypatch.setattr(subprocess, "call", lambda cmd: calls.append(cmd) or 0)
    monkeypatch.setattr(sys, "argv", ["agentrender","serve","--blender","/tmp/mock_blender"])
    with pytest.raises(SystemExit) as res:
        cli.main()
    assert res.value.code == 0
    assert calls[0][calls[0].index("-t")+1] == "1"


def test_baseline_tree_uses_repo_root(monkeypatch, tmp_path):
    from benchmark_suite.release_gate import materialize_baseline, HERE
    def git(cmd, cwd):
        assert cwd == HERE.parent
        if cmd[1] == 'ls-tree':
            return b'agentrender/backends/blender_daemon.py\nagentrender/native/kernels.metal\n'
        assert cmd[-1].endswith(':agentrender/backends/blender_daemon.py')
        return b'baseline'
    monkeypatch.setattr(subprocess, 'check_output', git)
    materialize_baseline(tmp_path)
    assert (tmp_path/'agentrender/backends/blender_daemon.py').read_bytes() == b'baseline'
    assert not (tmp_path/'agentrender/native').exists()
    monkeypatch.setattr(subprocess, 'check_output', lambda *a, **kw: b'')
    with pytest.raises(RuntimeError):
        materialize_baseline(tmp_path)


def test_background_worker_scopes_tbb_and_restores_after_exception(monkeypatch):
    import ctypes
    from types import SimpleNamespace
    from scripts.build_strict_worker import GUARD
    calls = []
    def begin():
        calls.append('enter')
        return 23
    def end(handle):
        calls.append(handle)
    def fail():
        raise LookupError
    plugin = SimpleNamespace(begin_sync=begin, end_sync=end)
    api = SimpleNamespace(render=fail, reset=lambda: None, create=lambda: None, sync=lambda: 7)
    monkeypatch.setitem(sys.modules, '_cycles', api)
    monkeypatch.setitem(sys.modules, 'bpy', SimpleNamespace(
        app=SimpleNamespace(background=True, version=(4, 5, 3))))
    monkeypatch.setattr(ctypes, 'CDLL', lambda _: plugin)
    exec(GUARD, {'LIBRARY': 'mock'})
    assert api.sync() == 7
    with pytest.raises(LookupError):
        api.render()
    assert calls == ['enter', 23, 'enter', 23]


def test_worker_only_changes_explicit_background_python_jobs(monkeypatch):
    import os
    from scripts.build_strict_worker import LAUNCH
    calls = []
    monkeypatch.setattr(os, 'execv', lambda _, args: calls.append(args))
    params = {'BLENDER': '/test/blender', 'GUARD': '/test/guard.py'}
    args = ['blender', '-b', '-t', '16', '-P', 'daemon.py', '--', '--port', '2424']
    monkeypatch.setattr(sys, 'argv', args)
    monkeypatch.delenv('AR_CYCLES_STRICT_SYNC', raising=False)
    exec(LAUNCH, params.copy())
    assert calls[0][1:] == args[1:]
    monkeypatch.setenv('AR_CYCLES_STRICT_SYNC', '1')
    exec(LAUNCH, params.copy())
    assert calls[1][4:8] == ['--python-exit-code', '1', '-P', '/test/guard.py']
    assert calls[1][8:] == args[4:]
    monkeypatch.setattr(sys, 'argv', ['blender', '-P', 'daemon.py'])
    with pytest.raises(SystemExit):
        exec(LAUNCH, params.copy())


def test_strict_bvh_transition_does_not_retain_first_render(tmp_path, monkeypatch):
    import os
    from agentrender import AgentRenderClient
    from agentrender.nvidia_bridge import NvidiaNativeAccelerator
    blender = os.environ.get("AR_BLENDER_BIN")
    if not blender or not NvidiaNativeAccelerator().available:
        pytest.skip("Requires Blender and CUDA")
    scene = tmp_path / "transition.blend"
    subprocess.run([blender, "-b", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1",
                    "--python-expr", "import bpy; bpy.context.scene.cycles.debug_bvh_type = 'DYNAMIC_BVH'; "
                    f"bpy.ops.wm.save_as_mainfile(filepath={str(scene)!r})"],
                   check=True, capture_output=True, timeout=60)
    monkeypatch.delenv("AR_OPTIX_STABLE_BVH", raising=False)
    monkeypatch.setenv("AR_NATIVE_BACKEND", "nvidia")
    cli, proc = AgentRenderClient.connect_or_spawn(str(scene), port=19948, out_dir=str(tmp_path),
                                                  auto_compact=False, startup_timeout=120)
    assert proc is not None
    try:
        for tier, persistent in (("strict", False), ("strict", True), ("balanced", True), ("strict", False)):
            frame = cli.render_nvidia(tier, w=128, h=72, samples=4)
            assert frame["ok"], frame
            assert frame["telemetry"]["use_persistent_data"] is persistent
    finally:
        cli.shutdown()
        proc.wait(timeout=30)


def test_static_clock_does_not_count_as_regular_ue_render():
    from benchmark_suite.release_gate import ue_samples
    with pytest.raises(ValueError, match="Fixed-time"):
        list(ue_samples([{"pin_static": True}]))
