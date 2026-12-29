"""Exercise the control plane without downloading or redistributing either engine."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from agentrender import build_pipeline as pipeline
from agentrender.build_recipes import PLUGINS, UE_BUILD, digest, git, read
from agentrender.mcp_server import TOOLS, handle_mcp_line
from agentrender.platform_utils import build_home, resolve_ue_bin, resolve_blender_bin

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux builds")


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.setenv("AR_BUILD_HOME", str(tmp_path/"builds"))
    for key in ("AR_BLENDER_BIN", "BLENDER_BIN", "AGENTRENDER_BLENDER_BIN",
                "AR_UE_EDITOR_BIN", "AGENTRENDER_UE_BIN", "UE_EDITOR_BIN", "AR_OFFICIAL_ONLY"):
        monkeypatch.delenv(key, raising=False)
    return tmp_path


def put(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def checkout(tmp):
    repo = tmp/"upstream repo"
    put(repo/"Setup.sh", "set -eu\ntest -f source.cpp\n")
    put(repo/"GenerateProjectFiles.sh", "test -f source.cpp\n")
    # Actual native compilation and smoke invocation on a tiny stand-in repository.
    put(repo/UE_BUILD, """set -eu
test "$1" = UnrealEditor
test "$2" = Linux
mkdir -p Engine/Binaries/Linux
g++ source.cpp -o Engine/Binaries/Linux/UnrealEditor
echo '{"BuildId":"test-id"}' > Engine/Binaries/Linux/UnrealEditor.modules
""")
    put(repo/"source.cpp", "int main(){return 1;}\n")
    git(repo, "init")
    git(repo, "add", ".")
    git(repo, "-c", "user.email=local@example.invalid", "-c", "user.name=local", "commit", "-m", "base")
    put(repo/"source.cpp", "int main(){return 0;}\n")
    patch = put(tmp/"test patch.diff", git(repo, "diff", "HEAD")+"\n")
    cfg = dict(source=str(repo), revision=git(repo, "rev-parse", "HEAD"),
               patches=[{"path": str(patch), "sha256": digest(patch)}])
    manifest = put(tmp/"manifest.json", json.dumps({"version": 1, "targets": {"ue": cfg}}))
    return repo, manifest, patch


def test_pinned_build_keeps_dirty_upstream_and_previous_active(local, monkeypatch):
    repo, manifest, patch = checkout(local)
    before = git(repo, "status", "--porcelain")
    assert pipeline.build("plan", "ue", manifest)["ok"]
    assert not build_home().exists()
    result = pipeline.build("run", "ue", manifest)
    assert result["ok"] and result["state"] == "ready", result
    assert git(repo, "status", "--porcelain") == before
    assert not (repo/"Engine/Binaries").exists()
    assert pipeline.build("run", "ue", manifest)["reused"]
    assert pipeline.build("activate", "ue", manifest)["artifact"] == resolve_ue_bin()
    assert resolve_ue_bin("/explicit") == "/explicit"
    monkeypatch.setenv("AR_OFFICIAL_ONLY", "1")
    assert resolve_ue_bin() != result["artifact"]
    monkeypatch.delenv("AR_OFFICIAL_ONLY")
    patch.write_text("not a patch")
    with pytest.raises(ValueError, match="checksum"):
        pipeline.build("run", "ue", manifest)
    data = read(manifest)
    data["targets"]["ue"]["patches"][0]["sha256"] = digest(patch)
    manifest.write_text(json.dumps(data))
    failed = pipeline.build("run", "ue", manifest)
    assert not failed["ok"] and failed["stage"] == "check_patch"
    assert resolve_ue_bin() == result["artifact"]
    with pytest.raises(ValueError, match="verify"):
        pipeline.build("activate", "ue", manifest)
    pipeline.build("rollback", "ue", manifest)
    assert resolve_ue_bin() != result["artifact"]


def test_installed_engine_refused_for_source(local):
    repo, manifest, _ = checkout(local)
    put(repo/"Engine/Build/InstalledBuild.txt", "")
    with pytest.raises(ValueError, match="installed build"):
        pipeline.build("plan", "ue", manifest)


def test_mcp_build_is_local_opt_in_and_async(local):
    _, manifest, _ = checkout(local)

    def call(method, args=None, enabled=True):
        payload = {"id": 2, "method": method, "params": {"name": "manage_local_build", "arguments": args}}
        return handle_mcp_line(None, json.dumps(payload), manifest if enabled else None)["result"]

    assert call("tools/list", enabled=False)["tools"] == TOOLS
    assert call("tools/list")["tools"][-1]["name"] == "manage_local_build"
    assert not any(t["name"] == "manage_local_build" for t in TOOLS)
    for args in [dict(action="run", target="ue"), dict(action="start", target="ue", command="anything"),
                 dict(action="start", target="cuda"), dict(action="activate", target="../../bad")]:
        assert call("tools/call", args)["isError"]

    def action(kind):
        return json.loads(call("tools/call", dict(action=kind, target="ue"))["content"][0]["text"])

    assert action("start")["state"] == "queued"
    for _ in range(300):
        status = action("status")
        if not status["busy"]:
            break
        time.sleep(.05)
    assert status["state"] == "ready", status
    Path(status["artifact"]).write_bytes(b"tampered")
    assert not action("activate")["ok"]


def test_plugin_link_collisions_and_rollback(local):
    project = put(local/"game/game.uproject", "{}")
    artifact = local/"staged"
    selection = dict(project=str(project), artifact=str(artifact))
    links = project.parent/"Plugins"
    for name in PLUGINS:
        (artifact/name).mkdir(parents=True)
    owned = links/PLUGINS[-1]
    owned.mkdir(parents=True)
    with pytest.raises(ValueError, match="overwrite"):
        pipeline.switch_plugins(None, selection)
    assert not (links/PLUGINS[0]).exists()
    owned.rename(links/"UserCopy")
    pipeline.switch_plugins(None, selection)
    assert all((links/name).resolve() == artifact/name for name in PLUGINS)
    pipeline.switch_plugins(selection, None)
    assert not owned.is_symlink() and (links/"UserCopy").is_dir()
    assert project.read_text() == "{}"


def test_local_blender_recipe_verifies_output(local, monkeypatch):
    from agentrender.build_recipes import build_blender
    repo, manifest, _ = checkout(local)
    cfg = read(manifest)["targets"]["ue"]
    cfg.update(optix="/sdk", libraries="/libs")
    dest = local/"run"
    dest.mkdir()
    seen = []

    def run(stage, command):
        seen.append(stage)
        if stage == "configure":
            assert "-DWITH_CYCLES_DEVICE_OPTIX=ON" in command
            assert "-DLIBDIR=/libs" in command
        elif stage == "compile":
            put(dest/"install/blender", "placeholder")
        elif stage == "verify":
            assert "OPTIX" in command[-1]
            (dest/"probe.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        else:
            subprocess.run(command, check=True, cwd=dest)

    assert build_blender({"config": cfg, "nvcc": "/toolkit/nvcc", "cuda_arch": "compute_75"}, dest, run, 2) == dest/"install/blender"
    assert seen[-3:] == ["configure", "compile", "verify"]
    assert (dest/"source/source.cpp").read_text() == (repo/"source.cpp").read_text()


def test_bad_selection_falls_back(local):
    default = resolve_blender_bin()
    put(build_home()/"blender/active.json", "{malformed")
    assert resolve_blender_bin() == default
    put(build_home()/"blender/active.json", json.dumps({"artifact": "/bin/sh"}))
    assert resolve_blender_bin() == default


def test_installed_ue_cli_reports_plugin_route(local):
    engine = local/"engine"
    put(engine/"Engine/Build/InstalledBuild.txt", "")
    result = subprocess.run([sys.executable, "-m", "agentrender.cli", "configure",
                             "--output", str(local/"input.json"), "--ue-source", str(engine)],
                            text=True, capture_output=True)
    assert result.returncode != 0
    assert "--ue-root" in json.loads(result.stdout)["error"]


def test_configure_cli_pins_patch_and_does_not_overwrite(local):
    repo, _, patch = checkout(local)
    manifest = local/"pinned.json"
    cmd = [sys.executable, "-m", "agentrender.cli", "configure", "--output", str(manifest),
           "--ue-source", str(repo), "--ue-patch", str(patch)]
    assert json.loads(subprocess.check_output(cmd))["ok"]
    inputs = read(manifest)["targets"]["ue"]
    assert inputs["revision"] == git(repo, "rev-parse", "HEAD")
    assert inputs["patches"] == [{"path": str(patch), "sha256": digest(patch)}]
    run = subprocess.run(cmd, capture_output=True)
    assert run.returncode and not json.loads(run.stdout)["ok"]
    harness = json.loads(subprocess.check_output([sys.executable, "-m", "agentrender.cli",
                                                  "harness-config", "--target", "cursor",
                                                  "--build-config", str(manifest)]))
    assert harness["mcpServers"]["agentrender"]["args"][-2:] == ["--build-config", str(manifest)]


def test_ue_plugin_mismatch_blocks_publication(local):
    from agentrender.build_recipes import build_plugins
    root = local/"work"
    root.mkdir()

    def compile_host(stage, cmd, engine):
        bins = root/"Plugins"/PLUGINS[0]/"Binaries/Linux"
        put(bins/"UnrealEditor.modules", '{"BuildId":"wrong"}')

    with pytest.raises(ValueError, match="BuildId"):
        build_plugins({"config": {"engine": str(local), "source": str(local)},
                       "files": {}, "build_id": "expected"}, root, compile_host, 2)
    assert not (root/"install").exists()


def test_build_lock_and_interrupted_status(local):
    import fcntl
    folder = build_home()/"cuda"
    addr = put(folder/"status.json", '{"state":"running"}')
    with (folder/"lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        assert pipeline.build("status", "cuda")["busy"]
        with pytest.raises(ValueError, match="busy"):
            pipeline.build("rollback", "cuda")
    assert pipeline.build("status", "cuda")["state"] == "interrupted"
    assert addr.is_file()


def test_blender_assets_are_pinned_before_compilation(local):
    import hashlib
    from agentrender.build_recipes import materialize_assets
    src, upstream = local/"clone", local/"upstream"
    name = "release/datafiles/startup.blend"
    blob = b"BLENDER-check"
    sha = hashlib.sha256(blob).hexdigest()
    pointer = "version https://git-lfs.github.com/spec/v1\noid sha256:" + sha + "\nsize 13\n"
    put(src/name, pointer)
    put(src/"tests/skipped.blend", pointer)
    git(src, "init")
    git(src, "add", ".")
    put(upstream/name, pointer)
    with pytest.raises(ValueError, match="git lfs pull"):
        materialize_assets(src, upstream)
    (upstream/name).write_bytes(b"X"*len(blob))
    with pytest.raises(ValueError, match="Wrong asset revision"):
        materialize_assets(src, upstream)
    (src/name).write_text(pointer)
    (upstream/name).write_bytes(blob)
    materialize_assets(src, upstream)
    assert (src/name).read_bytes() == blob
    assert (src/"tests/skipped.blend").read_text() == pointer


def test_local_cuda_archs(monkeypatch):
    from agentrender.build_recipes import local_cuda_archs
    def query(cmd, **kwargs):
        if cmd[0] == 'nvidia-smi':
            return '12.0\n8.9\n12.0\n9.0\nN/A\n'
        return 'sm_120\nsm_89\nsm_90a\n'
    monkeypatch.setattr(subprocess, 'check_output', query)
    assert local_cuda_archs('nvcc') == 'compute_75;sm_120;sm_89'
    def missing(*args, **kwargs):
        raise FileNotFoundError
    monkeypatch.setattr(subprocess, 'check_output', missing)
    assert local_cuda_archs('nvcc') == 'compute_75'


def test_vulkan_unrecognized_source_fails_before_build(local):
    from agentrender.vulkan_build import patch_unit, UNIT
    with pytest.raises(ValueError, match="Unsupported Vulkan"):
        patch_unit(b"wrong version")
    repo, manifest, _ = checkout(local)
    put(repo/UNIT, "wrong version")
    git(repo, "add", UNIT)
    git(repo, "-c", "user.email=test@example.org", "-c", "user.name=test", "commit", "-m", "marker")
    spec = read(manifest)
    spec["targets"]["ue"].update(vulkan_readback=True, revision=git(repo, "rev-parse", "HEAD"))
    manifest.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="UE 5.9.0"):
        pipeline.build("plan", "ue", manifest)
    assert not build_home().exists()
