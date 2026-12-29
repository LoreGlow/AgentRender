"""Local build controller. Only the operator supplies file paths and pinned inputs."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from .build_recipes import (
    PLUGINS, RECIPES, TARGETS, digest, existing, git, prepare, read, require,
)
from .platform_utils import build_home, resolve_blender_bin, resolve_ue_bin

ACTIONS = ("plan", "run", "start", "status", "activate", "rollback")


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    os.replace(f.name, path)


def configure(args):
    require(args.blender_source or not (args.cycles_strict_sync or args.blender_headless),
            "Cycles build options need --blender-source")
    require(args.ue_source or not getattr(args, "ue_vulkan_readback", False),
            "--ue-vulkan-readback needs --ue-source")
    targets = {"cuda": {}}
    for target in ("blender", "ue"):
        src = getattr(args, target+"_source")
        patches = getattr(args, target+"_patch")
        require(src or not patches, f"--{target}-patch needs --{target}-source")
        if not src:
            continue
        src = existing(src, True)
        if target == "ue":
            require(not (src/"Engine/Build/InstalledBuild.txt").exists(),
                    "UE installed build detected. Use --ue-root for plugins, or supply a licensed source checkout.")
        cfg = dict(source=str(src), revision=git(src, "rev-parse", "HEAD"), patches=[
            {"path": str(existing(p)), "sha256": digest(existing(p))} for p in patches])
        if target == "blender":
            require(args.optix_root, "Specify --optix-root for a Blender build")
            cfg["optix"] = str(existing(args.optix_root, True))
            if args.cycles_strict_sync:
                cfg["strict_sync"] = True
            if args.blender_headless:
                cfg["headless"] = True
            if args.libraries:
                cfg["libraries"] = str(existing(args.libraries, True))
        if target == "ue" and getattr(args, "ue_vulkan_readback", False):
            cfg["vulkan_readback"] = True
        targets[target] = cfg
    if args.ue_root or args.project or args.plugin_source:
        plugins = args.plugin_source or Path(__file__).resolve().parents[1]/"ue5_plugin"
        targets["plugins"] = dict(source=str(existing(plugins, True)))
        if args.ue_source:
            require(not args.ue_root, "Use a separate config for plugins targeting a different UE installation")
            targets["plugins"].update(engine="@ue", ue_inputs=fingerprint(targets["ue"]))
        else:
            root = args.ue_root or existing(resolve_ue_bin()).parents[3]
            targets["plugins"]["engine"] = str(existing(root, True))
        if args.project:
            targets["plugins"]["project"] = str(existing(args.project))
    path = Path(args.output).resolve()
    with path.open("x") as f:
        json.dump({"version": 1, "targets": targets}, f, indent=2)
    return {"ok": True, "config": str(path), "targets": list(targets)}


def config(path):
    if not path:
        return {"cuda": {}}
    data = read(path)
    require(isinstance(data, dict) and data.get("version") == 1 and isinstance(data.get("targets"), dict),
            "Expected version 1 and a targets object")
    targets = data["targets"]
    require(bool(targets) and not set(targets)-set(TARGETS)
            and all(isinstance(cfg, dict) for cfg in targets.values()), "Invalid targets")
    if targets.get("plugins", {}).get("engine") == "@ue":
        require("ue" in targets and targets["plugins"].get("ue_inputs") == fingerprint(targets["ue"]),
                "UE inputs changed. Regenerate the pinned config.")
    return targets


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def identity(path):
    if path.is_file():
        return digest(path)
    files = {str(p.relative_to(path)): digest(p) for p in sorted(path.rglob("*")) if p.is_file()}
    require(files, "Missing build artifacts")
    return fingerprint(files)


def switch_plugins(old, new):
    """Only create or replace symlinks owned by this installation."""
    project = (new or old).get("project")
    require(project, "Supply --project to install plugins, or copy the staged plugins manually")
    if old and new:
        require(old["project"] == project, "Roll back the previous project's links first")
    folder = existing(project).parent/"Plugins"
    folder.mkdir(exist_ok=True)
    require(not folder.is_symlink(), "Refusing to change a linked Plugins directory")
    links = [folder/name for name in PLUGINS]
    for link in links:
        if old:
            require(link.is_symlink() and os.readlink(link) == str(Path(old["artifact"])/link.name),
                    f"Plugin was changed outside AgentRender: {link}")
        else:
            require(not os.path.lexists(link), f"Refusing to overwrite {link}")
    changed = []
    try:
        for link in links:
            if old:
                link.unlink()
            changed.append(link)
            if new:
                link.symlink_to(Path(new["artifact"])/link.name, target_is_directory=True)
    except Exception:
        for link in changed:
            if link.is_symlink() and new and os.readlink(link) == str(Path(new["artifact"])/link.name):
                link.unlink()
            if old and not os.path.lexists(link):
                link.symlink_to(Path(old["artifact"])/link.name, target_is_directory=True)
        raise


def execute(job, status):
    root = Path(job["directory"])
    req = read(root/"request.json")
    require(fingerprint(req) == job["key"], "Build request changed")
    job.update(pid=os.getpid(), state="running")
    with (root/"build.log").open("a") as log:
        def run(stage, command, cwd=None):
            job.update(stage=stage, updated=time.time())
            write(status, job)
            print(stage, json.dumps(list(map(str, command))), file=log, flush=True)
            subprocess.run(list(map(str, command)), cwd=cwd or root, stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT, check=True,
                           timeout=(900 if req["target"] == "blender" else 300) if stage == "verify" else None)
        try:
            output = RECIPES[req["target"]](req, root, run, job["jobs"])
            result = dict(artifact=str(output), sha256=identity(output), key=job["key"])
            if req["target"] in ("blender", "ue"):
                result["revision"] = req["config"]["revision"]
                result["inputs"] = fingerprint(req["config"])
            if req["target"] == "plugins":
                result["project"] = req["config"].get("project")
                result["build_id"] = req["build_id"]
            write(root/"verified.json", result)
            job.update(result, state="ready", stage="verified")
        except Exception as exc:
            job.update(state="failed", error=str(exc))
            print(str(exc), file=log)
        job.update(updated=time.time())
        write(status, job)
    return dict(job, ok=job["state"] == "ready")


def build(action, target, manifest=None, jobs=4):
    require(action in ACTIONS and target in TARGETS, "Invalid build request")
    require(type(jobs) is int and 1 <= jobs <= 256, "Invalid job count")
    targets = config(manifest)
    require(target in targets, f"{target} not configured")
    home = build_home()
    directory = home/target
    status, selection = directory/"status.json", directory/"active.json"
    cfg = targets[target]
    if action == "plan":
        data = prepare(target, cfg, home)
        volume = next(p for p in (directory, *directory.parents) if p.exists())
        return dict(ok=True, target=target, key=fingerprint(data), inputs=data,
                    free_bytes=shutil.disk_usage(volume).free, workspace=str(directory))
    if action == "status" and not directory.exists():
        return dict(ok=True, state="idle", target=target, busy=False, active=None)
    import fcntl
    directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    with (directory/"lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            busy = False
        except BlockingIOError:
            busy = True
        state = read(status) if status.exists() else {"target": target, "state": "idle"}
        active = read(selection) if selection.exists() else None
        if action == "status":
            if state["state"] == "failed" and state.get("directory"):
                log = Path(state["directory"])/"build.log"
                if log.parent.parent == directory and log.is_file():
                    with log.open("rb") as stream:
                        stream.seek(max(0, log.stat().st_size - 4096))
                        state["log_tail"] = stream.read(4096).decode(errors="replace")
            if not busy and state["state"] in ("running", "queued"):
                state.update(state="interrupted", error="Worker exited without completing")
            return dict(state, active=active, busy=busy, ok=state["state"] not in ("failed", "interrupted"))
        require(not busy, f"{target} is busy")
        if action == "rollback":
            if active:
                if target == "plugins":
                    require(active.get("project") == cfg.get("project"), "Different project selected")
                    switch_plugins(active, None)
                selection.unlink()
            return dict(ok=True, target=target, state="default")
        data = prepare(target, cfg, home)
        key = fingerprint(data)
        ready = (state["state"] == "ready" and state.get("key") == key
                 and (Path(state["directory"])/"verified.json").is_file())
        if ready:
            root = Path(state["directory"])
            saved = read(root/"verified.json")
            path = Path(saved["artifact"]).resolve()
            ready = (saved["key"] == key and root.parent == directory and root in path.parents
                     and path.exists() and identity(path) == saved["sha256"])
        if action == "activate":
            require(ready, "Run and verify this pinned build before activation")
            if target == "plugins":
                if active == saved and saved.get("project"):
                    folder = Path(saved["project"]).parent/"Plugins"
                    if all((folder/n).is_symlink() and os.readlink(folder/n) == str(path/n) for n in PLUGINS):
                        return dict(saved, ok=True, target=target, state="active", reused=True)
                switch_plugins(active, saved)
            try:
                write(selection, saved)
            except OSError:
                if target == "plugins":
                    switch_plugins(saved, active)
                raise
            return dict(saved, ok=True, target=target, state="active")
        if ready:
            return dict(state, ok=True, reused=True)
        root = Path(tempfile.mkdtemp(prefix="build-", dir=directory))
        write(root/"request.json", data)
        job = dict(target=target, key=key, directory=str(root), log=str(root/"build.log"),
                   state="queued", jobs=jobs, updated=time.time())
        write(status, job)
        if action == "run":
            return execute(job, status)
        # Inherit the lock so even a client disconnect cannot race a second build.
        with (root/"build.log").open("a") as log:
            worker = subprocess.Popen([sys.executable, "-m", "agentrender.build_pipeline", str(status)],
                                      pass_fds=(lock.fileno(),), stdin=subprocess.DEVNULL,
                                      stdout=log, stderr=log, start_new_session=True)
        return dict(job, pid=worker.pid, ok=True)


def setup(args):
    targets = config(args.config)
    if args.mode == "extreme":
        require(any(t in targets for t in ("blender", "ue")), "Configure an engine source checkout first")
    report = {"ok": True, "mode": args.mode, "engines": {}, "targets": {}}
    for name, exe in (("blender", resolve_blender_bin()), ("ue", resolve_ue_bin())):
        if os.path.isfile(exe):
            report["engines"][name] = exe
    if shutil.which("nvidia-smi"):
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=15)
        report["nvidia"] = gpu.stdout.strip().splitlines() if gpu.returncode == 0 else []
    if targets.get("plugins", {}).get("engine") not in (None, "@ue"):
        report["engines"]["ue"] = str(Path(targets["plugins"]["engine"])/"Engine/Binaries/Linux/UnrealEditor")
    for target in TARGETS:
        if target not in targets or (args.mode == "standard" and target in ("blender", "ue")):
            continue
        if target == "plugins" and targets[target].get("engine") == "@ue":
            if args.check or args.mode == "standard" or not report["targets"].get("ue", {}).get("ok"):
                report["targets"][target] = {"state": "deferred", "requires": "ue"}
                continue
        try:
            result = build("plan" if args.check else "run", target, args.config, args.jobs)
            if not args.check and result["ok"] and (target != "plugins" or targets[target].get("project")):
                result = build("activate", target, args.config)
        except Exception as exc:
            result = {"ok": False, "error": str(exc)}
        report["targets"][target] = result
        report["ok"] &= result["ok"]
    require(any(v.get("state") != "deferred" for v in report["targets"].values()),
            "No configured targets in this mode")
    return report


def command(args):
    try:
        if args.command == "configure":
            result = configure(args)
        elif args.command == "setup":
            result = setup(args)
        else:
            result = build(args.action, args.target, args.config, args.jobs)
    except Exception as exc:
        result = {"ok": False, "error": str(exc)}
    print(json.dumps(result))
    if not result["ok"]:
        raise SystemExit(1)


def register(sub):
    c = sub.add_parser("configure", help="Pin trusted local source inputs")
    c.add_argument("--output", required=True)
    c.add_argument("--blender-headless", action="store_true", help="Linux background OptiX worker without a GUI")
    c.add_argument("--ue-vulkan-readback", action="store_true",
                   help="Build opt-in Linux Vulkan surface readback for UE 5.9.0")
    c.add_argument("--cycles-strict-sync", action="store_true", help="Build scoped TBB synchronization for Blender 4.5.3")
    for target in ("ue", "blender"):
        c.add_argument("--"+target+"-source")
        c.add_argument("--"+target+"-patch", action="append", default=[])
    for field in ("optix-root", "libraries", "ue-root", "plugin-source", "project"):
        c.add_argument("--"+field)
    c.set_defaults(func=command)
    b = sub.add_parser("build", help="Manage a local build using JSON responses")
    b.add_argument("action", choices=ACTIONS)
    b.add_argument("target", choices=TARGETS)
    s = sub.add_parser("setup", help="Build and select local acceleration components")
    s.add_argument("--auto", action="store_true", required=True)
    s.add_argument("--check", action="store_true", help="Inspect dependencies without building")
    s.add_argument("--mode", choices=("standard", "extreme"), default="standard")
    for parser in (s, b):
        parser.add_argument("--config")
        parser.add_argument("--jobs", type=int, default=4)
        parser.set_defaults(func=command)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    sys.exit(0 if execute(read(path), path)["ok"] else 1)
