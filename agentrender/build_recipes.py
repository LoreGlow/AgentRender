"""Linux build recipes. No shell fragments or arbitrary commands in the manifest."""
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from . import __version__

TARGETS = ("cuda", "blender", "ue", "plugins")
PLUGINS = ("AgentRenderViewport", "AgentRenderUE5")
NATIVE = Path(__file__).resolve().parent / "native"
UE_BUILD = "Engine/Build/BatchFiles/Linux/Build.sh"
UE_BINARY = "Engine/Binaries/Linux/UnrealEditor"
CUDA_SO = "libagentrender_cuda.so"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def existing(path, directory=False):
    path = Path(path).expanduser().resolve()
    require(path.is_dir() if directory else path.is_file(), f"Missing {path}")
    return path


def git(source, *args):
    r = subprocess.run(["git", "-C", str(source), *args], text=True, capture_output=True)
    require(r.returncode == 0, r.stderr.strip() or "Git source checkout required")
    return r.stdout.strip()


def plugin_files(source, name):
    root = source/name
    yield existing(root/(name+".uplugin"))
    existing(root/"Source", True)
    for folder in ("Source", "Config", "Resources", "Shaders"):
        for path in sorted((root/folder).rglob("*")):
            require(not path.is_symlink(), f"Unexpected symlink {path}")
            if path.is_file():
                yield path


def engine_id(engine):
    return read(engine/"Engine/Binaries/Linux/UnrealEditor.modules")["BuildId"]


def local_cuda_archs(nvcc):
    """Keep a PTX fallback and compile native Cycles kernels supported by this toolkit."""
    targets = ["compute_75"]
    def query(*cmd):
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL,
                                       timeout=10).splitlines()
    try:
        devices = query("nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader")
        supported = set(query(nvcc, "--list-gpu-code"))
    except (OSError, subprocess.SubprocessError):
        return targets[0]
    local = {"sm_" + cap.strip().replace(".", "") for cap in devices
             if re.fullmatch(r"[0-9]{1,2}\.[0-9]", cap.strip())}
    return ";".join(targets + sorted(local & supported))


def prepare(target, cfg, home):
    """Resolve and validate inputs before creating any checkout."""
    require(target in TARGETS, "Unknown build target")
    require(sys.platform == "linux" and os.uname().machine == "x86_64", "Linux x86-64 required")
    allowed = {
        "cuda": set(),
        "blender": {"source", "revision", "patches", "optix", "libraries", "strict_sync", "headless"},
        "ue": {"source", "revision", "patches", "vulkan_readback"},
        "plugins": {"engine", "source", "project", "ue_inputs"},
    }
    require(isinstance(cfg, dict) and not set(cfg) - allowed[target], "Unsupported recipe fields")
    data = dict(target=target, sdk=__version__, recipe=digest(__file__), config=cfg)
    tools = ["bash"]
    if target in ("cuda", "blender"):
        toolkit = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")).resolve()
        data["nvcc"] = str(existing(toolkit/"bin/nvcc"))
        data["nvcc_mtime"] = Path(data["nvcc"]).stat().st_mtime_ns
        data["cuda_arch"] = os.environ.get("AR_CUDA_ARCH", "compute_75")
        require(re.fullmatch(r"(sm|compute)_[0-9]+[af]?", data["cuda_arch"]), "Invalid AR_CUDA_ARCH")
        if target == "blender" and "AR_CUDA_ARCH" not in os.environ:
            data["cuda_arch"] = local_cuda_archs(data["nvcc"])
    if target == "cuda":
        enabled = os.environ.get("AR_LIBDEFLATE")
        if enabled is None:
            lib = subprocess.check_output(["g++", "-print-file-name=libdeflate.so.0"], text=True).strip()
            enabled = "1" if Path(lib).is_absolute() and Path(lib).is_file() else "0"
        require(enabled in ("0", "1"), "Expected AR_LIBDEFLATE=0 or 1")
        data["libdeflate"] = enabled
        data["files"] = {n: digest(NATIVE/n) for n in (
            "build_cuda.sh", "agentrender_cuda.cu", "fast_png.h")}
        tools += ["g++"]
    if target in ("blender", "ue"):
        src = existing(cfg["source"], True)
        require(str(src) == cfg["source"], "Use a canonical absolute source path")
        require(src != home and src not in home.parents, "Build home must be outside the source tree")
        if target == "ue":
            require(not (src/"Engine/Build/InstalledBuild.txt").exists(),
                    "UE installed build detected. Use plugins or provide a licensed source checkout.")
        rev = cfg["revision"]
        require(re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", rev), "Pin a complete Git commit")
        require(Path(git(src, "rev-parse", "--show-toplevel")) == src, "Expected repository root")
        require(git(src, "rev-parse", "--verify", rev+"^{commit}") == rev, "Invalid source revision")
        markers = ("CMakeLists.txt", "intern/cycles/CMakeLists.txt") if target == "blender" else (
            "Setup.sh", "GenerateProjectFiles.sh", UE_BUILD)
        for f in markers:
            git(src, "cat-file", "-e", rev+":"+f)
        if target == "ue" and "vulkan_readback" in cfg:
            from . import vulkan_build
            require(isinstance(cfg["vulkan_readback"], bool), "Expected boolean vulkan_readback")
            if cfg["vulkan_readback"]:
                require(git(src, "rev-parse", rev+":"+vulkan_build.UNIT) == vulkan_build.BLOB,
                        "Vulkan readback requires the UE 5.9.0 release source")
                data["vulkan_generator"] = digest(vulkan_build.__file__)
        for patch in cfg["patches"]:
            require(Path(patch["path"]).is_absolute(), "Expected absolute patch path")
            require(digest(existing(patch["path"])) == patch["sha256"], "Patch checksum mismatch")
        tools.append("git")
        if target == "blender":
            tools += ["cmake", "ninja", "g++"]
            if cfg.get("strict_sync"):
                require(git(src, "rev-parse", rev+":"+SYNC_PATH) == SYNC_BLOB,
                        "Unrecognized Cycles session.cpp. Use a reviewed patch for this version.")
            data["optix_header"] = digest(existing(Path(cfg["optix"])/"include/optix.h"))
            if cfg.get("libraries"):
                existing(cfg["libraries"], True)
            else:
                tools.append("git-lfs")
    if target == "plugins":
        if cfg["engine"] == "@ue":
            selected = read(home/"ue/active.json")
            require(selected.get("inputs") == cfg["ue_inputs"], "Activate the configured UE build first")
            engine = existing(selected["artifact"]).parents[3]
            data["config"] = dict(cfg, engine=str(engine))
        else:
            engine = existing(cfg["engine"], True)
        existing(engine/UE_BUILD)
        existing(engine/UE_BINARY)
        data["build_id"] = engine_id(engine)
        require(data["build_id"], "Missing UE BuildId")
        source = existing(cfg["source"], True)
        data["files"] = {str(p.relative_to(source)): digest(p) for name in PLUGINS
                         for p in plugin_files(source, name)}
        if cfg.get("project"):
            project = existing(cfg["project"])
            require(project.suffix == ".uproject", "Expected a .uproject file")
            disabled = {v["Name"] for v in read(project).get("Plugins", []) if v.get("Enabled") is False}
            require(not disabled.intersection(PLUGINS), "Project explicitly disables an AgentRender plugin")
    missing = [tool for tool in tools if not shutil.which(tool)]
    require(not missing, "Missing tools: "+", ".join(missing))
    return data


def checkout(data, root, run):
    cfg = data["config"]
    src = root/"source"
    # Local clones have an independent index, config, hooks and working tree.
    run("clone", ["git", "clone", "--no-checkout", "--local", "--", cfg["source"], src])
    # Do not let a global LFS filter fetch test assets or try an unsupported local remote.
    opts = (["-c", "filter.lfs.process=", "-c", "filter.lfs.smudge=",
             "-c", "filter.lfs.required=false"] if data.get("target") == "blender" else [])
    run("checkout", ["git", "-C", src, *opts, "checkout", "--detach", cfg["revision"]])
    if data.get("target") == "ue" and cfg.get("vulkan_readback"):
        from . import vulkan_build
        require(data["vulkan_generator"] == digest(vulkan_build.__file__), "Vulkan generator changed")
        patch = root/"vulkan-readback.patch"
        patch.write_text(vulkan_build.vulkan_patch(src))
        run("check_vulkan", ["git", "-C", src, "apply", "--index", "--check", patch])
        run("patch_vulkan", ["git", "-C", src, "apply", "--index", patch])
    for i, item in enumerate(cfg["patches"]):
        patch = root/f"change-{i}.patch"
        shutil.copyfile(item["path"], patch)
        require(digest(patch) == item["sha256"], "Patch changed during build")
        run("check_patch", ["git", "-C", src, "apply", "--index", "--check", patch])
        run("patch", ["git", "-C", src, "apply", "--index", patch])
    run("diff_check", ["git", "-C", src, "diff", "--cached", "--check"])
    return src


# The local Git blob identifies the exact upstream source used for this change.
SYNC_PATH = "intern/cycles/blender/session.cpp"
SYNC_BLOB = "577b72f236939776b4de62da04ca8b656ed52d57"


def sync_patch(s):
    """Generate an opt-in TBB scope from a user's local Blender source."""
    path = SYNC_PATH
    t = s.replace('#include "util/time.h"', '#include "util/time.h"\n#include "util/tbb.h"')
    i = t.index('DeviceTypeMask BlenderSession::device_override')
    t = t[:i] + """/* Limit TBB during an explicitly requested reproducible background render.
 * Release the limit before the compositor and output writers run. */
static unique_ptr<tbb::global_control> stable_sync_scope(const bool background)
{
  const char *mode = std::getenv("AR_CYCLES_STRICT_SYNC");
  if (background && mode && mode[0] == '1' && mode[1] == 0) {
    return make_unique<tbb::global_control>(tbb::global_control::max_allowed_parallelism, 1);
  }
  return nullptr;
}

""" + t[i:]
    for name in ('render', 'create_session', 'reset_session', 'synchronize'):
        start = t.index('void BlenderSession::' + name + '(')
        i = t.index('{\n', start) + 2
        t = t[:i] + '  const auto sync_scope = stable_sync_scope(background);\n' + t[i:]
    return "".join(difflib.unified_diff(s.splitlines(True), t.splitlines(True),
                                        fromfile="a/"+path, tofile="b/"+path))


def materialize_assets(src, original):
    """Resolve upstream LFS pointers from the operator's checkout with verified content."""
    marker = b"version https://git-lfs.github.com/spec/v1"
    result = subprocess.run(["git", "-C", str(src), "grep", "--cached", "-Ilz", "-F",
                             marker.decode(), "--", ".", ":(exclude)tests/**"],
                            capture_output=True)
    require(result.returncode in (0, 1), result.stderr.decode(errors="replace"))
    for raw in result.stdout.split(b"\0"):
        if not raw:
            continue
        name = Path(os.fsdecode(raw))
        target = src/name
        require(not target.is_symlink() and src in target.resolve().parents, "Invalid asset path")
        if target.stat().st_size > 1024:
            continue
        data = target.read_bytes()
        if not data.startswith(marker+b"\n"):
            continue
        fields = dict(line.split(b" ", 1) for line in data.splitlines())
        oid = fields.get(b"oid", b"").decode()
        require(re.fullmatch("sha256:[a-f0-9]{64}", oid), "Invalid asset checksum")
        blob = original/name
        if not blob.is_file() or blob.stat().st_size != int(fields[b"size"]):
            blob = original/".git"/"lfs"/"objects"/oid[7:9]/oid[9:11]/oid[7:]
        require(blob.is_file() and blob.stat().st_size == int(fields[b"size"]),
                f"Missing {name}. Run git lfs pull -X 'tests/**' in the Blender source checkout.")
        shutil.copyfile(blob, target)
        require(digest(target) == oid[7:], f"Wrong asset revision: {name}")


def build_blender(data, root, run, jobs):
    src = checkout(data, root, run)
    cfg = data["config"]
    materialize_assets(src, Path(cfg["source"]))
    if cfg.get("strict_sync"):
        require(git(src, "hash-object", SYNC_PATH) == SYNC_BLOB,
                "A prior patch changed session.cpp. Review the combined changes.")
        patch = root/"cycles-sync.patch"
        patch.write_text(sync_patch((src/SYNC_PATH).read_text()))
        run("check_sync", ["git", "-C", src, "apply", "--check", "--index", patch])
        run("apply_sync", ["git", "-C", src, "apply", "--index", patch])
        run("check_diff", ["git", "-C", src, "diff", "--cached", "--check"])
    build = root/"build"
    flags = []
    if cfg.get("headless"):
        flags = ["-DWITH_HEADLESS=ON", "-DWITH_GHOST_WAYLAND=OFF", "-DWITH_GHOST_X11=OFF",
                 "-DWITH_OPENAL=OFF", "-DWITH_JACK=OFF", "-DWITH_PULSEAUDIO=OFF",
                 "-DWITH_SDL=OFF", "-DWITH_XR_OPENXR=OFF", "-DWITH_INPUT_NDOF=OFF",
                 "-DWITH_VULKAN_BACKEND=OFF", "-DWITH_CYCLES_OSL=ON",
                 "-DWITH_CYCLES_PATH_GUIDING=ON", "-DWITH_OPENIMAGEDENOISE=ON",
                 "-DWITH_CYCLES_EMBREE=ON", "-DWITH_OPENVDB=ON", "-DWITH_PYTHON_INSTALL_NUMPY=ON"]
    libs = cfg.get("libraries")
    if not libs:
        run("libraries", ["git", "-C", src, "submodule", "update", "--init", "--checkout",
                          "--", "lib/linux_x64"])
        libs = src/"lib/linux_x64"
        run("lfs", ["git", "-C", libs, "lfs", "pull"])
    run("configure", ["cmake", "-S", src, "-B", build, "-G", "Ninja", *flags,
                      "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_INSTALL_PREFIX={root/'install'}",
                      "-DWITH_INSTALL_PORTABLE=ON", "-DWITH_CYCLES=ON", "-DWITH_CYCLES_DEVICE_CUDA=ON",
                      f"-DCYCLES_CUDA_BINARIES_ARCH={data['cuda_arch']}",
                      "-DWITH_CYCLES_DEVICE_OPTIX=ON", "-DWITH_CYCLES_CUDA_BINARIES=ON",
                      "-DWITH_LIBS_PRECOMPILED=ON", f"-DLIBDIR={libs}",
                      f"-DOPTIX_ROOT_DIR={cfg['optix']}", f"-DCUDA_NVCC_EXECUTABLE={data['nvcc']}"])
    run("compile", ["cmake", "--build", build, "--target", "install", "--parallel", jobs])
    exe = existing(root/"install/blender")
    probe = """import bpy, os
p = bpy.context.preferences.addons['cycles'].preferences
p.compute_device_type = 'OPTIX'
p.refresh_devices()
if not any(d.type == 'OPTIX' for d in p.devices):
    raise RuntimeError('No OptiX device')
for device in p.devices:
    device.use = device.type == 'OPTIX'
s = bpy.context.scene
s.render.engine = 'CYCLES'
s.cycles.device = 'GPU'
s.cycles.samples = 1
s.render.resolution_x = s.render.resolution_y = 64
s.render.filepath = os.path.abspath('probe.png')
if 'FINISHED' not in bpy.ops.render.render(write_still=True):
    raise RuntimeError('OptiX smoke render failed')
"""
    run("verify", [exe, "-b", "--factory-startup", "--disable-autoexec",
                   "--python-exit-code", "1", "--python-expr", probe])
    require((root/"probe.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), "Missing smoke image")
    return exe


def build_ue(data, root, run, jobs):
    src = checkout(data, root, run)
    run("dependencies", ["bash", "Setup.sh"], src)
    run("configure", ["bash", "GenerateProjectFiles.sh"], src)
    run("compile", ["bash", src/UE_BUILD, "UnrealEditor", "Linux", "Development",
                    "-buildubt", "-buildscw", f"-MaxParallelActions={jobs}"], src)
    exe = existing(src/UE_BINARY)
    require(engine_id(src), "Missing editor BuildId")
    project = root/"verify"/"Smoke.uproject"
    project.parent.mkdir()
    project.write_text('{"FileVersion":3}')
    run("verify", [exe, project, "-unattended", "-NullRHI", "-nosplash", "-nosound",
                   "-NoLiveCoding", "-NoP4", "-ExecCmds=QUIT_EDITOR", "-Seconds=5",
                   f"-abslog={root/'smoke.log'}"], src)
    return exe


def build_plugins(data, root, run, jobs):
    cfg = data["config"]
    engine, source = Path(cfg["engine"]), Path(cfg["source"])
    project = root/"Host.uproject"
    project.write_text(json.dumps({"FileVersion": 3, "Plugins": [
        {"Name": n, "Enabled": True} for n in PLUGINS]}))
    for file, expected in data["files"].items():
        dst = root/"Plugins"/file
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source/file, dst)
        require(digest(dst) == expected, "Plugin source changed")
    # Build the host target once. Module-only builds may omit the .modules manifest.
    run("compile_plugins", ["bash", engine/UE_BUILD, "UnrealEditor", "Linux", "Development",
                            f"-Project={project}", "-NoHotReload", "-NoEngineChanges",
                            f"-MaxParallelActions={jobs}", f"-Log={root/'plugins.log'}"], engine)
    for name in PLUGINS:
        plugin = root/"Plugins"/name
        binaries = plugin/"Binaries/Linux"
        modules = read(binaries/"UnrealEditor.modules")
        require(modules["BuildId"] == data["build_id"], "UE module BuildId mismatch")
        so = existing(binaries/modules["Modules"][name])
        require(so.parent == binaries and so.stat().st_size > 0, "Invalid UE module")
        with so.open("rb") as module:
            require(module.read(4) == b"\x7fELF", "Expected a Linux UE module")
        dest = root/"install"/name
        shutil.copytree(plugin, dest, ignore=shutil.ignore_patterns("Intermediate", "Saved", "*.debug", "*.sym"))
        descriptor = dest/(name+".uplugin")
        descriptor.write_text(json.dumps(dict(read(descriptor), EnabledByDefault=True), indent=2))
    return root/"install"


def build_cuda(data, root, run, jobs):
    for name, expected in data["files"].items():
        shutil.copyfile(NATIVE/name, root/name)
        require(digest(root/name) == expected, "CUDA sources changed")
    run("compile", ["env", "AR_LIBDEFLATE="+data["libdeflate"], "bash", root/"build_cuda.sh"])
    so = existing(root/CUDA_SO)
    run("verify", [sys.executable, "-c",
                   "import ctypes,sys; lib=ctypes.CDLL(sys.argv[1]); sys.exit(lib.ar_cuda_init())", so])
    return so


RECIPES = {"blender": build_blender, "ue": build_ue, "cuda": build_cuda, "plugins": build_plugins}
