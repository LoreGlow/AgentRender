"""Read-only local capability inventory for an agent before it launches an editor."""
import json
import os
from pathlib import Path
import platform
import shutil

from . import __version__
from .platform_utils import cuda_library, resolve_blender_bin, resolve_ue_bin

CHECKS = ("blender", "ue", "nvcc", "cxx", "cuda_library", "cuda")


def inventory(probe_cuda=False, required=()):
    def executable(path):
        resolved = shutil.which(str(path))
        return {"ok": resolved is not None, "path": resolved}

    cuda = Path(cuda_library()).resolve()
    home = Path(os.environ.get("CUDA_HOME") or "/usr/local/cuda")
    checks = {
        "blender": executable(resolve_blender_bin()),
        "ue": executable(resolve_ue_bin()),
        "nvcc": executable(home/"bin/nvcc"),
        "cxx": executable("g++"),
        "cuda_library": {"ok": cuda.is_file(), "path": str(cuda)},
        "cuda": {"ok": None, "state": "unprobed"},
    }
    if probe_cuda or "cuda" in required:
        try:
            from .nvidia_bridge import NvidiaNativeAccelerator
            backend = NvidiaNativeAccelerator()
            checks["cuda"] = {"ok": backend.available, "error": backend.unavailable_reason or None}
        except (AttributeError, ImportError, OSError, RuntimeError) as exc:
            checks["cuda"] = {"ok": False, "error": str(exc)}
    missing = sorted(key for key in set(required) if checks[key]["ok"] is not True)
    return dict(schema=1, sdk=__version__, system=platform.system(), machine=platform.machine(),
                python=platform.python_version(), ok=not missing, missing=missing, checks=checks)


def command(args):
    report = inventory(args.probe_cuda, args.require)
    print(json.dumps(report, sort_keys=True))
    if not report["ok"]:
        raise SystemExit(1)


def register(sub):
    parser = sub.add_parser("doctor", help="Inspect local editors and native tools as JSON")
    parser.add_argument("--probe-cuda", action="store_true", help="Load the trusted local library and initialize CUDA")
    parser.add_argument("--require", choices=CHECKS, nargs="+", default=(),
                        help="Exit 1 if a listed check fails. cuda implies --probe-cuda")
    parser.set_defaults(func=command)
