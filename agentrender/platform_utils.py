"""
Cross-Platform Binary & GPU Backend Discovery (macOS / Linux / Windows)
=======================================================================
Eliminates all hardcoded `/Applications/Blender.app` and `/Users/Shared/Epic Games`
paths across `client.py`, `cli.py`, and benchmark scripts.
"""
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Optional


def build_home():
    default = Path(os.environ.get("XDG_DATA_HOME") or Path.home()/".local/share")/"agentrender"
    return Path(os.environ.get("AR_BUILD_HOME") or default).expanduser().resolve()


def selected(target):
    """Explicit command and environment overrides always have priority."""
    if sys.platform != "linux" or os.environ.get("AR_OFFICIAL_ONLY") == "1":
        return None
    try:
        folder = build_home()/target
        active = json.loads((folder/"active.json").read_text())
        path = Path(active["artifact"]).resolve()
        if folder in path.parents and path.is_file() and (target == "cuda" or os.access(path, os.X_OK)):
            return str(path)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        pass
    return None


def cuda_library():
    return (os.environ.get("AR_CUDA_LIB") or selected("cuda")
            or str(Path(__file__).parent/"native/libagentrender_cuda.so"))


def resolve_blender_bin(explicit: Optional[str] = None) -> str:
    if explicit:
        return explicit
    env_bin = os.environ.get("AR_BLENDER_BIN") or os.environ.get("AGENTRENDER_BLENDER_BIN") or os.environ.get("BLENDER_BIN")
    if env_bin and os.path.isfile(env_bin):
        return env_bin
    which_bin = selected("blender") or shutil.which("blender")
    if which_bin:
        return which_bin
    if sys.platform == "darwin":
        candidates = [
            "/Applications/Blender.app/Contents/MacOS/Blender",
            os.path.expanduser("~/Applications/Blender.app/Contents/MacOS/Blender"),
        ]
    elif sys.platform == "win32":
        candidates = [
            r"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe",
            r"C:\Program Files\Blender Foundation\Blender 4.4\blender.exe",
            r"C:\Program Files\Blender Foundation\Blender 4.3\blender.exe",
            r"C:\Program Files\Blender Foundation\Blender 4.2\blender.exe",
        ]
    else:
        candidates = ["/usr/bin/blender", "/usr/local/bin/blender", "/snap/bin/blender"]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return candidates[0]


def resolve_ue_bin(explicit: Optional[str] = None) -> str:
    if explicit:
        return explicit
    env_bin = os.environ.get("AR_UE_EDITOR_BIN") or os.environ.get("AGENTRENDER_UE_BIN") or os.environ.get("UE_EDITOR_BIN")
    if env_bin and os.path.isfile(env_bin):
        return env_bin
    chosen = selected("ue")
    if chosen:
        return chosen
    if sys.platform == "darwin":
        candidates = [
            f"/Users/Shared/Epic Games/UE_5.{v}/Engine/Binaries/Mac/UnrealEditor.app/Contents/MacOS/UnrealEditor"
            for v in (9, 8, 7, 6, 5, 4, 3)
        ]
    elif sys.platform == "win32":
        candidates = [
            rf"C:\Program Files\Epic Games\UE_5.{v}\Engine\Binaries\Win64\UnrealEditor.exe"
            for v in (9, 8, 7, 6, 5, 4, 3)
        ]
    else:
        candidates = [
            f"/opt/UnrealEngine/UE_5.{v}/Engine/Binaries/Linux/UnrealEditor"
            for v in (9, 8, 7, 6, 5, 4, 3)
        ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return candidates[0]
