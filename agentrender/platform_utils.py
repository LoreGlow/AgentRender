"""
Cross-Platform Binary & GPU Backend Discovery (macOS / Linux / Windows)
=======================================================================
Eliminates all hardcoded `/Applications/Blender.app` and `/Users/Shared/Epic Games`
paths across `client.py`, `cli.py`, and benchmark scripts.
"""
import os
import shutil
import sys
from typing import Optional


def resolve_blender_bin(explicit: Optional[str] = None) -> str:
    if explicit:
        return explicit
    env_bin = os.environ.get("AR_BLENDER_BIN") or os.environ.get("AGENTRENDER_BLENDER_BIN") or os.environ.get("BLENDER_BIN")
    if env_bin and os.path.isfile(env_bin):
        return env_bin
    which_bin = shutil.which("blender")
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
