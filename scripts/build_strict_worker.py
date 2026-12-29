"""Create an opt-in strict-only worker around a local Linux Blender 4.5.3 installation."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

SOURCE = r"""
#include <oneapi/tbb/global_control.h>
extern "C" void* begin_sync() noexcept {
    try { return new tbb::global_control(tbb::global_control::max_allowed_parallelism, 1); }
    catch (...) { return nullptr; }
}
extern "C" void end_sync(void* ptr) noexcept {
    delete static_cast<tbb::global_control*>(ptr);
}
"""

GUARD = '''
import bpy, ctypes, _cycles
if not bpy.app.background or bpy.app.version != (4, 5, 3):
    raise RuntimeError("Requires background Blender 4.5.3")
lib = ctypes.CDLL(LIBRARY)
lib.begin_sync.argtypes = []
lib.begin_sync.restype = ctypes.c_void_p
lib.end_sync.argtypes = [ctypes.c_void_p]
lib.end_sync.restype = None
def guarded(fn):
    def run(*args, **kwargs):
        ptr = lib.begin_sync()
        if not ptr:
            raise RuntimeError("Could not apply oneTBB limit")
        try:
            return fn(*args, **kwargs)
        finally:
            lib.end_sync(ptr)
    return run
for name in ("render", "reset", "create", "sync"):
    if not callable(getattr(_cycles, name, None)):
        raise RuntimeError("Incompatible Cycles Python API")
for name in ("render", "reset", "create", "sync"):
    setattr(_cycles, name, guarded(getattr(_cycles, name)))
print("AgentRender strict synchronization enabled", flush=True)
'''

LAUNCH = '''#!/usr/bin/env python3
import os, sys
# CONFIG
args = sys.argv[1:]
if os.environ.get("AR_CYCLES_STRICT_SYNC") == "1":
    try:
        pos = next(i for i, arg in enumerate(args) if arg in ("-P", "--python", "--python-expr", "--"))
    except StopIteration:
        raise SystemExit("Expected a background Python job")
    if not set(args[:pos]).intersection(("-b", "--background")):
        raise SystemExit("Strict worker only supports background jobs")
    args[pos:pos] = ["--python-exit-code", "1", "-P", GUARD]
os.execv(BLENDER, [BLENDER, *args])
'''


def build(blender, include, out):
    blender, include = blender.resolve(strict=True), include.resolve(strict=True)
    out = out.resolve()
    if sys.platform != 'linux':
        raise ValueError('Linux required')
    lib = blender.parent/'lib/libtbb.so.12'
    if not lib.is_file() or not (include/'oneapi/tbb/global_control.h').is_file():
        raise ValueError('Use the Blender distribution with matching oneTBB headers')
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    so, guard, worker = out/'strict.so', out/'guard.py', out/'blender'
    src = out/'strict.cpp'
    src.write_text(SOURCE)
    subprocess.run(['g++', '-O2', '-std=c++17', '-shared', '-fPIC', '-I', include, src,
                    lib, '-Wl,-z,defs', '-o', so], check=True)
    guard.write_text(GUARD.replace('LIBRARY', repr(str(so))))
    worker.write_text(LAUNCH.replace('# CONFIG', f'BLENDER = {str(blender)!r}\nGUARD = {str(guard)!r}'))
    worker.chmod(0o700)
    return worker


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--blender', required=True, type=Path)
    parser.add_argument('--tbb-include', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps({'worker': str(build(args.blender, args.tbb_include, args.output))}))
