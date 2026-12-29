"""Allowlist SDK release contents. Never publish the build workspace."""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import re
import tarfile
import zipfile


def inspect(path):
    files = []
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as z:
            files = z.namelist()
    else:
        with tarfile.open(path) as archive:
            for item in archive:
                if item.isdir():
                    continue
                if not item.isfile() or "/" not in item.name:
                    raise ValueError(f"Unexpected archive entry {item.name}")
                files.append(item.name.split("/", 1)[1])
    for name in files:
        p = PurePosixPath(name)
        if p.is_absolute() or ".." in p.parts:
            raise ValueError(name)
        if re.fullmatch(r"agentrender/[a-zA-Z0-9_/]+\.py", name):
            continue
        if name in {"agentrender/native/"+s for s in (
                "agentrender_cuda.cu", "fast_png.h", "build_cuda.sh",
                "agentrender_metal.mm", "kernels.metal", "build_metal.sh")}:
            continue
        if re.fullmatch(r"agentrender[^/]*\.(dist-info|egg-info)/(licenses/)?[A-Za-z0-9_-]+(\.txt)?", name):
            continue
        if path.suffix != ".whl" and (name in ("LICENSE", "PKG-INFO", "MANIFEST.in", "README.md",
                                               "pyproject.toml", "setup.cfg", "docs/LOCAL_BUILDS.md")
                                       or re.fullmatch(r"tests/test_\w+\.py", name)):
            continue
        raise ValueError(f"Unapproved SDK file {name}")
    for required in ("agentrender/build_pipeline.py", "agentrender/build_recipes.py", "agentrender/vulkan_build.py",
                     "agentrender/native/build_cuda.sh", "agentrender/native/agentrender_cuda.cu"):
        if required not in files:
            raise ValueError(f"Missing {required}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tag")
    args = parser.parse_args()
    version = re.search(r'^version = "([^"]+)"', Path("pyproject.toml").read_text(), re.M)[1]
    if args.tag and args.tag != "sdk-v"+version:
        raise SystemExit("SDK tag and package version differ")
    if f'__version__ = "{version}"' not in Path("agentrender/__init__.py").read_text():
        raise SystemExit("Runtime and package versions differ")
    files = sorted(args.directory.iterdir())
    if {p.name for p in files} != {f"agentrender-{version}.tar.gz",
                                   f"agentrender-{version}-py3-none-any.whl"}:
        raise SystemExit("Expected exactly one SDK sdist and wheel")
    for file in files:
        inspect(file)
        print(hashlib.sha256(file.read_bytes()).hexdigest(), file.name, sep="  ")
