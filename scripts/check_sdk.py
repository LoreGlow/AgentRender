"""Allowlist SDK release contents. Never publish the build workspace."""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import re
import stat
import tarfile
import zipfile


def inspect(path):
    files = []
    root = Path(__file__).resolve().parents[1]
    native = {"agentrender/native/"+s for s in (
        "agentrender_cuda.cu", "fast_png.h", "build_cuda.sh",
        "agentrender_metal.mm", "kernels.metal", "build_metal.sh")}
    sources = {p.relative_to(root).as_posix() for p in (root/"agentrender").rglob("*.py")} | native

    def check(name, read):
        if name in files:
            raise ValueError(f"Duplicate file {name}")
        files.append(name)
        if name in sources and (root/name).read_bytes() != read():
            raise ValueError(f"Stale SDK source {name}")
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as z:
            for entry in z.infolist():
                if stat.S_ISLNK(entry.external_attr >> 16):
                    raise ValueError(f"Unexpected link {entry.filename}")
                check(entry.filename, lambda: z.read(entry))
    else:
        with tarfile.open(path) as archive:
            for item in archive:
                if (item.name.split("/")[0] != path.name[:-7] or ".." in PurePosixPath(item.name).parts):
                    raise ValueError(f"Invalid source directory {item.name}")
                if item.isdir():
                    continue
                if not item.isfile() or "/" not in item.name:
                    raise ValueError(f"Unexpected archive entry {item.name}")
                check(item.name.split("/", 1)[1], lambda: archive.extractfile(item).read())
    for name in files:
        p = PurePosixPath(name)
        if p.is_absolute() or ".." in p.parts:
            raise ValueError(name)
        if name in sources:
            continue
        if re.fullmatch(r"agentrender[^/]*\.(dist-info|egg-info)/(licenses/)?[A-Za-z0-9_-]+(\.txt)?", name):
            continue
        if path.suffix != ".whl" and (name in ("LICENSE", "PKG-INFO", "MANIFEST.in", "README.md",
                                               "pyproject.toml", "setup.cfg", "docs/LOCAL_BUILDS.md")
                                       or re.fullmatch(r"tests/test_\w+\.py", name)):
            continue
        raise ValueError(f"Unapproved SDK file {name}")
    missing = sources.difference(files)
    if missing:
        raise ValueError(f"Missing SDK files {sorted(missing)}")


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
