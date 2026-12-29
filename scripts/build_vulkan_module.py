"""Build one private UE 5.9 Linux module and an isolated local editor layout."""
import argparse
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentrender.build_recipes import UE_BUILD, UE_BINARY, digest, engine_id, git, require
from agentrender.vulkan_build import UNIT, patch_unit

REVISION = "3eff67728f3af055923319b71972e86b39cc77bd"
MODULE = Path(UNIT).parents[1]
PLUGIN = "ARVulkanRHI"
LIBRARY = "libUnrealEditor-VulkanRHI.so"


def validate(source, engine):
    require(platform.system() == "Linux" and platform.machine() == "x86_64", "Requires Linux x86_64")
    require(git(source, "rev-parse", "HEAD") == REVISION, "Expected 5.9.0-release")
    require(engine_id(engine) == "61469031" and (engine/UE_BINARY).is_file()
            and (engine/UE_BINARY).with_name(LIBRARY).is_file(), "Requires the matching installed editor")
    tracked = set(git(source, "ls-files", "--", str(MODULE)).splitlines())
    require(tracked and not git(source, "status", "--porcelain", "--", str(MODULE)),
            "Expected clean VulkanRHI sources")
    for root in (source, engine):
        files = {p.relative_to(root).as_posix() for p in (root/MODULE).rglob("*") if p.is_file()}
        require(files == tracked, "Unexpected VulkanRHI source tree")
    for name in tracked:
        require(not (source/name).is_symlink() and digest(source/name) == digest(engine/name),
                f"Source does not match editor: {name}")


def compile_module(source, engine, root, jobs):
    project = root/"VulkanHost.uproject"
    plugin = root/"Plugins"/PLUGIN
    dst = plugin/"Source"/PLUGIN
    shutil.copytree(source/MODULE, dst)
    unit = dst/Path(UNIT).relative_to(MODULE)
    unit.chmod(0o644)
    unit.write_bytes(patch_unit(unit.read_bytes()))
    spec = dst/"VulkanRHI.Build.cs"
    rules = spec.read_text().replace("class VulkanRHI ", "class ARVulkanRHI ")
    rules = rules.replace("public VulkanRHI(", "public ARVulkanRHI(")
    rules = rules.replace("bLegalToDistributeObjectCode = true;", """bTreatAsEngineModule = true;
        bUseUnity = true;
        PCHUsage = PCHUsageMode.NoPCHs;
        PrivateDefinitions.Add("VULKANRHI_API=DLLEXPORT");
        PrivateDefinitions.Add("VULKANRHI_NON_ATTRIBUTED_API=");
        PrivateDependencyModuleNames.AddRange(new string[] { "NVAftermath", "Vulkan", "SDL3" });""")
    (dst/(PLUGIN+".Build.cs")).write_text(rules)
    spec.unlink()
    project.write_text(json.dumps(dict(FileVersion=3, Plugins=[dict(Name=PLUGIN, Enabled=True)])))
    plugin_spec = dict(FileVersion=3, Version=1, VersionName="1", FriendlyName="AR standalone compilation",
                       Modules=[dict(Name=PLUGIN, Type="Runtime", LoadingPhase="None")])
    (plugin/(PLUGIN+".uplugin")).write_text(json.dumps(plugin_spec))
    with (root/"compile.log").open("w") as log:
        subprocess.run(["bash", engine/UE_BUILD, "UnrealEditor", "Linux", "Development",
                        f"-Project={project}", "-NoHotReload", "-NoEngineChanges",
                        f"-MaxParallelActions={jobs}", f"-Log={root}/build.log"],
                       cwd=engine, stdout=log, stderr=subprocess.STDOUT, check=True)
    return plugin/"Binaries/Linux"/f"libUnrealEditor-{PLUGIN}.so"


def stage(engine, out, library):
    # Never descend through symlinks in the layout when placing the custom module.
    out.mkdir()
    for name in ("", "Engine", "Engine/Binaries", "Engine/Binaries/Linux"):
        for p in (engine/name).iterdir():
            dest = out/name/p.name
            rel = dest.relative_to(out).as_posix()
            if rel in ("Engine", "Engine/Binaries", "Engine/Binaries/Linux", "Engine/Intermediate", "Engine/Saved"):
                dest.mkdir()
            elif rel == UE_BINARY:
                shutil.copy2(p, dest)
            elif rel == str(Path(UE_BINARY).with_name(LIBRARY)):
                shutil.copy2(library, dest)
            else:
                dest.symlink_to(p, target_is_directory=p.is_dir())
    for name in ("Engine/Intermediate", "Engine/Saved"):
        (out/name).mkdir(exist_ok=True)
    return out/UE_BINARY


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("ue-root", "ue-source", "output"):
        parser.add_argument("--"+arg, required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    source = args.ue_source.resolve(strict=True)
    engine = args.ue_root.resolve(strict=True)
    out = args.output.resolve()
    require(1 <= args.jobs <= 64, "Expected 1..64 jobs")
    require(engine not in out.parents and source not in out.parents, "Use an external output folder")
    validate(source, engine)
    out.mkdir(parents=True)
    lib = compile_module(source, engine, out, args.jobs)
    exe = stage(engine, out/"current", lib)
    result = dict(editor=str(exe), revision=REVISION, build_id=engine_id(engine),
                  sha256=digest(lib), original_sha256=digest((engine/UE_BINARY).with_name(LIBRARY)))
    (out/"result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
