"""Run paired, independent NVIDIA renders. Return nonzero on missing evidence or regression."""
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from agentrender.metrics import compute_image_metrics, evaluate_quality

TIERS = ("strict", "balanced", "relaxed")
BASE = "96802b86f071f555987c7241845efa40beca4b42"


def summarize(samples, *, minimum_scenes=2, minimum_pairs=6):
    """Evaluate the original thresholds on every sample, including slow and failed frames."""
    groups = defaultdict(list)
    for row in samples:
        if row["engine"] not in ("blender", "ue") or row["tier"] not in TIERS:
            raise ValueError("Unrecognized benchmark")
        if not all(math.isfinite(row[k]) and row[k] > 0 for k in ("base_ms", "opt_ms")):
            raise ValueError("Missing or invalid timing")
        groups[row["engine"], row["tier"]].append(row)
    result = {"pass": True, "groups": {}}
    for engine in ("blender", "ue"):
        for tier in TIERS:
            data = groups[engine, tier]
            scenes = sorted({r["scene"] for r in data})
            def valid(r):
                if not r["frames"] or (engine == "ue" and not r.get("repeat")):
                    return False
                return all(evaluate_quality(m, tier)["pass"] is True for m in r["frames"])
            good = sum(valid(r) for r in data)
            repeats = sum(evaluate_quality(r["repeat"], tier)["pass"] is True
                          for r in data if r.get("repeat"))
            elapsed = {k: sum(r[k] for r in data) for k in ("base_ms", "opt_ms")}
            counts = {s: sum(r["scene"] == s for r in data) for s in scenes}
            complete = len(counts) >= minimum_scenes and min(counts.values()) >= minimum_pairs
            quality = complete and good == len(data) and (engine != "ue" or repeats == len(data))
            faster = bool(data) and elapsed["base_ms"] > elapsed["opt_ms"]
            result["groups"][engine+"/"+tier] = {
                "pass": bool(quality and faster), "counts": counts, "passed": good,
                "reference_repeats_passed": repeats if engine == "ue" else None, **elapsed,
                "speedup": elapsed["base_ms"]/elapsed["opt_ms"] if quality else None}
            result["pass"] &= bool(quality and faster)
    return result


def blender_samples(scores):
    for r in scores:
        if any(not math.isfinite(f["std"]) or f["std"] <= 0 for f in r["frames"]):
            raise ValueError("Empty reference frame")
        yield dict(engine="blender", scene=r["scene"].rsplit("_", 1)[0], tier=r["tier"],
                   task=r["tag"], base_ms=r["base_ms"], opt_ms=r["opt_ms"],
                   frames=[f["metrics"] for f in r["frames"]])


def ue_samples(rows):
    from PIL import Image
    for r in rows:
        if r.get("pin_static"):
            raise ValueError("Fixed-time captures cannot certify unrestricted rendering")
        if r["profile"] not in ("native", "strict"):
            raise ValueError("Missing UE quality profile")
        if [r[k]["resp"]["mode"] for k in ("base", "opt", "repeat")] != [
                "ue_baseline", "cycles_opt", "ue_baseline"]:
            raise ValueError("Unexpected capture method")
        paths = [Path(r[k]["resp"]["path"]) for k in ("base", "opt", "repeat")]
        if len({p.resolve() for p in paths}) != 3:
            raise ValueError("Independent renders need distinct outputs")
        for p in paths:
            with Image.open(p) as im:
                if im.size != (1920, 1080) or all(lo == hi for lo, hi in im.convert("RGB").getextrema()):
                    raise ValueError("Unexpected dimensions or blank render")
        a = compute_image_metrics(paths[1], paths[0])
        b = compute_image_metrics(paths[2], paths[0])
        for tier in (("strict",) if r["profile"] == "strict" else ("balanced", "relaxed")):
            yield dict(engine="ue", scene=r["scene"], tier=tier, task=r["i"],
                       base_ms=r["base"]["ms"], opt_ms=r["opt"]["ms"], frames=[a], repeat=b)


def materialize_baseline(ref, repo=HERE.parent):
    tree = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", BASE, "agentrender"], cwd=repo)
    if b"agentrender/backends/blender_daemon.py" not in tree.splitlines():
        raise RuntimeError("Pinned reference SDK is missing")
    for file in tree.decode().splitlines():
        if not file.endswith(".py"):
            continue
        path = ref/file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(subprocess.check_output(["git", "show", BASE+":"+file], cwd=repo))


def run(config, out):
    scenes = list(map(lambda p: Path(p).resolve(strict=True), config["blender_scenes"]))
    names = [Path(p).name for p in config["ue_maps"]]
    if len({p.stem for p in scenes}) != len(scenes) or len(set(names)) != len(names):
        raise ValueError("Duplicate scene names")
    if min(len(names), len(scenes)) < 2:
        raise ValueError("At least two distinct scenes per engine required")
    out.mkdir(parents=True, exist_ok=False)
    ref = out/"baseline"
    ref.mkdir()
    # Materialize only the pinned Python package, without submodules, tools or assets.
    materialize_baseline(ref)
    from agentrender.platform_utils import cuda_library
    native = Path(cuda_library()).resolve(strict=True)
    (ref/"agentrender/native").mkdir(exist_ok=True)
    (ref/"agentrender/native/libagentrender_cuda.so").symlink_to(native)
    env = dict(os.environ, AR_NATIVE_BACKEND="nvidia", AGENTRENDER_ACCEL="cuda", AR_CUDA_LIB=str(native))
    env.pop("AR_CYCLES_STRICT_SYNC", None)
    candidate = Path(os.environ.get("AR_BENCH_PACKAGE") or HERE.parent).resolve(strict=True)
    samples = []
    if not (candidate/"agentrender/backends/ue_daemon.py").is_file():
        raise ValueError("Candidate SDK is missing")

    def execute(cmd, log, e):
        with log.open("w") as stream:
            subprocess.run(cmd, env=e, stdout=stream, stderr=subprocess.STDOUT,
                           timeout=1800, check=True, cwd=out)

    for tiers in ("strict", "balanced,relaxed"):
        dest = out/tiers.split(",")[0]
        dest.mkdir()
        for rep in (1, 2):
            for j, scene in enumerate(scenes):
                for side in (("base","opt") if (rep+j)%2 else ("opt","base")):
                    name = f"{scene.stem}_{rep}_{side}"
                    e = dict(env, AR_BENCH_TIERS=tiers,
                             AR_BENCH_PACKAGE=str(ref if side=="base" else candidate))
                    strict = tiers=="strict"
                    scoped = strict and side=="opt" and config.get("scoped_blender")
                    if scoped:
                        e["AR_CYCLES_STRICT_SYNC"] = "1"
                    exe = config["scoped_blender"] if scoped else config["blender"]
                    threads = 1 if strict and not scoped else 16
                    execute([exe, "-b", "--disable-autoexec", "-t", str(threads), scene,
                             "--python-exit-code", "3", "-P", HERE/"probe_cycles_work.py",
                             "--", dest/name, "1280","720","8","6"], dest/(name+".log"), e)
        execute([sys.executable, HERE/"score_cycles_work.py",dest], dest/"score.log",env)
        rows = json.loads((dest/"scores.json").read_text())
        for scene in scenes:
            for rep in (1, 2):
                for tier in tiers.split(","):
                    tasks = [r for r in rows if r["scene"] == f"{scene.stem}_{rep}" and r["tier"] == tier]
                    expected = ["view0", "view1", "view2", "view3", "edit"]
                    if tier == "relaxed":
                        expected.append("animation")
                    if [r["tag"] for r in tasks] != expected or any(
                            len(r["frames"]) != (3 if r["tag"] == "animation" else 1) for r in tasks):
                        raise ValueError(f"Incomplete {tier} rerenders for {scene.stem}, round {rep}")
        samples.extend(blender_samples(rows))
    # Always build the checked-out plugin sources against the configured editor.
    # Refuse to replace pre-existing project plugins. Use a dedicated CI project.
    project = Path(config["ue_project"]).resolve(strict=True)
    plugin_config = out/"plugins.json"
    plugin_env = dict(env, AR_BUILD_HOME=str(out/"local"), PYTHONPATH=str(candidate))
    cli = [sys.executable, "-m", "agentrender.cli"]
    execute(cli + ["configure", "--ue-root", config["ue_root"], "--project", project,
                   "--plugin-source", HERE.parent/"ue5_plugin", "--output", plugin_config],
            out/"configure.log", plugin_env)
    for action in ("run", "activate"):
        execute(cli + ["build", action, "plugins", "--config", plugin_config],
                out/(action+".log"), plugin_env)
    try:
        execute([sys.executable, HERE/"run_ue_nvidia.py", "--independent", "--repeats","6",
                 "--project", project,"--out",out/"unreal","--maps", *config["ue_maps"]],
                out/"ue.log", dict(env, AR_UE_BASE=config["ue_base"],AR_BENCH_PACKAGE=str(candidate)))
    finally:
        execute(cli + ["build", "rollback", "plugins", "--config", plugin_config],
                out/"rollback.log", plugin_env)
    rows = json.loads((out/"unreal/timing.json").read_text())
    for name in names:
        for profile in ("strict", "native"):
            indices = [r["i"] for r in rows if r["scene"] == name and r["profile"] == profile]
            if sorted(indices) != list(range(2, 8)):
                raise ValueError(f"Incomplete {profile} UE renditions for {name}")
    samples.extend(ue_samples(rows))
    (out/"samples.json").write_text(json.dumps(samples,indent=2))
    return summarize(samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    report = run(json.loads(args.config.read_text()), out)
    print(json.dumps(report, indent=2))
    (out/"decision.json").write_text(json.dumps(report, indent=2))
    sys.exit(0 if report["pass"] else 1)
