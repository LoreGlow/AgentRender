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
from agentrender import __version__
from agentrender.metrics import compute_image_metrics, evaluate_quality
from agentrender.build_recipes import digest
from benchmark_suite.ue_protocol import compare_setups
from benchmark_suite.ue_audit import audit, latency

TIERS = ("strict", "balanced", "relaxed")
BASE = "96802b86f071f555987c7241845efa40beca4b42"


def summarize(samples, *, minimum_scenes=2, minimum_pairs=6):
    """Evaluate the original thresholds on every sample, including slow and failed frames."""
    groups = defaultdict(list)
    for row in samples:
        if row.get("pin_static"):
            raise ValueError("Fixed-time captures cannot certify unrestricted rendering")
        if row["engine"] not in ("blender", "ue") or row["tier"] not in TIERS:
            raise ValueError("Unrecognized benchmark")
        if not all(type(row[k]) in (int, float) and math.isfinite(row[k]) and row[k] > 0 for k in ("base_ms", "opt_ms")):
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
            timing = {key: latency([r[key] for r in data]) for key in ("base_ms", "opt_ms")} if data else {}
            scene_totals = {
                s: {key: sum(r[key] for r in data if r["scene"] == s) for key in ("base_ms", "opt_ms")}
                for s in scenes
            }
            regressions = [s for s, pair in scene_totals.items() if pair["opt_ms"] > pair["base_ms"]]
            faster = bool(data) and elapsed["base_ms"] > elapsed["opt_ms"]
            result["groups"][engine+"/"+tier] = {
                "pass": bool(quality and faster), "counts": counts, "passed": good, "timing": timing,
                "scene_totals": scene_totals, "regressions": regressions,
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


def prepare_reference(ref, candidate_lib, repo=HERE.parent):
    """Compile the pinned SDK's own encoder. Never copy the candidate library into the baseline."""
    materialize_baseline(ref, repo)
    native = ref/"agentrender/native"
    native.mkdir(exist_ok=True)
    for name in ("build_cuda.sh", "agentrender_cuda.cu", "fast_png.h"):
        (native/name).write_bytes(subprocess.check_output(
            ["git", "show", BASE+":agentrender/native/"+name], cwd=repo))
    for entry in subprocess.check_output(["git", "ls-tree", "-r", "--name-only", BASE, "ue5_plugin"],
                                         cwd=repo, text=True).splitlines():
        if Path(entry).suffix not in {".h", ".cpp", ".cs", ".ini", ".uplugin"}:
            continue
        dest = ref/entry
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(subprocess.check_output(["git", "show", BASE+":"+entry], cwd=repo))
    with (ref/"compile.log").open("w") as log:
        subprocess.run(["bash", native/"build_cuda.sh"], cwd=ref, stdout=log, stderr=subprocess.STDOUT,
                       timeout=900, check=True)
    lib = native/"libagentrender_cuda.so"
    if not lib.is_file() or lib.is_symlink() or lib.samefile(candidate_lib):
        raise RuntimeError("Baseline must have its own compiled library")
    return lib


def validate_inputs(scenes, names, *, blender_only=False):
    if len({p.stem for p in scenes}) != len(scenes) or len(set(names)) != len(names):
        raise ValueError("Duplicate scene names")
    if len(scenes) < 2 or (not blender_only and len(names) < 2):
        raise ValueError("At least two distinct scenes per engine required")
    fingerprints = {p.stem: digest(p) for p in scenes}
    if len(set(fingerprints.values())) != len(scenes):
        raise ValueError("Identical Blender files under different names")
    return fingerprints


def optix_summary(rows, scenes, hashes):
    """Four independent arms, with the raw OptiX reference as the common denominator."""
    arms = ("native", "persistent", "baseline", "candidate")
    expected = {(scene, tier, rep, arm, idx) for scene in scenes for tier in TIERS
                for rep in (1, 2) for arm in arms for idx in range(5)}
    keys = {(r["scene"], r["tier"], r["round"], r["arm"], r["idx"]) for r in rows}
    if len(rows) != len(expected) or keys != expected:
        raise ValueError("Incomplete or duplicate native comparison")
    for r in rows:
        arm = r["arm"]
        key = {"baseline": "base", "candidate": "opt"}.get(arm)
        if r["cuda_sha256"] != (hashes[key] if key else None):
            raise ValueError("Mismatched native comparison library")
        if not key and r["persistent"] != (arm == "persistent"):
            raise ValueError("Unmatched native persistence")
        if r["cpu_threads"] != (1 if r["tier"] == "strict" else 16):
            raise ValueError("Unmatched CPU threads")
    result = {}
    for tier in TIERS:
        group = [r for r in rows if r["tier"] == tier]
        times = {arm: latency([r["ms"] for r in group if r["arm"] == arm]) for arm in arms}
        for arm in arms:
            items = [r for r in group if r["arm"] == arm]
            passed = sum(arm == "native" or evaluate_quality(r["metrics"], tier)["pass"] is True
                         for r in items)
            ratio = times["native"]["mean_ms"]/times[arm]["mean_ms"]
            result[tier+"/"+arm] = dict(n=len(items), passed=passed, **times[arm],
                                         speedup=ratio if passed == len(items) else None)
    return result


def validate_workload(rows, scenes, tiers, hashes):
    expected = set()
    for scene in scenes:
        for rep in (1, 2):
            for tier in tiers.split(","):
                tags = ["view0", "view1", "view2", "view3", "edit"]
                if tier == "relaxed":
                    tags.append("animation")
                expected.update((f"{scene.stem}_{rep}", tier, tag) for tag in tags)
    if len(rows) != len(expected) or {(r["scene"], r["tier"], r["tag"]) for r in rows} != expected:
        raise ValueError("Incomplete or duplicate Blender workload")
    for row in rows:
        work = row["workload"]
        if (row["cuda_sha256"] != hashes or not work["devices"]
                or (work["width"], work["height"], work["samples"]) != (1280, 720, 8)
                or (row["tag"] == "edit" and row["edits"] < 1)
                or len(row["frames"]) != (3 if row["tag"] == "animation" else 1)):
            raise ValueError("Unexpected Blender workload or library")


def run(config, out, *, blender_only=False):
    scenes = list(map(lambda p: Path(p).resolve(strict=True), config["blender_scenes"]))
    maps = [] if blender_only else config["ue_maps"]
    names = [Path(p).name for p in maps]
    fingerprints = validate_inputs(scenes, names, blender_only=blender_only)
    out.mkdir(parents=True, exist_ok=False)
    ref = out/"baseline"
    ref.mkdir()
    from agentrender.platform_utils import cuda_library
    native = Path(cuda_library()).resolve(strict=True)
    reference = prepare_reference(ref, native)
    libraries = {"base": reference, "opt": native}
    provenance = dict(baseline_revision=BASE, sdk=__version__, blender_scenes=fingerprints, ue_maps=maps,
                      scoped_blender=bool(config.get("scoped_blender")),
                      cuda_sha256={k: digest(v) for k, v in libraries.items()})
    (out/"provenance.json").write_text(json.dumps(provenance, indent=2))
    env = dict(os.environ, AR_NATIVE_BACKEND="nvidia", AGENTRENDER_ACCEL="cuda", AR_CUDA_LIB=str(native))
    for key in ("AR_CYCLES_STRICT_SYNC", "AR_OFFICIAL_ONLY", "AR_OPTIX_STABLE_BVH", "AR_KEEP_PASSES"):
        env.pop(key, None)
    candidate = Path(os.environ.get("AR_BENCH_PACKAGE") or HERE.parent).resolve(strict=True)
    samples = []
    if not (candidate/"agentrender/backends/ue_daemon.py").is_file():
        raise ValueError("Candidate SDK is missing")

    def execute(cmd, log, e):
        with log.open("w") as stream:
            subprocess.run(cmd, env=e, stdout=stream, stderr=subprocess.STDOUT,
                           timeout=1800, check=True, cwd=out)

    execute([sys.executable, HERE/"compare_optix_png.py", "--baseline", ref, "--candidate", candidate,
             "--blender", config["blender"], "--baseline-cuda", reference, "--candidate-cuda", native,
             "--out", out/"optix", "--scenes", *scenes], out/"optix.log", env)
    optix = optix_summary(json.loads((out/"optix/result.json").read_text()), fingerprints,
                          provenance["cuda_sha256"])
    (out/"optix.json").write_text(json.dumps(optix, indent=2))
    for tiers in ("strict", "balanced,relaxed"):
        dest = out/tiers.split(",")[0]
        dest.mkdir()
        for rep in (1, 2):
            for j, scene in enumerate(scenes):
                for side in (("base","opt") if (rep+j)%2 else ("opt","base")):
                    name = f"{scene.stem}_{rep}_{side}"
                    e = dict(env, AR_BENCH_TIERS=tiers, AR_CUDA_LIB=str(libraries[side]),
                             AR_EXPECT_CUDA_SHA256=provenance["cuda_sha256"][side],
                             AR_BENCH_PACKAGE=str(ref if side=="base" else candidate))
                    strict = tiers=="strict"
                    scoped = strict and side=="opt" and config.get("scoped_blender")
                    if scoped:
                        e["AR_CYCLES_STRICT_SYNC"] = "1"
                    exe = config["scoped_blender"] if scoped else config["blender"]
                    threads = 1 if strict and not scoped else 16
                    execute([exe, "-b", "--factory-startup", "--disable-autoexec", "-t", str(threads), scene,
                             "--python-exit-code", "3", "-P", HERE/"probe_cycles_work.py",
                             "--", dest/name, "1280","720","8","6"], dest/(name+".log"), e)
        execute([sys.executable, HERE/"score_cycles_work.py",dest], dest/"score.log",env)
        rows = json.loads((dest/"scores.json").read_text())
        validate_workload(rows, scenes, tiers, provenance["cuda_sha256"])
        samples.extend(blender_samples(rows))
    (out/"blender-samples.json").write_text(json.dumps(samples, indent=2, allow_nan=False))
    if blender_only:
        partial = summarize(samples)
        partial["subset_pass"] = all(partial["groups"]["blender/"+tier]["pass"] and
                                     (optix[tier+"/candidate"]["speedup"] or 0) > 1 for tier in TIERS)
        return dict(partial, scope="blender-only", optix=optix, provenance=provenance)
    reports = {}
    project = Path(config["ue_project"]).resolve(strict=True)
    repeats = config.get("ue_repeats", 12)
    if type(repeats) is not int or repeats < 6 or repeats % 2:
        raise ValueError("ue_repeats must be even and >= 6")
    for side, sdk in (("base", ref), ("opt", candidate)):
        # Build, verify, activate and remove each version before starting the other.
        stage = out/("ue-"+side)
        stage.mkdir()
        plugin_config = stage/"plugins.json"
        source = ref if side == "base" else HERE.parent
        plugin_env = dict(env, AR_BUILD_HOME=str(stage/"local"), PYTHONPATH=str(candidate))
        cli = [sys.executable, "-m", "agentrender.cli"]
        execute(cli + ["configure", "--ue-root", config["ue_root"], "--project", project,
                       "--plugin-source", source/"ue5_plugin", "--output", plugin_config],
                stage/"configure.log", plugin_env)
        for action in ("run", "activate"):
            execute(cli + ["build", action, "plugins", "--config", plugin_config],
                    stage/(action+".log"), plugin_env)
        first = out/"ue-base/run/setup.json"
        replay = ["--reference-setup", first] if side == "opt" else []
        try:
            execute([sys.executable, HERE/"run_ue_nvidia.py", "--audit", "--repeats", str(repeats),
                     "--project", project, "--out", stage/"run", *replay, "--maps", *maps],
                    stage/"editor.log", dict(env, AR_UE_BASE=config["ue_base"],
                                             AR_BENCH_PACKAGE=str(sdk), AR_CUDA_LIB=str(libraries[side])))
        finally:
            execute(cli + ["build", "rollback", "plugins", "--config", plugin_config],
                    stage/"rollback.log", plugin_env)
        if replay:
            compare_setups(json.loads(first.read_text()), json.loads((stage/"run/setup.json").read_text()))
        report = audit(stage/"run")
        if report["version"] != ("5.3.0a1" if side == "base" else __version__):
            raise RuntimeError("Unexpected SDK version in editor")
        if report["modules"]["libagentrender_cuda.so"] != provenance["cuda_sha256"][side]:
            raise RuntimeError("Unexpected CUDA binary in editor")
        (stage/"audit.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        reports[side] = report
    samples.extend(reports["opt"]["samples"])
    (out/"samples.json").write_text(json.dumps(samples, indent=2, allow_nan=False))
    result = summarize(samples)
    result["optix"] = optix
    result["pass"] &= not provenance["scoped_blender"] and reports["opt"]["eligible"] and all(
        (optix[tier+"/candidate"]["speedup"] or 0) > 1 for tier in TIERS)
    result["ue_versions"] = {key: {k: v for k, v in report.items() if k != "samples"}
                             for key, report in reports.items()}
    result["provenance"] = provenance
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blender-only", action="store_true",
                        help="Diagnostic subset, never sufficient for a release")
    args = parser.parse_args()
    out = args.out.resolve()
    report = run(json.loads(args.config.read_text()), out, blender_only=args.blender_only)
    print(json.dumps(report, indent=2))
    (out/"decision.json").write_text(json.dumps(report, indent=2))
    if args.blender_only:
        sys.exit(0 if report["subset_pass"] else 1)
    sys.exit(0 if report["pass"] else 1)
