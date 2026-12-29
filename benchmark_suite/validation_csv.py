"""Produce a portable timing table from complete local artifacts. Never certifies a release."""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentrender.metrics import evaluate_quality
from benchmark_suite.release_gate import TIERS, optix_summary, validate_workload
from benchmark_suite.ue_audit import latency
from benchmark_suite.ue_protocol import compare_setups


def read(path):
    return json.loads(path.read_text())


def records(blender, reference, candidate):
    provenance = read(blender/"provenance.json")
    hashes = provenance["cuda_sha256"]
    scenes = sorted(provenance["blender_scenes"])
    png = read(blender/"optix/result.json")
    optix_summary(png, scenes, hashes)
    for scene in scenes:
        sub = optix_summary([r for r in png if r["scene"] == scene], [scene], hashes)
        for tier in TIERS:
            for arm in ("persistent", "baseline", "candidate"):
                yield ("blender", "png", scene, tier, "native", arm,
                       sub[tier+"/native"], sub[tier+"/"+arm], None)
    for tiers in ("strict", "balanced,relaxed"):
        rows = read(blender/tiers.split(",")[0]/"scores.json")
        validate_workload(rows, [Path(name+".blend") for name in scenes], tiers, hashes)
        for scene in scenes:
            for tier in tiers.split(","):
                group = [r for r in rows if r["scene"].rsplit("_", 1)[0] == scene and r["tier"] == tier]
                for task in ("views", "edit", "animation"):
                    items = [r for r in group if (r["tag"].startswith("view") if task == "views"
                                                   else r["tag"] == task)]
                    if not items:
                        continue
                    base, opt = [latency([r[k] for r in items]) for k in ("base_ms", "opt_ms")]
                    good = sum(all(evaluate_quality(f["metrics"], tier)["pass"] is True
                                   for f in r["frames"]) for r in items)
                    opt.update(n=len(items), passed=good)
                    yield ("blender", "shm_"+task, scene, tier, "baseline", "candidate", base, opt, None)
    compare_setups(read(reference/"run/setup.json"), read(candidate/"run/setup.json"))
    for arm, directory, side in (("baseline", reference, "base"), ("candidate", candidate, "opt")):
        result = read(directory/"audit.json")
        setup = read(directory/"run/setup.json")
        if (result["modules"] != setup["modules"] or result["version"] != setup["ping"]["version"]
                or result["protocol"] != setup["protocol"]
                or result["modules"]["libagentrender_cuda.so"] != hashes[side]):
            raise ValueError("Mismatched UE report")
        for scene in sorted(result["transfer"]):
            pair = result["transfer"][scene]
            yield ("ue", "export", scene, "exact", "native", arm, pair["base"],
                   dict(pair["opt"], n=pair["n"], passed=pair["exact"]), None)
            for tier in TIERS:
                row = result["groups"][scene+"/"+tier]
                yield ("ue", "rerender", scene, tier, "native", arm, row["times"]["base"],
                       dict(row["times"]["opt"], n=row["n"], passed=row["passed"]), row["native_passed"])


def write_table(rows, stream):
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow("engine workload scene tier reference arm n passed repeat_passed reference_ms arm_ms "
                    "reference_p50_ms arm_p50_ms reference_p95_ms arm_p95_ms speedup".split())
    for engine, scope, scene, tier, ref, arm, base, opt, repeat in rows:
        valid = opt["passed"] == opt["n"] and repeat in (None, opt["n"])
        timings = [f"{r[k]:.5f}" for k in ("mean_ms", "p50_ms", "p95_ms") for r in (base, opt)]
        ratio = base["mean_ms"]/opt["mean_ms"]
        writer.writerow([engine, scope, scene, tier, ref, arm, opt["n"], opt["passed"], repeat,
                         *timings, f"{ratio:.5f}" if valid else ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Full release_gate output including ue-base and ue-opt")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = list(records(args.run, args.run/"ue-base", args.run/"ue-opt"))
    with args.out.open("x", newline="") as stream:
        write_table(rows, stream)
