"""Score UE provenance, identical-target exports and independent rerenders separately."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import re
import statistics
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_suite.ue_protocol import camera_settings
from agentrender.metrics import compute_image_metrics, evaluate_quality

PROFILES = {"strict": ("strict",), "native": ("balanced", "relaxed")}
LIBRARIES = {"libagentrender_cuda.so", "libUnrealEditor-AgentRenderUE5.so"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def latency(values):
    require(len(values) and all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in values),
            "Missing or invalid latency")
    return {"mean_ms": statistics.mean(values), "p50_ms": float(np.median(values)),
            "p95_ms": float(np.percentile(values, 95))}


def interval(values):
    """Exploratory paired bootstrap. Resample adjacent counterbalanced pairs as units."""
    require(len(values) >= 6 and len(values) % 2 == 0 and np.isfinite(values).all(),
            "Expected complete, finite pairs")
    blocks = np.asarray(values).reshape(-1, 2).mean(axis=1)
    result = {"mean": float(blocks.mean()), "blocks": len(blocks), "ci95": None}
    if len(blocks) >= 6:
        rng = np.random.default_rng(20261229)
        means = rng.choice(blocks, (4000, len(blocks))).mean(axis=1)
        result["ci95"] = np.percentile(means, [2.5, 97.5]).tolist()
    return result


def validate_manifest(meta, rows):
    protocol = meta["protocol"]
    n = protocol["repeats"]
    require(type(n) is int and n >= 6 and n % 2 == 0, "Use an even number of repeats >= 6")
    require(protocol["compression"] in ("0", "1") and type(protocol["pin_static"]) is bool
            and type(protocol["audit"]) is bool and not (protocol["pin_static"] and protocol["audit"]),
            "Incompatible capture protocol")
    names = [Path(m).name for m in protocol["maps"]]
    require(names and len(set(names)) == len(names), "Duplicate or missing maps")
    require(set(meta["modules"]) == LIBRARIES and all(
        re.fullmatch("[a-f0-9]{64}", h) for h in meta["modules"].values()), "Invalid module identities")
    expected = {(s, p, i) for s in names for p in PROFILES for i in range(2, n+2)}
    require(len(rows) == len(expected) and {(r["scene"], r["profile"], r["i"]) for r in rows} == expected,
            "Duplicate, missing or extra trial")
    for name in names:
        ping = meta[name]["ping"]
        require(ping["world"] == name and ping["version"] == meta["ping"]["version"]
                and ping["accelerator"] == "cuda" and ping["cpp_zerocopy"], "Wrong world or backend")
    for row in rows:
        strict = row["profile"] == "strict"
        require(row["pin_static"] is protocol["pin_static"], "Mixed clock modes")
        order = ["opt", "base", "repeat"] if row["i"] % 2 else ["repeat", "base", "opt"]
        require(row["order"] == order, "Unbalanced trial order")
        starts = [row[k]["started_ns"] for k in order]
        require(0 < starts[0] < starts[1] < starts[2], "Invalid acquisition order")
        for k in order:
            resp = row[k]["resp"]
            require(resp.get("ok") is True and resp["res"] == "1920x1080"
                    and resp["mode"] == ("cycles_opt" if k == "opt" else "ue_baseline"),
                    "Invalid independent capture")
        opt = row["opt"]["resp"]
        require(opt["internal_res"] == opt["res"] and opt["output_format"] == "png"
                and opt["quality_mode"] == ("strict_1px" if strict else "near_lossless")
                and opt["show_flags_tier"] == (3 if strict else 0), "Unmatched render settings")
    return names


def checked_path(directory, recorded, used, *, expected_name=None, size=None):
    path = Path(recorded).resolve(strict=True)
    require(path.parent == directory and path.suffix == ".png", "File outside run directory")
    require(expected_name is None or path.name == expected_name, "Wrong trial output")
    info = path.stat()
    require(size is None or info.st_size == size, "Frame size differs from trace")
    identity = info.st_dev, info.st_ino
    require(identity not in used, "Reused frame")
    used.add(identity)
    with Image.open(path) as image:
        require(image.size == (1920, 1080) and image.format == "PNG"
                and any(a != b for a, b in image.convert("RGB").getextrema()), "Bad or blank frame")
    return path


def grade(paths):
    base, candidate, repeat = paths
    return compute_image_metrics(candidate, base), compute_image_metrics(repeat, base)


def independent_result(rows, tier, fixed):
    good = sum(evaluate_quality(r["metrics"], tier)["pass"] is True for r in rows)
    controls = sum(evaluate_quality(r["control"], tier)["pass"] is True for r in rows)
    times = {k: latency([r[k]["ms"] for r in rows]) for k in ("base", "opt", "repeat")}
    qualified = good == controls == len(rows)
    return dict(n=len(rows), passed=good, native_passed=controls, times=times,
                speedup=times["base"]["mean_ms"]/times["opt"]["mean_ms"] if qualified and not fixed else None,
                excess_mae=interval([r["metrics"]["mae"] - r["control"]["mae"] for r in rows]),
                excess_ssim_loss=interval([r["control"]["ssim"] - r["metrics"]["ssim"] for r in rows]))


def exports(directory, meta, names, used):
    pairs = json.loads((directory/"transfer.json").read_text())
    expected = {(s, i, j) for s in names for i in range(2, 2 + meta["protocol"]["repeats"]//2)
                for j in range(3)}
    require(len(pairs) == len(expected) and {(p["scene"], p["batch"], p["index"]) for p in pairs} == expected,
            "Incomplete transfer control")
    for p in pairs:
        require(p["ok"] is True and p["plugin_first"] is bool((3*p["batch"] + p["index"]) % 2),
                "Invalid transfer control or order")
        prefix = f'{p["scene"]}_{p["batch"]}_{p["index"]}_'
        a, b = [checked_path(directory, p[k], used, expected_name=prefix + suffix + ".png")
                for k, suffix in (("reference", "native"), ("fast", "plugin"))]
        with Image.open(a) as ref, Image.open(b) as fast:
            delta = np.abs(np.asarray(ref.convert("RGBA"), dtype=np.int16) -
                           np.asarray(fast.convert("RGBA"), dtype=np.int16))
        require(int(delta.max()) == p["max_rgba"], "Export no longer matches trace")
    result = {}
    for name in names:
        group = [p for p in pairs if p["scene"] == name]
        exact = sum(p["max_rgba"] == 0 for p in group)
        base, opt = [latency([p["export_ms"][k] for p in group]) for k in ("native", "plugin")]
        result[name] = dict(n=len(group), exact=exact, base=base, opt=opt,
                            capture=latency([p["capture_ms"] for p in group]),
                            speedup=base["mean_ms"]/opt["mean_ms"] if exact == len(group) else None)
    return result


def audit(directory, workers=2):
    directory = directory.resolve(strict=True)
    meta = json.loads((directory/"setup.json").read_text())
    rows = json.loads((directory/"timing.json").read_text())
    names = validate_manifest(meta, rows)
    fixed = meta["protocol"]["pin_static"]
    used = set()
    transfer = exports(directory, meta, names, used) if meta["protocol"]["audit"] else {}
    inputs = [[checked_path(directory, row[k]["resp"]["path"], used, size=row[k]["resp"]["bytes"],
                            expected_name=f'{row["scene"]}_{row["profile"]}_{row["i"]}_{k}.png')
               for k in ("base", "opt", "repeat")] for row in rows]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row, (candidate, control) in zip(rows, pool.map(grade, inputs)):
            row.update(metrics=candidate, control=control)
    summary, samples = {}, []
    for name in names:
        for profile, tiers in PROFILES.items():
            group = sorted((r for r in rows if r["scene"] == name and r["profile"] == profile),
                           key=lambda r: r["i"])
            for tier in tiers:
                summary[name+"/"+tier] = independent_result(group, tier, fixed)
                for r in group:
                    samples.append(dict(engine="ue", scene=name, tier=tier, task=r["i"],
                                        base_ms=r["base"]["ms"], opt_ms=r["opt"]["ms"],
                                        repeat_ms=r["repeat"]["ms"], order=r["order"],
                                        frames=[r["metrics"]], repeat=r["control"], pin_static=fixed))
    return dict(version=meta["ping"]["version"], modules=meta["modules"], protocol=meta["protocol"],
                cameras={name: camera_settings(meta[name]["camera"]) for name in names},
                transfer=transfer, groups=summary, samples=samples,
                eligible=not fixed and bool(transfer) and
                all(r["exact"] == r["n"] for r in transfer.values()) and
                all(r["speedup"] is not None for r in summary.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    result = audit(args.directory, args.workers)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps({k: v for k, v in result.items() if k != "samples"}, indent=2))
    sys.exit(0 if result["eligible"] else 1)
