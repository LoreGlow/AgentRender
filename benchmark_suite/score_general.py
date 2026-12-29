"""Score independent renders. Zero-change edits are retained and explicitly flagged."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from math import ceil
from statistics import median
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentrender.metrics import compute_image_metrics, evaluate_quality_tiers

TIERS = ("strict", "balanced", "relaxed")
CLASSES = ("Tier1_Strict1px", "Tier2_NearLossless", "Tier3_HighSpeedAI")


def accepted(metrics, grades):
    return {tier: bool(grades[tier]["pass"] and metrics["quality_tier"] in CLASSES[:i+1])
            for i, tier in enumerate(TIERS)}


def score(row):
    ue = "control" in row
    if ue:
        a, b = row["fast"], row["reference"]
        native = np.asarray(Image.open(b).convert("RGBA"), dtype=np.int16)
        pixels = np.fromfile(row["control"], dtype=np.uint8).reshape(native.shape)
        row["same_target_max"] = int(np.abs(native - pixels).max())
        row["native_std"] = round(float(native[:, :, :3].std()), 3)
        if "repeat" in row:
            repeat = compute_image_metrics(row["repeat"], b)
            row["repeat_metrics"] = repeat
            row["repeat_grades"] = evaluate_quality_tiers(repeat)
            row["repeat_accepted"] = accepted(repeat, row["repeat_grades"])
        metrics = compute_image_metrics(a, b)
    else:
        a, b = row["fast"]["file"], row["ref"]["file"]
        resp = row["fast"]["response"]
        metrics = compute_image_metrics(a, b, before_path=row["before"], roi=resp.get("roi"))
        for i, roi in enumerate(resp.get("rois", [])[1:], 2):
            extra = compute_image_metrics(a, b, roi=roi)
            metrics["regions"].update({f"tile{i}." + k: v for k, v in extra["regions"].items()})
        if "pixels" not in metrics.get("changed_region", {}):
            raise ValueError("Missing before/after measurement")
    grades = evaluate_quality_tiers(metrics)
    row["accepted"] = accepted(metrics, grades)
    return dict(**row, metrics=metrics, grades=grades)


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["scene"], r.get("tier", "native_views")].append(r)
    results = []
    for (scene, tier), group in groups.items():
        summary = dict(scene=scene, mode=tier, n=len(group))
        if tier == "native_views":
            batches = defaultdict(list)
            for r in group:
                batches[r["batch"]].append(r["index"])
            if not all(sorted(ix) == [0, 1, 2] for ix in batches.values()):
                raise ValueError("Incomplete view batch")
            summary["batches"] = len(batches)
            if "repeat_metrics" in group[0]:
                summary["native_repeat_passes"] = {
                    k: sum(r["repeat_accepted"][k] for r in group) for k in TIERS
                }
            summary["same_target_max"] = max(r["same_target_max"] for r in group)
            summary["min_native_std"] = min(r["native_std"] for r in group)
            ref, fast, serial = [median(r[k + "_batch_ms"] for r in group) / 3
                                 for k in ("native", "fast", "serial")]
            summary.update(serial_ms=round(serial, 3), serial_ratio=round(serial / fast, 3))
        else:
            changed = [r["metrics"]["changed_region"]["area_pct"] for r in group]
            summary["total_ratio"] = round(sum(r["ref"]["ms"] for r in group) /
                                           sum(r["fast"]["ms"] for r in group), 3)
            summary["p95_ms"] = {k: round(sorted(r[k]["ms"] for r in group)[ceil(.95*len(group))-1], 3)
                                 for k in ("ref", "fast")}
            summary["changed_pct"] = changed
            summary["promotions"] = [r["fast"]["response"].get("promotion_reason") for r in group]
            summary["valid_changes"] = sum(x > 0 for x in changed)
            summary["valid_passes"] = sum(r["accepted"][tier] and x > 0 for r, x in zip(group, changed))
            ref, fast = [median(r[k]["ms"] for r in group) for k in ("ref", "fast")]
        summary.update(reference_ms=round(ref, 3), candidate_ms=round(fast, 3), ratio=round(ref / fast, 3),
                       min_ssim=min(r["metrics"]["ssim"] for r in group),
                       max_rgba=max(r["metrics"]["rgba_max_abs_err"] for r in group),
                       passes={k: sum(r["accepted"][k] for r in group) for k in TIERS})
        results.append(summary)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folders", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [r for folder in args.folders for r in json.loads((folder / "timing.json").read_text())]
    with ProcessPoolExecutor(max_workers=3) as pool:
        graded = list(pool.map(score, rows))
    summary = summarize(graded)
    (args.out / "scores.json").write_text(json.dumps(graded, indent=1))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    for s in summary:
        print(s)
