"""Score full frames and all ROI tiles, including tiles the visibility policy skipped."""

import argparse
import collections
import concurrent.futures
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentrender.metrics import compute_image_metrics, evaluate_quality_tiers
from agentrender.nvidia_selection import select_profiles


def score(r):
    a, b = r["a"]["file"], r["b"]["file"]
    resp = r["a"]["resp"]
    metrics = compute_image_metrics(a, b, roi=resp.get("roi"), before_path=r["before"])
    for i, roi in enumerate(resp.get("rois", [])[1:], 2):
        extra = compute_image_metrics(a, b, roi=roi)
        metrics["regions"].update({f"tile{i}." + k: v for k, v in extra["regions"].items()})
    if r["before"] and not metrics.get("changed_region", {}).get("pixels"):
        raise ValueError("Edit has no visible change")
    return dict(**r, metrics=metrics, grades=evaluate_quality_tiers(metrics))


def summarize(rows):
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["scene"], r["label"]].append(r)
    summary = []
    for (scene, label), group in groups.items():
        t = {k: statistics.median(r[k]["wall_ms"] for r in group) for k in ("a", "b")}
        m = [r["metrics"] for r in group]
        if "batch" in group[0]:
            phases = collections.defaultdict(list)
            for r in group:
                phases[r["batch"]].append(r["phase"])
            if any(sorted(ix) != [0, 1, 2, 3] for ix in phases.values()):
                raise ValueError("Incomplete capture cycle")
        item = dict(
            scene=scene,
            label=label,
            n=len(group),
            ref_ms=round(t["b"], 3),
            test_ms=round(t["a"], 3),
            speed=round(t["b"] / t["a"], 3),
            passes={
                k: sum(r["grades"][k]["pass"] is True for r in group)
                for k in ("strict", "balanced", "relaxed")
            },
            min_ssim=min(x["ssim"] for x in m),
            min_psnr=min(x["psnr_db"] for x in m),
            max_rgba=max(x["rgba_max_abs_err"] for x in m),
            classifications=dict(collections.Counter(x["quality_tier"] for x in m)),
            promoted=sum(bool(r["a"]["resp"].get("roi_promoted_to_full")) for r in group),
        )
        if group[0]["before"]:
            ch = [x["changed_region"] for x in m]
            item.update(
                pixels_min=min(x["pixels"] for x in ch),
                changed_psnr_min=min(x["psnr_db"] for x in ch),
                changed_ssim_min=min(x["ssim"] for x in ch),
                changed_mae_max=max(x["mae"] for x in ch),
            )
        summary.append(item)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or args.folder
    out.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(score, json.loads((args.folder / "timing.json").read_text())))
    (out / "scores.json").write_text(json.dumps(rows, indent=1))
    summary = summarize(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "recommended.json").write_text(json.dumps(select_profiles(summary), indent=1))
