"""Score paired probe_cycles_work runs with the repository quality tiers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentrender.metrics import compute_image_metrics, evaluate_quality


def score(pair):
    folder, ref, result = pair
    tier, tag = ref["tier"], ref["tag"]
    name = f"{tier}_{tag}.npy"
    candidate = folder.with_name(folder.name[:-5]+"_opt")
    if (folder/name).samefile(candidate/name):
        raise ValueError("Shared source and candidate output")
    a, b = np.load(folder/name), np.load(candidate/name)
    work = ref["workload"]
    shape = (3 if tag == "animation" else 1, work["height"], work["width"], 4)
    if a.shape != shape or b.shape != shape or a.dtype != np.uint8 or b.dtype != np.uint8:
        raise ValueError(name)
    row = dict(scene=folder.name[:-5], tier=tier, tag=tag,
               base_ms=ref["ms"]+ref["edit_ms"], opt_ms=result["ms"]+result["edit_ms"],
               base_edit=ref["edit_ms"], opt_edit=result["edit_ms"],
               edits=result["edits"], omitted=result["omitted"], reason=result["reason"],
               workload=work, cuda_sha256={"base": ref["cuda_sha256"], "opt": result["cuda_sha256"]},
               frames=[])
    before = np.load(folder/f"{tier}_view3.npy")[0] if tag == "edit" else None
    with tempfile.TemporaryDirectory() as tmp:
        for baseline, optimized in zip(a, b):
            paths = [Path(tmp)/f"{i}.png" for i in range(3)]
            for path, frame in zip(paths, (optimized, baseline, before)):
                if frame is not None:
                    Image.fromarray(frame).save(path, compress_level=0)
            metrics = compute_image_metrics(*paths[:2], before_path=paths[2] if before is not None else None)
            row["frames"].append(dict(metrics=metrics, passed=evaluate_quality(metrics, tier)["pass"],
                                      std=float(baseline[..., :3].std())))
    return row


def pairs(parent):
    for folder in sorted(parent.glob("*_base")):
        def load(path):
            return [json.loads(line) for line in (path/"trace.jsonl").read_text().splitlines()]
        a, b = load(folder), load(folder.with_name(folder.name[:-5]+"_opt"))
        if len(a) != len(b) or not a:
            raise RuntimeError(f"Incomplete traces in {folder}")
        for x, y in zip(a, b):
            if any(x[k] != y[k] for k in ("tag", "tier", "edits", "workload")):
                raise RuntimeError(f"Mismatched tasks in {folder}")
            yield folder, x, y


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(score, pairs(args.directory)))
    (args.directory/"scores.json").write_text(json.dumps(results, indent=2))
