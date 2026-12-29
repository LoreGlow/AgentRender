"""Select the lowest measured median within one NVIDIA benchmark run."""

from collections import defaultdict

_TIERS = ("strict", "balanced", "relaxed")
_CLASSES = ("Tier1_Strict1px", "Tier2_NearLossless", "Tier3_HighSpeedAI")


def select_profiles(summaries):
    """Group only comparable jobs. Missing or failed profiles have no recommendation."""
    groups = defaultdict(list)
    for row in summaries:
        name = row["label"]
        if name.endswith("_repeat"):
            continue
        if name.startswith(("batch_", "settled_")):
            task, fmt = "ue_batch4", "shm"
        else:
            fmt = name.rsplit("_", 1)[-1]
            if fmt not in ("shm", "png"):
                raise ValueError(f"Unknown benchmark output for {name}")
            if name.startswith(("fixed_", "static_")):
                task = "ue_single"
            elif name.startswith(("balanced_", "relaxed_")):
                task = "blender_edit"
            elif name.startswith("strict_"):
                task = "blender_full"
            else:
                raise ValueError(f"Unknown benchmark label {name}")
        groups[row["scene"], task, fmt].append(row)

    results = []
    for (scene, task, fmt), group in sorted(groups.items()):
        for rank, tier in enumerate(_TIERS):
            valid = []
            for row in group:
                name, n = row["label"], row["n"]
                if n < (20 if task == "ue_batch4" else 5):
                    continue
                if task == "ue_batch4" and n % 4:
                    continue
                if task.startswith("ue_"):
                    # Do not change the reference's show flags to qualify for a different tier.
                    strict = "strict" in name or name.startswith("settled_")
                    if strict != (tier == "strict"):
                        continue
                if task == "blender_edit":
                    if tier == "strict" or not row.get("pixels_min") or row["promoted"]:
                        continue
                    if tier == "balanced" and name.startswith("relaxed_"):
                        continue
                if row["passes"][tier] != n:
                    continue
                if sum(row["classifications"].get(c, 0) for c in _CLASSES[:rank + 1]) != n:
                    continue
                valid.append(row)
            best = min(valid, key=lambda x: x["test_ms"], default=None)
            pick = None
            if best is not None:
                pick = {k: best[k] for k in ("label", "n", "test_ms", "ref_ms", "speed")}
            results.append(dict(scene=scene, task=task, format=fmt, tier=tier, selected=pick))
    return results
