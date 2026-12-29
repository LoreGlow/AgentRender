"""Full-resolution UE camera batches. No editor-wide temporal or lighting overrides."""

import math


def validate_views(views, w, h):
    if not isinstance(views, list) or not 1 <= len(views) <= 8:
        raise ValueError("Expected a list of one to eight camera poses")
    if any(type(x) is not int or not 1 <= x <= 4096 for x in (w, h)) or w * h > 4096 * 2160:
        raise ValueError("Invalid capture dimensions")
    if len(views) * w * h * 4 > 128 * 1024 * 1024:
        raise ValueError("Split the batch into smaller requests (128 MiB limit)")
    result = []
    for v in views:
        if not isinstance(v, dict) or set(v) != {"location", "rotation", "fov"}:
            raise ValueError("Each view needs location, rotation and horizontal fov")
        loc, rot, fov = v["location"], v["rotation"], v["fov"]
        if any(not isinstance(a, (list, tuple)) or len(a) != 3 for a in (loc, rot)):
            raise ValueError("Expected XYZ and pitch/yaw/roll triples")
        if not all(type(x) in (int, float) and math.isfinite(x) and abs(x) < 1e12
                   for x in (*loc, *rot, fov)) or not 1 <= fov <= 175:
            raise ValueError("Invalid pose or field of view")
        result.append((tuple(loc), tuple(rot), fov))
    return result


def read_views(plugin, prepare, views, w, h, pointer):
    """Use both staging slots, draining the last partial pair for odd batches."""
    stride = w * h * 4
    for start in range(0, len(views), 2):
        pair = views[start:start + 2]
        for slot, view in enumerate(pair):
            if not plugin.enqueue_capture_and_copy(prepare(view), slot):
                raise RuntimeError("Could not enqueue view")
        for slot in range(len(pair)):
            if not plugin.resolve_readback_to_ptr(
                slot, w, h, pointer + (start + slot) * stride, stride, True
            ):
                raise RuntimeError("Could not resolve view")
