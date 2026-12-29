"""Transform batch shared by editor daemons and agent clients."""
import math


def validate_transforms(edits):
    if not isinstance(edits, list) or not 1 <= len(edits) <= 512:
        raise ValueError("Expected 1 to 512 transforms")
    offsets = {"dx", "dy", "dz"}
    vectors = {"location", "rotation_deg", "scale"}

    def number(x):
        return type(x) in (float, int) and abs(x) <= 1e12 and math.isfinite(x)

    for edit in edits:
        if (not isinstance(edit, dict) or not isinstance(edit.get("obj"), str)
                or not edit["obj"] or len(edit["obj"]) > 1024 or "\0" in edit["obj"]):
            raise ValueError("Expected object name")
        keys = set(edit) - {"obj"}
        if not keys or keys - offsets - vectors:
            raise ValueError("Expected transform fields only")
        if "location" in keys and keys & offsets:
            raise ValueError("Specify either location or offsets")
        for k in keys & offsets:
            if not number(edit[k]):
                raise ValueError("Expected finite numeric offset")
        for k in keys & vectors:
            v = edit[k]
            if not isinstance(v, (list, tuple)) or len(v) != 3 or not all(number(x) for x in v):
                raise ValueError("Expected finite numeric triples")
    return edits


def validate_animation(req):
    values = [req.get(k) for k in ("frame_start", "frames", "w", "h", "samples")]
    if not all(type(v) is int for v in values):
        raise ValueError("Animation parameters must be integers")
    first, count, w, h, samples = values
    if not 1 <= count <= 8 or first < 0 or first + count - 1 > 1048574:
        raise ValueError("Expected 1–8 consecutive nonnegative Blender frames")
    if not (4 <= w <= 4096 and 4 <= h <= 4096 and w*h*count*4 <= 128*1024*1024):
        raise ValueError("Invalid animation dimensions or more than 128 MiB")
    tier = req.get("tier")
    if tier not in ("strict", "balanced", "relaxed") or not 1 <= samples <= 16777216:
        raise ValueError("Invalid quality or sample budget")
    return first, count, w, h, samples, tier


def validate_checks(checks):
    """Validate the complete request before resolving actors or applying edits."""
    if not isinstance(checks, list) or not 1 <= len(checks) <= 512:
        raise ValueError("Expected 1 to 512 spatial queries")
    for item in checks:
        if (not isinstance(item, dict) or "obj" not in item or set(item) - {"obj", "support"}
                or any(not isinstance(v, str) or not v or len(v) > 1024 or "\0" in v
                       for v in item.values())):
            raise ValueError("Expected object name and optional support name")
    return checks


def validate_exposures(req):
    values = req.get("exposures")
    if (not isinstance(values, list) or not 1 <= len(values) <= 8
            or any(type(v) not in (int, float) or not -32 <= v <= 32 for v in values)):
        raise ValueError("Expected 1–8 finite Blender exposure settings in [-32, 32]")
    _, count, w, h, samples, tier = validate_animation(dict(req, frame_start=0, frames=len(values)))
    return values, count, w, h, samples, tier
