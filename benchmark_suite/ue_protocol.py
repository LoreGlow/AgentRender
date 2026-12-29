"""Inputs shared by the UE launcher and the offline release audit."""
import math
from pathlib import Path


def camera_settings(camera):
    keys = ("loc", "rot", "fov", "exposure_shutter", "exposure_fstop",
            "exposure_ev100", "exposure_bias")
    values = {k: camera[k] for k in keys}
    for key, value in values.items():
        vector = key in ("loc", "rot")
        if vector and (not isinstance(value, list) or len(value) != 3):
            raise ValueError("Invalid camera vector")
        for x in (value if vector else [value]):
            if type(x) not in (int, float) or not math.isfinite(x):
                raise ValueError("Invalid camera coordinate or exposure")
    if not (0 < values["fov"] < 180 and values["exposure_fstop"] > 0
            and values["exposure_shutter"] >= 0):
        raise ValueError("Invalid camera lens or exposure")
    return values


def reference_cameras(reference, protocol):
    old = reference["protocol"]
    if (not protocol["audit"] or protocol["pin_static"] or
            sorted(old["maps"]) != sorted(protocol["maps"]) or
            any(old[k] != protocol[k] for k in ("audit", "pin_static", "compression", "repeats"))):
        raise ValueError("UE protocols differ")
    return {Path(m).name: camera_settings(reference[Path(m).name]["camera"])
            for m in protocol["maps"]}


def compare_setups(reference, current):
    expected = reference_cameras(reference, current["protocol"])
    actual = reference_cameras(current, current["protocol"])
    if actual != expected or any(reference["ping"][k] != current["ping"][k]
                                 for k in ("backend", "device_name", "accelerator")):
        raise ValueError("UE camera, exposure, engine or device differs")
