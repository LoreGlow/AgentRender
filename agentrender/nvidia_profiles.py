"""Explicit Cycles edit policies. Quality is verified separately against reference frames."""

from contextlib import contextmanager
from dataclasses import dataclass


@dataclass(frozen=True)
class EditProfile:
    tier: str
    policy: str
    samples: int

    @classmethod
    def parse(cls, req, full_samples):
        if type(full_samples) is not int or full_samples < 1:
            raise ValueError("Expected a positive full-frame sample budget")
        tier = req.get("nvidia_tier")
        if tier not in ("strict", "balanced", "relaxed"):
            raise ValueError("nvidia_tier must be strict, balanced or relaxed")
        policy = req.get("nvidia_roi_policy", "safe" if tier == "strict" else "auto")
        if policy not in ("auto", "safe", "crop", "visible", "mixed"):
            raise ValueError("Expected auto, safe, crop, visible or mixed ROI policy")
        spp = req.get("nvidia_patch_samples", full_samples)
        if type(spp) is not int or not 1 <= spp <= full_samples:
            raise ValueError("Patch sample limit must be a positive integer within the full budget")
        if tier != "relaxed" and spp != full_samples:
            raise ValueError("Only relaxed may lower the patch budget")
        if tier == "strict" and policy != "safe":
            raise ValueError("Strict requires native full-frame output")
        if req.get("nvidia_preview_scale", 1) != 1:
            raise ValueError("Tier profiles require native resolution")
        return cls(tier, policy, spp)

    def plan(self, hidden, compositor):
        """One operation per projected tile. Never skip every tile."""
        partial = any(hidden) and not all(hidden)
        actions = []
        for blocked in hidden:
            if blocked and partial and self.policy == "visible":
                actions.append("skip")
            elif (
                not compositor
                or self.policy == "crop"
                or (self.policy in ("mixed", "visible") and not blocked)
            ):
                actions.append("crop")
            else:
                actions.append("full_canvas")
        return actions


def auto_full_reason(scene, objects, targets, previous, motion_blur):
    """Default to a fresh frame unless a transform is confined to camera rays.

    No scene names, learned masks or output from previous benchmarking runs.
    Even on the local path, callers must validate nonstandard dependencies.
    """
    reason = scene_full_reason(scene, motion_blur)
    if reason:
        return reason
    for name in targets:
        if not previous.get(name):
            return "unbounded_edit"
        reason = object_full_reason(objects.get(name))
        if reason:
            return reason
    return None


def scene_full_reason(scene, motion_blur):
    if motion_blur:
        return "motion_blur"
    if scene.use_nodes and scene.render.use_compositing:
        return "compositor"
    if scene.cycles.use_denoising:
        return "denoiser"
    cam = scene.camera
    if not cam or cam.data.type != "PERSP" or cam.data.dof.use_dof:
        return "camera_effects"
    return None


def object_full_reason(obj):
    if not obj or obj.type != "MESH":
        return "unbounded_edit"
    if (obj.children or obj.constraints or obj.modifiers or obj.is_instancer or
            obj.animation_data or obj.data.users > 1 or len(obj.users_collection) != 1):
        return "dependent_geometry"
    if any(getattr(obj, "visible_" + ray, True)
           for ray in ("shadow", "diffuse", "glossy", "transmission", "volume_scatter")):
        return "secondary_rays"
    # Emission can change light sampling even when an object appears camera-only.
    if any(slot.material and slot.material.use_nodes for slot in obj.material_slots):
        return "unverified_shader"
    return None


# Explicit allowlist. Never change depth, vector/motion, denoising, custom AOVs,
# cryptomatte or shadow catcher settings.
_AUX_PASSES = (
    "ambient_occlusion", "diffuse_color", "diffuse_direct", "diffuse_indirect",
    "emit", "environment", "glossy_color", "glossy_direct", "glossy_indirect",
    "normal", "object_index", "material_index", "transmission_color",
    "transmission_direct", "transmission_indirect", "uv", "mist",
)


def _static_outputs(animation):
    if not animation:
        return True
    if animation.nla_tracks or animation.drivers:
        return False
    action = animation.action
    if not action:
        return True
    # Legacy fcurves only expose the first slot on layered actions.
    if len(getattr(action, "slots", ())) > 1 or not hasattr(action, "fcurves"):
        return False
    return all(curve.data_path.startswith(("cycles.", "world.", "view_settings."))
               for curve in action.fcurves)


@contextmanager
def combined_only(scene, enabled):
    """Temporarily omit unused Cycles outputs for a single RGB(A) job."""
    changed = []
    try:
        if (enabled and not (scene.use_nodes and scene.render.use_compositing)
                and not scene.render.use_multiview and not scene.render.use_freestyle
                and not (scene.render.use_sequencer and scene.sequence_editor
                         and getattr(scene.sequence_editor, "strips", True))
                and not scene.library and _static_outputs(scene.animation_data)):
            for layer in scene.view_layers:
                if not layer.use or not layer.use_pass_combined:
                    continue
                for suffix in _AUX_PASSES:
                    key = "use_pass_" + suffix
                    if getattr(layer, key, False) and not layer.is_property_readonly(key):
                        changed.append((layer, key))
                        setattr(layer, key, False)
        yield len(changed)
    finally:
        for layer, key in reversed(changed):
            setattr(layer, key, True)


def pixel_border(roi, width, height):
    """Convert integer pixel boundaries to Blender's normalized float32 RNA.

    Blender truncates after multiplying by the resolution. Round the stored
    fraction upward only where float32 would move an edge to the prior pixel.
    Keep the original ROI for the compositor and for external coordinates.
    """
    import numpy as np

    def edge(value, size):
        pixel = round(value * size)
        ratio = pixel / size
        stored = np.float32(ratio)
        if float(stored) < ratio:
            stored = np.nextafter(stored, np.float32(1.0))
        return float(stored)

    return tuple(edge(v, n) for v, n in zip(roi, (width, height, width, height)))
