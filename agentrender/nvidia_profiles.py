"""Explicit Cycles edit policies. Quality is verified separately against reference frames."""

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
    if motion_blur:
        return "motion_blur"
    if scene.use_nodes and scene.render.use_compositing:
        return "compositor"
    if scene.cycles.use_denoising:
        return "denoiser"
    cam = scene.camera
    if not cam or cam.data.type != "PERSP" or cam.data.dof.use_dof:
        return "camera_effects"
    for name in targets:
        obj = objects.get(name)
        if not previous.get(name) or not obj or obj.type != "MESH":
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
