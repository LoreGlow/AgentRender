"""
Agentic Tier Auto-Router (v4.0)
===============================
Maps agent intent + session state -> optimal rendering tier while strictly tracking
resolution, frame, quality_mode (`strict` vs `fast`), camera, and global lighting validity.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Set, Tuple


class RenderIntent(str, Enum):
    SPATIAL_VERIFY = "spatial_verify"   # Zero-pixel 3D raycast grounding, occlusion & collision check
    FRAMING_CHECK = "framing_check"     # Sub-12ms Metal Hardware RT or isolated Workbench framing check
    LOCAL_EDIT = "local_edit"           # Localized object transform or isolated material edit
    GLOBAL_EDIT = "global_edit"         # World/HDRI/light/camera change requiring full frame
    FINAL_RENDER = "final_render"       # Production output (`strict` unbiased default)


@dataclass
class SceneSessionState:
    has_cached_frame: bool = False
    cached_res: Tuple[int, int] = (0, 0)
    cached_frame: Optional[int] = None
    cached_quality_mode: Optional[str] = None
    cached_samples: Optional[int] = None
    camera_dirty: bool = False
    global_light_dirty: bool = False
    dirty_objects: Set[str] = field(default_factory=set)
    last_roi_area_frac: float = 0.0


@dataclass
class RenderDecision:
    tier: str                           # "semantic" | "metal_rt" | "workbench" | "cycles_roi" | "cycles_opt"
    reason: str
    update_cache: bool = False


class AgenticTierRouter:
    """Policy router mapping agent intent + dirty scene state -> optimal render tier."""

    def __init__(self, roi_area_threshold: float = 0.45):
        self.roi_area_threshold = roi_area_threshold

    def route(
        self,
        intent: RenderIntent,
        state: SceneSessionState,
        estimated_roi_area: Optional[float] = None,
        target_res: Optional[Tuple[int, int]] = None,
        target_frame: Optional[int] = None,
        quality_mode: Optional[str] = None,
        target_samples: Optional[int] = None,
        prefer_metal_rt: bool = False,
    ) -> RenderDecision:
        if intent == RenderIntent.SPATIAL_VERIFY:
            return RenderDecision(
                tier="semantic",
                reason="Spatial/grounding/occlusion query answered via zero-pixel 3D raycast & world bbox.",
                update_cache=False,
            )

        if intent == RenderIntent.FRAMING_CHECK:
            tier = "metal_rt" if prefer_metal_rt else "workbench"
            return RenderDecision(
                tier=tier,
                reason=f"Camera/framing check routed to isolated {tier} preview.",
                update_cache=False,
            )

        if intent in (RenderIntent.FINAL_RENDER, RenderIntent.GLOBAL_EDIT):
            return RenderDecision(
                tier="cycles_opt",
                reason="Final or global edit requires full-frame GPU path tracing.",
                update_cache=True,
            )

        # LOCAL_EDIT: check client-side cache invariants first (server also enforces authoritative validation!)
        res_ok = (target_res is None or state.cached_res == (0, 0) or state.cached_res == target_res)
        frame_ok = (target_frame is None or state.cached_frame is None or state.cached_frame == target_frame)
        qmode_ok = (quality_mode is None or state.cached_quality_mode is None or state.cached_quality_mode == quality_mode)
        samples_ok = (target_samples is None or state.cached_samples is None or state.cached_samples == target_samples)
        area_ok = (estimated_roi_area is None or estimated_roi_area <= self.roi_area_threshold)

        if (
            state.has_cached_frame
            and not state.camera_dirty
            and not state.global_light_dirty
            and len(state.dirty_objects) > 0
            and res_ok
            and frame_ok
            and qmode_ok
            and samples_ok
            and area_ok
        ):
            area_str = f"{estimated_roi_area:.2f}" if estimated_roi_area is not None else "server-computed"
            return RenderDecision(
                tier="cycles_roi",
                reason=f"Localized edit ({len(state.dirty_objects)} dirty objs, area={area_str}) routed to Dirty-ROI Cycles.",
                update_cache=True,
            )

        return RenderDecision(
            tier="cycles_opt",
            reason="Cache missing, resolution/frame/mode changed, camera/global light dirty, or ROI exceeds threshold; rendering full frame.",
            update_cache=True,
        )
