"""
Agentic Tier Auto-Router (v6.1 — 3-Tier Quality-Stratified Engine)
==================================================================
Maps agent intent + session state + explicit 3-tier `quality_mode` -> optimal rendering tier:
  - `strict_1px`    (Mode 1): Bit-exact / <=1 LSB per-pixel lossless (max_abs_err <= 1/255).
                              Disables ROI approximation & adaptive sampling; accelerates strictly
                              via persistent GPU, Zero-RNA-Dirty, C++ RHI NEON readback, fast PNG/SHM.
  - `near_lossless` (Mode 2, alias `strict`): Un-diluted Changed-Region PSNR >= 35 dB & SSIM >= 0.985.
                              Uses full-sample Strict ROI (shadow cone + Collection Instances +
                              planar reflections) when local area <= 45%; otherwise full frame.
  - `fast_ai`       (Mode 3, alias `fast`): High-speed AI exploration (PSNR >= 30 dB, SSIM >= 0.92).
                              Uses aggressive ROI (<=65%), variance-adaptive full-frame sampling,
                              or UE5 Tier-2 / Lanczos3 upsampling.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Set, Tuple


class QualityMode(str, Enum):
    STRICT_1PX = "strict_1px"
    NEAR_LOSSLESS = "near_lossless"
    FAST_AI = "fast_ai"


def normalize_quality_mode(mode: Optional[str]) -> str:
    if not mode:
        return QualityMode.NEAR_LOSSLESS.value
    m = str(mode).strip().lower()
    if m in ("strict_1px", "1px", "bit_exact", "lossless"):
        return QualityMode.STRICT_1PX.value
    if m in ("near_lossless", "strict"):
        return QualityMode.NEAR_LOSSLESS.value
    if m in ("fast_ai", "fast", "perceptual"):
        return QualityMode.FAST_AI.value
    return m


class RenderIntent(str, Enum):
    SPATIAL_VERIFY = "spatial_verify"   # Zero-pixel 3D raycast grounding, occlusion & collision check
    FRAMING_CHECK = "framing_check"     # Sub-12ms Metal Hardware RT or isolated Workbench framing check
    LOCAL_EDIT = "local_edit"           # Localized object transform or isolated material edit
    GLOBAL_EDIT = "global_edit"         # World/HDRI/light/camera change requiring full frame
    FINAL_RENDER = "final_render"       # Production output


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
    """Policy router mapping agent intent + dirty scene state + 3-tier quality_mode -> optimal render tier."""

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
                reason=f"Camera/framing check routed to isolated {tier} hardware/viewport preview.",
                update_cache=False,
            )

        norm_q = normalize_quality_mode(quality_mode) if quality_mode is not None else None
        cached_norm_q = normalize_quality_mode(state.cached_quality_mode) if state.cached_quality_mode is not None else None

        # Mode 1 (`strict_1px`): NEVER use ROI or perceptual approximation — always full-frame <=1px exact!
        if norm_q == QualityMode.STRICT_1PX.value:
            return RenderDecision(
                tier="cycles_opt",
                reason="Mode 1 (strict_1px): full-frame bit-exact / <=1px lossless pipeline (no ROI approximation).",
                update_cache=True,
            )

        if intent in (RenderIntent.FINAL_RENDER, RenderIntent.GLOBAL_EDIT):
            return RenderDecision(
                tier="cycles_opt",
                reason=f"Final or global edit ({norm_q or 'near_lossless'}) requires full-frame GPU path tracing.",
                update_cache=True,
            )

        # LOCAL_EDIT: check client-side cache invariants first (server also enforces authoritative validation!)
        eff_thresh = 0.65 if norm_q == QualityMode.FAST_AI.value else self.roi_area_threshold
        res_ok = (target_res is None or state.cached_res == (0, 0) or state.cached_res == target_res)
        frame_ok = (target_frame is None or state.cached_frame is None or state.cached_frame == target_frame)
        qmode_ok = (norm_q is None or cached_norm_q is None or cached_norm_q == norm_q)
        samples_ok = (target_samples is None or state.cached_samples is None or state.cached_samples == target_samples)
        area_ok = (estimated_roi_area is None or estimated_roi_area <= eff_thresh)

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
                reason=f"Localized edit ({norm_q or 'near_lossless'}, {len(state.dirty_objects)} dirty objs, area={area_str}) routed to Dirty-ROI.",
                update_cache=True,
            )

        return RenderDecision(
            tier="cycles_opt",
            reason="Cache missing, resolution/frame/mode changed, camera/global light dirty, or ROI exceeds threshold; rendering full frame.",
            update_cache=True,
        )
