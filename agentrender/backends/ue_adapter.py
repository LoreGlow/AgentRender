"""
AgentRender — Unreal Engine 5.8 / 5.9 Dual-Tier Headless & MCP Adapter
======================================================================
Generates AI-optimized UE5 Engine.ini profiles (Draft vs Final) and provides
a unified Python interface to UE 5.8/5.9's native ModelContextProtocol server
and headless `-game` / `-run=pythonscript` execution.
"""
import os
import subprocess
from dataclasses import dataclass
from typing import Dict, List


UE_DRAFT_CVARS: Dict[str, str] = {
    "r.DynamicGlobalIlluminationMethod": "1",
    "r.ReflectionMethod": "1",
    "r.GenerateMeshDistanceFields": "True",
    "r.Lumen.HardwareRayTracing": "False",
    "r.Lumen.ScreenProbeGather.DownsampleFactor": "32",
    "r.Shadow.Virtual.Enable": "0",
    "r.ScreenPercentage": "65",
    "r.AntiAliasingMethod": "4",  # TSR
    "r.VolumetricFog": "0",
    "r.MotionBlurQuality": "0",
}

UE_FINAL_CVARS: Dict[str, str] = {
    "r.DynamicGlobalIlluminationMethod": "1",
    "r.ReflectionMethod": "1",
    "r.GenerateMeshDistanceFields": "True",
    "r.Lumen.HardwareRayTracing": "False",
    "r.Lumen.ScreenProbeGather.DownsampleFactor": "16",
    "r.Shadow.Virtual.Enable": "1",
    "r.ScreenPercentage": "100",
    "r.AntiAliasingMethod": "4",  # TSR
    "r.VolumetricFog": "1",
    "r.MotionBlurQuality": "3",
}


@dataclass
class UEBackendConfig:
    editor_bin: str
    uproject_path: str
    mcp_port: int = 8000


class UnrealEngineAdapter:
    """Manages AI-native stripped plugin config & headless Draft/Final UE5 presets."""

    def __init__(self, cfg: UEBackendConfig):
        self.cfg = cfg

    def write_renderer_profile(self, profile: str = "draft") -> str:
        """Write an AI-optimized Config/AgentRenderProfile.ini without touching UE binaries."""
        cvars = UE_DRAFT_CVARS if profile == "draft" else UE_FINAL_CVARS
        proj_dir = os.path.dirname(os.path.abspath(self.cfg.uproject_path))
        cfg_dir = os.path.join(proj_dir, "Config")
        os.makedirs(cfg_dir, exist_ok=True)
        out_ini = os.path.join(cfg_dir, f"AgentRender_{profile}.ini")
        lines = ["[/Script/Engine.RendererSettings]"]
        for k, v in cvars.items():
            lines.append(f"{k}={v}")
        lines.append("")
        lines.append("[/Script/ModelContextProtocol.ModelContextProtocolSettings]")
        lines.append("bAutoStartServer=true")
        lines.append(f"ServerPort={self.cfg.mcp_port}")
        with open(out_ini, "w") as f:
            f.write("\n".join(lines) + "\n")
        return out_ini

    def build_headless_command(self, python_script: str) -> List[str]:
        return [
            self.cfg.editor_bin,
            self.cfg.uproject_path,
            "-run=pythonscript",
            f"-script={python_script}",
            "-unattended",
            "-nopause",
            "-stdout",
        ]

    def run_headless_script(self, python_script: str, timeout: int = 180) -> subprocess.CompletedProcess:
        cmd = self.build_headless_command(python_script)
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
