"""AgentRender v4.0: Audited AI-Native Multi-Tier & Apple Metal GPU Rendering Engine."""

__version__ = "4.0.0"

from .router import AgenticTierRouter, QualityMode, RenderDecision, RenderIntent, SceneSessionState, normalize_quality_mode
from .client import AgentRenderClient
from .harnesses import (
    CANONICAL_TOOLS,
    dispatch_tool_call,
    generate_harness_config,
    get_anthropic_tools,
    get_gemini_tools,
    get_mcp_tools,
    get_openai_tools,
)

__all__ = [
    "__version__",
    "AgenticTierRouter",
    "QualityMode",
    "normalize_quality_mode",
    "RenderDecision",
    "RenderIntent",
    "SceneSessionState",
    "AgentRenderClient",
    "CANONICAL_TOOLS",
    "get_mcp_tools",
    "get_openai_tools",
    "get_anthropic_tools",
    "get_gemini_tools",
    "dispatch_tool_call",
    "generate_harness_config",
]
