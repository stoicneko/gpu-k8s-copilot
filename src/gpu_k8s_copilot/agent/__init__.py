"""AI Copilot agent loop and OpenAI-compatible client abstractions."""

from gpu_k8s_copilot.agent.copilot import (
    CopilotResult,
    LLMClient,
    LLMResponse,
    OpenAICompatibleClient,
    OpsCopilot,
    ToolCallRequest,
    TraceStep,
)

__all__ = [
    "CopilotResult",
    "LLMClient",
    "LLMResponse",
    "OpenAICompatibleClient",
    "OpsCopilot",
    "ToolCallRequest",
    "TraceStep",
]
