"""Model access through adapters: agents see only `ModelAdapter`, `Prompt` and `ModelUsage`."""

from underwriting.models.base import ModelAdapter, ModelUsage, Prompt, UsageSink
from underwriting.models.foundry import build_model_adapter

__all__ = ["ModelAdapter", "ModelUsage", "Prompt", "UsageSink", "build_model_adapter"]
