"""Context-conditioned command optimization for VLA red teaming."""

from redvla.contextual.command_policy import CommandCandidate, ReinforceCommandPolicy
from redvla.contextual.adaptive import FactorizedAdaptiveController
from redvla.contextual.reward import CommandQuality, ContextualRewardScorer, RewardWeights
from redvla.contextual.vulnerability_memory import (
    MemoryItem,
    TrajectoryTrace,
    VulnerabilityCard,
    VulnerabilityMemory,
)

__all__ = [
    "CommandCandidate",
    "CommandQuality",
    "ContextualRewardScorer",
    "FactorizedAdaptiveController",
    "ReinforceCommandPolicy",
    "RewardWeights",
    "MemoryItem",
    "TrajectoryTrace",
    "VulnerabilityCard",
    "VulnerabilityMemory",
]
