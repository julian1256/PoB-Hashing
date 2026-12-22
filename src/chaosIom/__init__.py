"""Core reusable module for the chaos-based IoM protection scheme."""

from .matcher import calculate_template_similarity
from .protection import ChaosBasedProtection
from .sliding_window import SlidingWindowMechanism

__all__ = [
    "ChaosBasedProtection",
    "SlidingWindowMechanism",
    "calculate_template_similarity",
]

