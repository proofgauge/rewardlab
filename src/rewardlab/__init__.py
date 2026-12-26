"""rewardlab: AI alignment laboratory for RLVR, reward hacking, Goodhart over-optimization and model collapse."""

from .presets import PRESET_KEYS, PRESET_LIST, Preset, get_preset, list_presets
from .rl import RunResult, capture_probability, simulate, telemetry

__version__ = "1.0.0"

__all__ = [
    "PRESET_KEYS",
    "PRESET_LIST",
    "Preset",
    "RunResult",
    "__version__",
    "capture_probability",
    "get_preset",
    "list_presets",
    "simulate",
    "telemetry",
]
