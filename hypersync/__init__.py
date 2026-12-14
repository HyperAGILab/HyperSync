"""HyperSync-420M: End-to-end 10ms multilingual polyphonic singing & speech forced aligner."""
from .api import AlignmentResult, DEFAULT_MODEL_REPO, HyperSync
from .exporters import format_ass, format_enhanced_lrc, format_json, format_srt, format_ttml
from .model import HyperSync420M

__version__ = "1.0.0"

__all__ = [
    "HyperSync",
    "HyperSync420M",
    "AlignmentResult",
    "DEFAULT_MODEL_REPO",
    "format_json",
    "format_enhanced_lrc",
    "format_ass",
    "format_ttml",
    "format_srt",
    "__version__",
]
