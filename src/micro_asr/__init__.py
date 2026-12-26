"""micro-asr public package.

The core text helpers have no third-party dependencies. Training modules import
PyTorch lazily when they are used, so dataset preparation and text normalization
remain usable on small machines without installing a framework.
"""

from .text import normalize_text, restore_punctuation

__all__ = ["normalize_text", "restore_punctuation"]
