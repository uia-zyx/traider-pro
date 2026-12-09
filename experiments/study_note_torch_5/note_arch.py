"""Compatibility import for the original NoteTorch experiment modules."""
import sys

from traider.models.note import architecture

sys.modules[__name__] = architecture
