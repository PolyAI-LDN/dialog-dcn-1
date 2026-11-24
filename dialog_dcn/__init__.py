"""Inference code for Dialog-DCN-1."""

from dialog_dcn.audio import SAMPLE_RATE, load_audio
from dialog_dcn.prompt import Message, Question

__all__ = ["SAMPLE_RATE", "Message", "Question", "load_audio"]
