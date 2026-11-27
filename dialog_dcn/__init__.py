"""Inference code for Dialog-DCN-1."""

from dialog_dcn.audio import SAMPLE_RATE, load_audio
from dialog_dcn.prompt import Message, Question

# Hugging Face repo ids. The W4A16 checkpoint has 4-bit weights, for GPUs with less memory.
MODEL = "PolyAI/Dialog-DCN-1-7B"
MODEL_W4A16 = "PolyAI/Dialog-DCN-1-7B-W4A16"

__all__ = ["MODEL", "MODEL_W4A16", "SAMPLE_RATE", "Message", "Question", "load_audio"]
