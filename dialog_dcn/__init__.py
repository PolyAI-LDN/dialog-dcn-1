"""Inference code for Dialog-DCN-1."""

import logging

from dialog_dcn.audio import SAMPLE_RATE, load_audio
from dialog_dcn.prompt import Message, Question

# Hugging Face repo ids. The W4A16 checkpoint has 4-bit weights, for GPUs with less memory.
MODEL = "PolyAI/Dialog-DCN-1-7B"
MODEL_W4A16 = "PolyAI/Dialog-DCN-1-7B-W4A16"

# Transformers' default Qwen2.5-Omni talker config fails its own token id check, so loading any Qwen2.5-Omni checkpoint
# warns about it. The talker isn't used here.
logging.getLogger("transformers.configuration_utils").addFilter(
    lambda record: "within the vocabulary (between 0 and 8447)" not in record.getMessage()
)

__all__ = ["MODEL", "MODEL_W4A16", "SAMPLE_RATE", "Message", "Question", "load_audio"]
