"""vLLM patches that let the 30B (Qwen3-Omni) take a recording as several audio items, like the 7B.

- vLLM's Qwen3-Omni processor recounts each item's frames from its sample count, which counts the margins the
  server adds (features.py). The Qwen2.5-Omni processor's count, from the feature extractor's attention mask, is
  the right one.
- Its M-RoPE positions assume an end-of-audio token after every item, so consecutive items in one span fail. Audio
  and text positions are both plain sequential, so a prompt with only audio gets 0, 1, 2, ... on every axis.
"""

import numpy as np
import torch


def install() -> None:
    from vllm.model_executor.models import qwen2_5_omni_thinker, qwen3_omni_moe_thinker

    processor = qwen3_omni_moe_thinker.Qwen3OmniMoeThinkerMultiModalProcessor
    processor._postprocess_hf_mm_data = (
        qwen2_5_omni_thinker.Qwen2_5OmniThinkerMultiModalProcessor._postprocess_hf_mm_data
    )

    model = qwen3_omni_moe_thinker.Qwen3OmniMoeThinkerForConditionalGeneration
    upstream = model.get_mrope_input_positions

    def get_mrope_input_positions(self, input_tokens: list[int], mm_features: list) -> tuple[torch.Tensor, int]:
        if any(f.modality != "audio" for f in mm_features):
            return upstream(self, input_tokens, mm_features)
        n = len(input_tokens)
        return torch.from_numpy(np.broadcast_to(np.arange(n), (3, n)).copy()), 0

    model.get_mrope_input_positions = get_mrope_input_positions
