"""vLLM patch that builds the index tensors of the 7B's (Qwen2.5-Omni) audio encoder on the CPU.

transformers works out how to cut each audio item into the encoder's windows on the GPU, and every size it reads
back from there makes vLLM's engine wait for all the GPU work queued before it. vLLM already holds each item's length
on the CPU, so the same tensors are built there and handed to the encoder through the keyword arguments it accepts
for them. The encoder's output doesn't change.
"""

import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as hf


def indices(feature_lens: torch.Tensor, n_window: int) -> dict:
    """What the encoder derives from each item's mel frame count, as CPU tensors equal to transformers' own."""
    lens = feature_lens.detach().to(device="cpu", dtype=torch.long).flatten()
    span = n_window * 2
    # As transformers' chunk_and_pad_features, which can't be called for this alone: it also cuts the features.
    chunk_num = torch.ceil(lens / span).long()
    chunk_lengths = torch.full((int(chunk_num.sum()),), span, dtype=torch.long)
    tail = F.pad(chunk_num, (1, 0), value=-1).cumsum(0)[1:]
    chunk_lengths[tail] = lens % span
    chunk_lengths = torch.where(chunk_lengths == 0, span, chunk_lengths)
    cu_seqlens = hf.get_audio_cu_seqlens(chunk_lengths)
    return {
        "chunk_lengths": chunk_lengths,
        "valid_indices": hf.get_valid_indices(chunk_lengths),
        "pool_indices": hf.get_pool_indices(lens),
        "cu_seqlens": cu_seqlens,
        "max_seqlen": int((cu_seqlens[1:] - cu_seqlens[:-1]).max()),
    }


def encode(audio_tower: nn.Module, input_features: torch.Tensor, feature_lens: torch.Tensor, to_device) -> tuple:
    """The encoder's output, one tensor per item. `feature_lens` is on the CPU; `to_device` moves a CPU tensor to
    the encoder's device without waiting on it."""
    index = indices(feature_lens, audio_tower.n_window)
    chunks = input_features.T.split(index["chunk_lengths"].tolist(), dim=0)
    padded = nn.utils.rnn.pad_sequence(chunks, batch_first=True).transpose(1, 2)
    # flash_attn needs the boundaries on the GPU. Without it the encoder only reads them as a list, which is free
    # on the CPU and a wait in every layer on the GPU.
    flash = hf.is_flash_attention_requested(audio_tower.config)
    out = audio_tower(
        input_features.to(audio_tower.dtype),
        feature_lens=feature_lens,
        padded_feature=padded,
        chunk_lengths=to_device(index["chunk_lengths"]),
        valid_indices=to_device(index["valid_indices"]),
        pool_indices=to_device(index["pool_indices"]),
        cu_seqlens=to_device(index["cu_seqlens"]) if flash else index["cu_seqlens"],
        max_seqlen=index["max_seqlen"],
    )
    _, output_lengths = audio_tower._get_feat_extract_output_lengths(feature_lens.detach().to("cpu").flatten())
    return out.last_hidden_state.split(output_lengths.tolist())


def install() -> None:
    # Older transformers build these tensors inside the encoder and take no keyword arguments for them.
    if not hasattr(hf, "get_pool_indices"):
        return
    from vllm.model_executor.models import qwen2_5_omni_thinker

    def _process_audio_input(self, audio_input) -> tuple:
        features = audio_input["input_features"]
        return encode(
            self.audio_tower,
            features,
            audio_input["audio_feature_lengths"],
            lambda t: qwen2_5_omni_thinker.async_tensor_h2d(t, features.device),
        )

    qwen2_5_omni_thinker.Qwen2_5OmniThinkerForConditionalGeneration._process_audio_input = _process_audio_input
