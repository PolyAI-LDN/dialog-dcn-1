"""The CPU-built index tensors must equal transformers' own, and the encoder's output must not change by a bit.

Run with `uv run --with pytest pytest tests`.
"""

import random

import pytest
import torch
from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as hf
from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import Qwen2_5OmniAudioEncoderConfig

from dialog_dcn import qwen2_5

N_WINDOW, MEL_BINS = 50, 8


def clip_lengths(seed: int) -> torch.Tensor:
    rng = random.Random(seed)
    # Whole windows, a one-frame tail, one short item and mixes: the tail is where an off-by-one would hide.
    shapes = [[200], [199], [201], [1], [100, 300, 50], [rng.randint(1, 3000) for _ in range(rng.randint(1, 12))]]
    return torch.tensor(shapes[seed % len(shapes)])


@pytest.mark.parametrize("seed", range(24))
def test_indices_equal_transformers(seed: int) -> None:
    lens = clip_lengths(seed)
    _, chunk_lengths = hf.chunk_and_pad_features(torch.randn(MEL_BINS, int(lens.sum())), lens, N_WINDOW)
    cu_seqlens = hf.get_audio_cu_seqlens(chunk_lengths)

    index = qwen2_5.indices(lens, N_WINDOW)

    assert torch.equal(index["chunk_lengths"], chunk_lengths)
    assert torch.equal(index["valid_indices"], hf.get_valid_indices(chunk_lengths))
    assert torch.equal(index["pool_indices"], hf.get_pool_indices(lens))
    assert torch.equal(index["cu_seqlens"], cu_seqlens)
    assert index["max_seqlen"] == int((cu_seqlens[1:] - cu_seqlens[:-1]).max())


@pytest.mark.parametrize("seed", range(12))
def test_encoder_output_is_unchanged(seed: int) -> None:
    torch.manual_seed(0)
    config = Qwen2_5OmniAudioEncoderConfig(
        num_mel_bins=MEL_BINS,
        d_model=32,
        encoder_layers=2,
        encoder_attention_heads=4,
        encoder_ffn_dim=64,
        output_dim=16,
        n_window=N_WINDOW,
    )
    tower = hf.Qwen2_5OmniAudioEncoder(config).eval()
    lens = clip_lengths(seed)
    features = torch.randn(MEL_BINS, int(lens.sum()))
    with torch.no_grad():
        stock = tower(features, feature_lens=lens).last_hidden_state
        pieces = qwen2_5.encode(tower, features, lens, lambda t: t)

    assert torch.equal(torch.cat(pieces), stock)
