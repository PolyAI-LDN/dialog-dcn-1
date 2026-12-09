"""Check actual encoder outputs, including odd lengths and multiple windows."""

import unittest

import torch
from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as model

from dialog_dcn.audio_attention import install, split_lengths


class AudioAttentionTest(unittest.TestCase):
    def test_split_lengths(self):
        self.assertEqual(split_lengths([1, 199, 200, 201, 403], 200), [1, 100, 100, 100, 1, 100, 100, 2])

    @torch.inference_mode()
    def test_encoder_matches_original(self):
        torch.manual_seed(17)
        config = model.Qwen2_5OmniAudioEncoderConfig(
            d_model=32, encoder_layers=2, encoder_attention_heads=4,
            encoder_ffn_dim=64, num_mel_bins=128, output_dim=32,
        )
        config._attn_implementation = "sdpa"
        tower = model.Qwen2_5OmniAudioEncoder(config).eval()
        original = model.Qwen2_5OmniAudioEncoder.forward
        cases = []
        for sizes in ([11], [199], [200], [201], [403], [201, 179]):
            features = torch.randn(128, sum(sizes))
            lengths = torch.tensor(sizes)
            expected = original(tower, features, feature_lens=lengths).last_hidden_state
            cases.append((features, lengths, expected))
        install()
        install()  # Installing twice must not wrap or alter the model again.
        for features, lengths, expected in cases:
            actual = tower(features, feature_lens=lengths).last_hidden_state
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
