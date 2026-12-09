"""Check actual encoder outputs, including odd lengths and multiple windows."""

import unittest
from types import SimpleNamespace
from unittest.mock import ANY, patch

import torch
import transformers
from packaging.version import Version
from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as model

from dialog_dcn.audio_attention import MIN_TRANSFORMERS_VERSION, install, split_lengths


class AudioAttentionTest(unittest.TestCase):
    def setUp(self):
        # Keep the process-local install isolated from the other test cases.
        self.enterContext(patch.object(model.Qwen2_5OmniAudioEncoder, "forward", model.Qwen2_5OmniAudioEncoder.forward))
        self.enterContext(
            patch.object(model.Qwen2_5OmniAudioAttention, "forward", model.Qwen2_5OmniAudioAttention.forward)
        )
        self.enterContext(patch.object(model.Qwen2_5OmniAudioAttention, "_dialog_dcn_split_cache", False, create=True))

    def test_split_lengths(self):
        self.assertEqual(split_lengths([1, 199, 200, 201, 403], 200), [1, 100, 100, 100, 1, 100, 100, 2])

    @unittest.skipUnless(
        Version(transformers.__version__) >= MIN_TRANSFORMERS_VERSION, "requires Transformers >=5.22.2"
    )
    @torch.inference_mode()
    def test_encoder_matches_original(self):
        torch.manual_seed(17)
        config = model.Qwen2_5OmniAudioEncoderConfig(
            d_model=32,
            encoder_layers=2,
            encoder_attention_heads=4,
            encoder_ffn_dim=64,
            num_mel_bins=128,
            output_dim=32,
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
        self.assertTrue(install())
        installed = model.Qwen2_5OmniAudioEncoder.forward
        self.assertTrue(install())
        self.assertIs(model.Qwen2_5OmniAudioEncoder.forward, installed)
        for features, lengths, expected in cases:
            actual = tower(features, feature_lens=lengths).last_hidden_state
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_unsupported_versions_leave_encoder_unmodified(self):
        encoder = model.Qwen2_5OmniAudioEncoder.forward
        attention = model.Qwen2_5OmniAudioAttention.forward
        for unsupported in ("5.19.0", "5.22.1", "5.22.2.dev0", "5.22.2rc1"):
            with (
                self.subTest(version=unsupported),
                patch("dialog_dcn.audio_attention.transformers.__version__", unsupported),
            ):
                self.assertFalse(install())
                self.assertIs(model.Qwen2_5OmniAudioEncoder.forward, encoder)
                self.assertIs(model.Qwen2_5OmniAudioAttention.forward, attention)

    @unittest.skipUnless(
        Version(transformers.__version__) >= MIN_TRANSFORMERS_VERSION, "requires Transformers >=5.22.2"
    )
    def test_flash_attention_uses_original_forward(self):
        with patch.object(model.Qwen2_5OmniAudioAttention, "forward", return_value="original") as original:
            self.assertTrue(install())
            with patch.object(model, "is_flash_attention_requested", return_value=True):
                result = model.Qwen2_5OmniAudioAttention.forward(
                    SimpleNamespace(config=object()),
                    "hidden",
                    "boundaries",
                    max_seqlen=100,
                    _dialog_dcn_split_lengths=[100],
                )
            self.assertEqual(result, "original")
            original.assert_called_once_with(ANY, "hidden", "boundaries", max_seqlen=100)

    def test_engine_automatically_installs_for_qwen2_5_only(self):
        from dialog_dcn.engine import Engine
        from dialog_dcn.models import FAMILIES

        class BeforeModelLoad(Exception):
            pass

        for name, family in FAMILIES.items():
            for supported in (False, True):
                with (
                    self.subTest(family=name, supported=supported),
                    patch("dialog_dcn.engine.family", return_value=family),
                    patch("dialog_dcn.audio_attention.install", return_value=supported) as install_mock,
                    patch("dialog_dcn.engine.features.install", side_effect=BeforeModelLoad),
                    patch("dialog_dcn.engine.gemma.install", side_effect=BeforeModelLoad),
                ):
                    with self.assertRaises(BeforeModelLoad):
                        Engine("unused")
                    self.assertEqual(install_mock.call_count, int(name == "qwen2_5_omni"))


if __name__ == "__main__":
    unittest.main()
