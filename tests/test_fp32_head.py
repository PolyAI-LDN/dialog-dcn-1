"""CPU checks that option logits leave the lm_head in fp32, so option log-odds aren't rounded to bf16's grid."""

import sys
import types
import unittest
from unittest.mock import patch

import torch

from dialog_dcn.hf import fp32_linear
from dialog_dcn.lm_head import adapt_on_load


def _share_on_grid(logits: torch.Tensor, step: float = 0.125) -> float:
    log_odds = (logits[:, 0] - logits[:, 1]).double()
    return (torch.remainder(log_odds, step) == 0).double().mean().item()


class Fp32HeadTest(unittest.TestCase):
    def test_fp32_linear_keeps_log_odds_off_the_bf16_grid(self):
        torch.manual_seed(0)
        head = torch.nn.Linear(64, 2, bias=True).to(torch.bfloat16)
        with torch.no_grad():
            head.weight.normal_(std=0.25)
            head.bias.fill_(24.0)  # option logits in [16, 32), where bf16 values are 0.125 apart
        x = torch.randn(500, 64).to(torch.bfloat16)

        bf16 = head(x)
        fp32 = fp32_linear(head, x)
        exact = x.double() @ head.weight.double().t() + head.bias.double()

        self.assertEqual(fp32.dtype, torch.float32)
        self.assertTrue(((bf16 >= 16) & (bf16 < 32)).all())
        self.assertEqual(_share_on_grid(bf16), 1.0)
        self.assertLess(_share_on_grid(fp32), 0.05)
        torch.testing.assert_close(fp32.double(), exact, atol=1e-4, rtol=0)

    def test_load_hook_sets_fp32_logits_on_nested_processors_without_pruning(self):
        class FakeLogitsProcessor(torch.nn.Module):
            head_dtype = None

        class Unquantized:
            pass

        class Quantized:
            pass

        class FakeLoader:
            def load_model(self, vllm_config, model_config, prefix=""):
                return model

        # vLLM nests the language model, and its lm_head and logits processor, inside the multimodal model.
        model = torch.nn.Module()
        lm = model.language_model = torch.nn.Module()
        lm.lm_head = torch.nn.Module()
        lm.logits_processor = FakeLogitsProcessor()
        names = (
            "vllm",
            "vllm.model_executor",
            "vllm.model_executor.layers",
            "vllm.model_executor.layers.linear",
            "vllm.model_executor.layers.logits_processor",
            "vllm.model_executor.layers.vocab_parallel_embedding",
            "vllm.model_executor.model_loader",
            "vllm.model_executor.model_loader.base_loader",
        )
        modules = {name: types.ModuleType(name) for name in names}
        modules["vllm.model_executor.layers.linear"].UnquantizedLinearMethod = Unquantized
        modules["vllm.model_executor.layers.logits_processor"].LogitsProcessor = FakeLogitsProcessor
        modules["vllm.model_executor.layers.vocab_parallel_embedding"].UnquantizedEmbeddingMethod = Unquantized
        modules["vllm.model_executor.model_loader.base_loader"].BaseModelLoader = FakeLoader
        original = FakeLoader.load_model

        with patch.dict(sys.modules, modules):
            for fp32_logits, method, expected in (
                (False, Unquantized, None),
                (True, Unquantized, torch.float32),
                (True, Quantized, None),  # vLLM can't run a quantized head in fp32
            ):
                with self.subTest(fp32_logits=fp32_logits, method=method.__name__):
                    lm.lm_head.quant_method = method()
                    lm.logits_processor.head_dtype = None
                    logger = "dialog_dcn.lm_head"
                    warns = fp32_logits and expected is None
                    logs = self.assertLogs(logger, level="WARNING") if warns else self.assertNoLogs(logger)
                    with logs, adapt_on_load([], {}, fp32_logits=fp32_logits) as state:
                        FakeLoader().load_model(None, None)
                    self.assertEqual(lm.logits_processor.head_dtype, expected)
                    self.assertFalse(state.pruned)
                    self.assertIs(FakeLoader.load_model, original)


if __name__ == "__main__":
    unittest.main()
