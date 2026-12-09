"""CPU checks that need no model weights and no vLLM."""

import importlib
import pkgutil
import unittest

import numpy as np

import dialog_dcn
from dialog_dcn.audio import SAMPLE_RATE, pcm16_to_float, to_model_audio
from dialog_dcn.prompt import Message, Question, probs_from_logprobs, question_text, render


class FakeProcessor:
    audio_token = "<|AUDIO|>"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        parts = []
        for m in messages:
            content = m["content"]
            if isinstance(content, list):
                content = "".join(self.audio_token if b["type"] == "audio" else b["text"] for b in content)
            parts.append(f"<{m['role']}>{content}")
        return "".join(parts) + "<assistant>"


class SmokeTest(unittest.TestCase):
    def test_modules_import_without_vllm(self):
        for module in pkgutil.iter_modules(dialog_dcn.__path__, "dialog_dcn."):
            with self.subTest(module=module.name):
                importlib.import_module(module.name)

    def test_question_text(self):
        q = Question("Has the caller finished?", [" Yes. ", "No."])
        self.assertEqual(
            question_text(q),
            "Question: Has the caller finished?\nOptions:\n(A) Yes.\n(B) No.\nAnswer with the letter of one option only.",
        )
        with self.assertRaises(ValueError):
            Question("Only one option?", ["Yes."])

    def test_message_roles(self):
        with self.assertRaises(ValueError):
            Message("caller")
        with self.assertRaises(ValueError):
            Message("assistant", audio=np.zeros(10, dtype=np.float32))

    def test_render_splits_audio_into_items(self):
        audio = np.zeros(SAMPLE_RATE, dtype=np.float32)
        messages = [Message("user", audio=audio), Message("assistant", "Hello."), Message("user", "Hi", audio=audio)]
        q = Question("Finished?", ["Yes.", "No."])
        text = render(FakeProcessor(), messages, q, audio_items=[2, 3], span=("[", "]"))
        self.assertTrue(text.startswith("<user>[<|AUDIO|><|AUDIO|>]<assistant>Hello.<user>[" + "<|AUDIO|>" * 3 + "]Hi"))
        with self.assertRaises(ValueError):
            render(FakeProcessor(), [Message("user", "no audio")], q)

    def test_probs_from_logprobs(self):
        q = Question("Finished?", ["Yes.", "No."])
        probs = probs_from_logprobs(q, np.log(np.array([0.3, 0.1])))
        self.assertAlmostEqual(probs["Yes."], 0.75)
        self.assertAlmostEqual(probs["No."], 0.25)

    def test_audio_conversion(self):
        stereo = np.ones((48_000, 2), dtype=np.float32)
        mono = to_model_audio(stereo, 48_000)
        self.assertEqual(mono.shape, (SAMPLE_RATE,))
        self.assertEqual(mono.dtype, np.float32)
        pcm = np.array([0, 16384, -32768], dtype="<i2").tobytes()
        np.testing.assert_array_equal(pcm16_to_float(pcm), [0.0, 0.5, -1.0])


if __name__ == "__main__":
    unittest.main()
