"""Ask Dialog-DCN-1 questions about a recording with plain Hugging Face transformers.

python -m dialog_dcn.hf --model PATH --audio examples/testdata/booking-reference.wav \
    --question "Has the caller finished speaking?" --option "Yes" --option "No"
"""

import argparse
import json

import numpy as np
import torch
from transformers import AutoProcessor, Qwen2_5OmniThinkerForConditionalGeneration

from dialog_dcn.audio import SAMPLE_RATE, load_audio
from dialog_dcn.prompt import Question, option_token_ids, probs_from_logprobs, render


class HFModel:
    def __init__(self, path: str, device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
        self.processor = AutoProcessor.from_pretrained(path)
        self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(path, dtype=dtype).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def ask(self, audio: np.ndarray, question: Question) -> dict[str, float]:
        """Probability of each option, from one forward pass over the prompt."""
        inputs = self.processor(
            text=render(self.processor, question),
            audio=[audio],
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
        ).to(self.device)
        logits = self.model(**inputs).logits[0, -1].float()
        ids = option_token_ids(self.processor.tokenizer, len(question.options))
        return probs_from_logprobs(question, torch.log_softmax(logits, -1)[ids].cpu().numpy())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="checkpoint folder or Hugging Face repo id")
    p.add_argument("--audio", required=True)
    p.add_argument("--question", required=True)
    p.add_argument("--option", action="append", required=True, help="repeat once per option")
    args = p.parse_args()
    model = HFModel(args.model)
    probs = model.ask(load_audio(args.audio), Question(args.question, args.option))
    print(json.dumps(probs, indent=2))


if __name__ == "__main__":
    main()
