"""Ask Dialog-DCN-1 questions about recorded audio with plain Hugging Face transformers.

python -m dialog_dcn.hf --audio examples/testdata/booking-reference.wav \
    --question "Has the caller finished their turn?" \
    --option "The caller has finished; the agent should respond." \
    --option "The caller is still speaking or will continue." \
    --option "Nothing for the agent to respond to."
"""

import argparse
import json

import torch
import transformers
from transformers import AutoProcessor

from dialog_dcn import MODEL, features
from dialog_dcn.audio import SAMPLE_RATE, load_audio
from dialog_dcn.models import family
from dialog_dcn.prompt import Message, Question, option_token_ids, probs_from_logprobs, render


class HFModel:
    def __init__(self, path: str = MODEL, device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
        fam = family(path)
        if fam.whisper:
            features.install(margin=0)
        self.processor = AutoProcessor.from_pretrained(path)
        model_class = getattr(transformers, fam.hf_class)
        self.model = model_class.from_pretrained(path, dtype=dtype).to(device).eval()
        self.device = device

    def prompt(self, messages: list[Message], question: Question) -> str:
        """The prompt text the chat template makes for this conversation and question."""
        return render(self.processor, messages, question)

    @torch.inference_mode()
    def ask(self, messages: list[Message], question: Question) -> dict[str, float]:
        """Probability of each option, from one forward pass over the prompt."""
        inputs = self.processor(
            text=self.prompt(messages, question),
            audio=[m.audio for m in messages if m.audio is not None],
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            text_kwargs={"add_special_tokens": False},  # the chat template writes them
            audio_kwargs={"truncation": False},
        ).to(self.device)
        logits = self.model(**inputs).logits[0, -1].float()
        ids = option_token_ids(self.processor.tokenizer, len(question.options))
        return probs_from_logprobs(question, torch.log_softmax(logits, -1)[ids].cpu().numpy())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=MODEL, help="checkpoint folder or Hugging Face repo id (default: %(default)s)")
    p.add_argument("--audio", required=True)
    p.add_argument("--question", required=True)
    p.add_argument("--option", action="append", required=True, help="repeat once per option")
    p.add_argument("--system", default="", help="optional system prompt, e.g. what the agent is doing")
    args = p.parse_args()
    model = HFModel(args.model)
    messages = [Message("system", args.system)] if args.system else []
    messages.append(Message("user", audio=load_audio(args.audio)))
    print(json.dumps(model.ask(messages, Question(args.question, args.option)), indent=2))


if __name__ == "__main__":
    main()
