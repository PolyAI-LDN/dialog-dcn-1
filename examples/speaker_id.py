"""Ask who is speaking, given voice samples earlier in the conversation.

Each voice sample is a user message with audio and a label. The last audio is the one the question is about.

uv run python examples/speaker_id.py --model MODEL
"""

import argparse
import json
from pathlib import Path

from dialog_dcn import Message, Question, load_audio
from dialog_dcn.hf import HFModel

TESTDATA = Path(__file__).parent / "testdata"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="checkpoint folder or Hugging Face repo id")
    args = p.parse_args()
    model = HFModel(args.model)

    messages = [
        Message("user", "Here's a sample of Person 1's voice.", load_audio(TESTDATA / "speaker-1-sample.wav")),
        Message("user", "Here's a sample of Person 2's voice.", load_audio(TESTDATA / "speaker-2-sample.wav")),
        Message("user", audio=load_audio(TESTDATA / "booking-reference.wav")),
    ]
    question = Question("Whose voice is in the last clip?", ["Person 1", "Person 2", "None of them"])
    print(model.prompt(messages, question))
    print()
    print(json.dumps(model.ask(messages, question), indent=2))


if __name__ == "__main__":
    main()
