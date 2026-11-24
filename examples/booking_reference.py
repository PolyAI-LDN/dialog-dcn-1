"""Ask about a caller reading out a booking reference, with the conversation as context.

The conversation is a list of messages: a system prompt, the agent's question as text, then the caller's audio. The
script prints the prompt the chat template makes from it, then the answers.

uv run python examples/booking_reference.py --model MODEL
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
        Message("system", "You answer the phone for a hotel. Booking references are 6 characters, letters and digits."),
        Message("assistant", "Could I have your booking reference, please?"),
        Message("user", audio=load_audio(TESTDATA / "booking-reference.wav")),
    ]
    questions = [
        Question("Has the caller finished reading out their booking reference?", ["Yes", "No"]),
        Question(
            "What is the caller doing?",
            ["Looking for the reference", "Reading out the reference", "Finished reading it out", "Something else"],
        ),
    ]
    print(model.prompt(messages, questions[0]))
    print()
    for q in questions:
        print(q.text, json.dumps(model.ask(messages, q), indent=2))


if __name__ == "__main__":
    main()
