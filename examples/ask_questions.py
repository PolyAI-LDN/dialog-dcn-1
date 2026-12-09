"""Ask questions about a recording with Hugging Face transformers.

The recording is a phone keypad being pressed, over background noise. The conversation is a single user message
carrying the audio.

uv run python examples/ask_questions.py
"""

import argparse
import json
from pathlib import Path

from dialog_dcn import MODEL, Message, Question, load_audio
from dialog_dcn.hf import HFModel

TESTDATA = Path(__file__).parent / "testdata"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=MODEL, help="checkpoint folder or Hugging Face repo id (default: %(default)s)")
    args = p.parse_args()
    model = HFModel(args.model)

    messages = [Message("user", audio=load_audio(TESTDATA / "keypad-tones.wav"))]
    questions = [
        Question(
            "What kind of sound is this?", ["Keypad tones.", "A ringback tone.", "A busy tone.", "Speech.", "Music."]
        ),
        Question("How many keys were pressed?", ["One.", "Two.", "Three.", "Four.", "Five."]),
        Question("Is there background noise?", ["Yes.", "No."]),
    ]
    for q in questions:
        print(q.text, json.dumps(model.ask(messages, q), indent=2))


if __name__ == "__main__":
    main()
