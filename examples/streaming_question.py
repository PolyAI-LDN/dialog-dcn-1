"""Stream a recording to the server in real time and watch the answer change as the audio arrives.

The conversation so far is the context: a system prompt and the agent's question as text. The caller's audio streams
in after it. Start the server first:

uv run --extra server python -m dialog_dcn.server --model MODEL --port 8000
uv run python examples/streaming_question.py
"""

import argparse
import asyncio
from pathlib import Path

from dialog_dcn import Message, Question, load_audio
from dialog_dcn.client import Client, chunked

TESTDATA = Path(__file__).parent / "testdata"


async def run(url: str) -> None:
    context = [
        Message("system", "You answer the phone for a hotel. Booking references are 6 characters, letters and digits."),
        Message("assistant", "Could I have your booking reference, please?"),
    ]
    question = Question(
        "Has the caller finished reading out their booking reference?",
        ["Yes.", "No, they're still reading it out.", "They haven't started speaking yet."],
    )
    audio = load_audio(TESTDATA / "booking-reference.wav")
    async for update in Client(url).stream(chunked(audio), context, [question]):
        a = update["answers"][0]
        print(f"{update['audio_seconds']:5.1f} s  {a['answer']:<36} p={a['probs'][a['answer']]:.2f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    asyncio.run(run(p.parse_args().url))


if __name__ == "__main__":
    main()
