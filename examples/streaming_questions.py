"""Stream a recording to the server in real time and watch several answers change as the audio arrives.

The conversation so far is the context: a system prompt and the agent's question as text. The caller's audio streams
in after it. Ask all your questions on one stream: each update sends them to the engine together, in one call, and
they share the audio. The server encodes each piece of audio once for all of them, and only the audio since the last
update is new work. Start the server first:

uv run --extra server python -m dialog_dcn.server --model MODEL --port 8000
uv run python examples/streaming_questions.py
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
    questions = [
        Question(
            "Has the caller finished reading out their booking reference?",
            ["Yes.", "No, they're still reading it out.", "They haven't started speaking yet."],
            id="finished",
        ),
        Question("Who is the caller talking to?", ["The agent.", "Someone else with them."], id="addressee"),
        Question("Is the caller hesitating or unsure?", ["Yes.", "No."], id="hesitating"),
    ]
    audio = load_audio(TESTDATA / "booking-reference.wav")
    print(f"{'time':>6}  {'latency':>7}  " + "  ".join(f"{q.id:<36}" for q in questions))
    async for update in Client(url).stream(chunked(audio), context, questions):
        cells = [f"{a['answer']} ({a['probs'][a['answer']]:.2f})" for a in update["answers"]]
        print(
            f"{update['audio_seconds']:5.1f}s  {update['latency_ms']:5.0f}ms  " + "  ".join(f"{c:<36}" for c in cells)
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    asyncio.run(run(p.parse_args().url))


if __name__ == "__main__":
    main()
