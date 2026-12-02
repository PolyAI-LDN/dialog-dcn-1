"""Stream a recording to the server in real time and watch several answers change as the audio arrives.

The conversation so far is the context: a system prompt and the agent's question as text. The caller's audio streams
in after it. Ask all your questions on one stream: each update sends them to the engine together, in one call, and
each question comes after the audio in the prompt, so they all build on the same cached audio. Start the server
first:

uv run --extra server python -m dialog_dcn.server --port 8000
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
        # The general turn-taking question: the caller is done, still going, or there's nothing to answer.
        Question(
            "Has the caller finished their turn?",
            [
                "The caller has finished; the agent should respond.",
                "The caller is still speaking or will continue.",
                "Nothing for the agent to respond to.",
            ],
            id="turn",
        ),
        Question(
            "Has the caller finished reading out their booking reference?",
            ["Yes.", "No, they're still reading it out.", "They haven't started speaking yet."],
            id="finished",
        ),
        Question("Who is the caller talking to?", ["The agent.", "Someone else with them."], id="addressee"),
        Question("Is the caller hesitating or unsure?", ["Yes.", "No."], id="hesitating"),
    ]
    audio = load_audio(TESTDATA / "booking-reference.wav")
    widths = [max(map(len, q.options)) + 7 for q in questions]
    print(f"{'time':>6}  {'latency':>7}  " + "  ".join(f"{q.id:<{w}}" for q, w in zip(questions, widths)))
    async for update in Client(url).stream(chunked(audio), context, questions):
        cells = [f"{a['answer']} ({a['probs'][a['answer']]:.2f})" for a in update["answers"]]
        row = "  ".join(f"{c:<{w}}" for c, w in zip(cells, widths))
        print(f"{update['audio_seconds']:5.1f}s  {update['latency_ms']:5.0f}ms  {row}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    asyncio.run(run(p.parse_args().url))


if __name__ == "__main__":
    main()
