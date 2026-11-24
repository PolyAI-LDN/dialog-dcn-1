"""Stream an audio file to a running Dialog-DCN-1 server in real time and print its answers as they change.

python examples/stream_file.py examples/testdata/booking-reference.wav --question "Has the caller finished speaking?" --option Yes --option No
"""

import argparse
import asyncio
import json

import numpy as np
import websockets

from dialog_dcn import SAMPLE_RATE, load_audio

FRAME = SAMPLE_RATE // 50  # 20 ms, like a phone call's audio frames


async def run(args: argparse.Namespace) -> None:
    pcm = (np.clip(load_audio(args.audio), -1, 1) * 32767).astype("<i2")
    questions = [{"id": "q", "text": args.question, "options": args.option}]
    messages = [{"role": "system", "text": args.system}] if args.system else []
    messages += [{"role": "assistant", "text": args.agent}] if args.agent else []
    async with websockets.connect(f"ws://{args.host}:{args.port}/v1/stream", max_size=None) as ws:
        await ws.send(
            json.dumps({"type": "start", "messages": messages, "questions": questions, "interval_ms": args.interval_ms})
        )

        async def send() -> None:
            for i in range(0, len(pcm), FRAME):
                await ws.send(pcm[i : i + FRAME].tobytes())
                await asyncio.sleep(FRAME / SAMPLE_RATE)
            await asyncio.sleep(1.0)
            await ws.close()

        async def show() -> None:
            async for msg in ws:
                data = json.loads(msg)
                a = data["answers"][0]
                print(
                    f"{data['audio_seconds']:6.2f} s  {a['answer']:<20} p={a['probs'][a['answer']]:.2f}  {data['latency_ms']:.0f} ms"
                )

        await asyncio.gather(send(), show(), return_exceptions=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("audio")
    p.add_argument("--question", required=True)
    p.add_argument("--option", action="append", required=True)
    p.add_argument("--system", default="", help="optional system prompt")
    p.add_argument("--agent", default="", help="optional agent turn before the streamed audio")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--interval_ms", type=int, default=100)
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
