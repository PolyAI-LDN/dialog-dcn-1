"""A small client for the Dialog-DCN-1 server.

client = Client("http://127.0.0.1:8000")
client.ask(messages, questions)                      # recorded audio
async for update in client.stream(chunks, context, questions):
    ...                                              # live audio, an update about 10 times a second
"""

import asyncio
import base64
import io
import json
import urllib.request
from collections.abc import AsyncIterator, Iterable

import numpy as np
import soundfile as sf
import websockets

from dialog_dcn.audio import SAMPLE_RATE
from dialog_dcn.prompt import Message, Question


def _wav_base64(audio: np.ndarray) -> str:
    buf = io.BytesIO()
    sf.write(buf, audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode()


def _message_json(m: Message) -> dict:
    d = {"role": m.role, "text": m.text}
    if m.audio is not None:
        d["audio"] = _wav_base64(m.audio)
    return d


def _question_json(q: Question) -> dict:
    return {"id": q.id, "text": q.text, "options": q.options}


class Client:
    def __init__(self, url: str = "http://127.0.0.1:8000"):
        self.url = url.rstrip("/")

    def ask(self, messages: list[Message], questions: list[Question]) -> list[dict]:
        """Answers about recorded audio: [{"id", "probs": {option: p}, "answer"}] in question order."""
        body = {"messages": [_message_json(m) for m in messages], "questions": [_question_json(q) for q in questions]}
        req = urllib.request.Request(
            f"{self.url}/v1/ask", json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read())["answers"]

    async def stream(
        self,
        chunks: Iterable[np.ndarray],
        context: list[Message],
        questions: list[Question],
        *,
        interval_ms: int = 100,
        realtime: bool = True,
    ) -> AsyncIterator[dict]:
        """Send audio chunks (16 kHz mono float32) after the context, and yield the server's updates.

        Each update is {"audio_seconds", "latency_ms", "answers"}. With `realtime`, chunks are sent at the pace of the
        audio, as on a live call.
        """
        ws_url = self.url.replace("http", "ws", 1) + "/v1/stream"
        async with websockets.connect(ws_url, max_size=None) as ws:
            start = {
                "type": "start",
                "messages": [_message_json(m) for m in context],
                "questions": [_question_json(q) for q in questions],
                "interval_ms": interval_ms,
            }
            await ws.send(json.dumps(start))

            async def send() -> None:
                for chunk in chunks:
                    pcm = (np.clip(chunk, -1, 1) * 32767).astype("<i2")
                    await ws.send(pcm.tobytes())
                    if realtime:
                        await asyncio.sleep(len(chunk) / SAMPLE_RATE)
                await asyncio.sleep(2 * interval_ms / 1000)  # let the last update arrive
                await ws.close()

            sender = asyncio.create_task(send())
            try:
                async for msg in ws:
                    update = json.loads(msg)
                    if update.get("type") == "error":
                        raise RuntimeError(update["message"])
                    yield update
            finally:
                sender.cancel()


def chunked(audio: np.ndarray, ms: int = 20) -> list[np.ndarray]:
    """Split audio into chunks, 20 ms by default, the size of a phone call's audio frames."""
    n = SAMPLE_RATE * ms // 1000
    return [audio[i : i + n] for i in range(0, len(audio), n)]
