"""HTTP and WebSocket server for Dialog-DCN-1 on vLLM.

python -m dialog_dcn.server --model PATH --port 8000

POST /v1/ask        {"audio": "<base64 audio file>", "questions": [{"id", "text", "options"}]}
                    -> {"answers": [{"id", "probs": {option: p}, "answer": option}]}
WS   /v1/stream     send {"type": "start", "questions": [...], "interval_ms": 100}, then binary frames of 16 kHz
                    mono 16-bit little-endian PCM. The server answers every interval_ms while new audio arrives:
                    {"type": "answers", "audio_seconds", "latency_ms", "answers": [...]}.
                    Send {"type": "questions", "questions": [...]} to change the questions mid-stream.
"""

import argparse
import asyncio
import base64
import io
import json
import time

import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect

from dialog_dcn.audio import pcm16_to_float, to_model_audio
from dialog_dcn.engine import Engine
from dialog_dcn.prompt import Question


def _answers(questions: list[Question], probs: list[dict[str, float]]) -> list[dict]:
    return [{"id": q.id, "probs": p, "answer": max(p, key=p.get)} for q, p in zip(questions, probs)]


def create_app(engine: Engine) -> FastAPI:
    app = FastAPI(title="Dialog-DCN-1")

    @app.post("/v1/ask")
    async def ask(body: dict) -> dict:
        try:
            wav, sample_rate = sf.read(io.BytesIO(base64.b64decode(body["audio"])), dtype="float32")
            questions = [Question.from_dict(q) for q in body["questions"]]
            probs = await asyncio.to_thread(engine.ask, to_model_audio(wav, sample_rate), questions)
        except (KeyError, ValueError, sf.LibsndfileError) as e:
            raise HTTPException(400, str(e)) from e
        return {"answers": _answers(questions, probs)}

    @app.websocket("/v1/stream")
    async def stream(ws: WebSocket) -> None:
        await ws.accept()
        start = await ws.receive_json()
        questions = [Question.from_dict(q) for q in start["questions"]]
        interval = start.get("interval_ms", 100) / 1000
        st = engine.new_stream()
        new_audio = asyncio.Event()

        async def receive() -> None:
            nonlocal questions
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    raise WebSocketDisconnect
                if msg.get("bytes"):
                    st.append(pcm16_to_float(msg["bytes"]))
                    new_audio.set()
                elif msg.get("text"):
                    data = json.loads(msg["text"])
                    if data.get("type") == "questions":
                        questions = [Question.from_dict(q) for q in data["questions"]]

        async def answer() -> None:
            while True:
                await new_audio.wait()
                new_audio.clear()
                t0 = time.perf_counter()
                qs = questions
                if st.ready:
                    # Snapshot on the event loop, so appends during the engine call can't change the items.
                    probs = await asyncio.to_thread(engine.ask_items, st.items(), qs)
                    await ws.send_json(
                        {
                            "type": "answers",
                            "audio_seconds": st.total_samples / 16_000,
                            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                            "answers": _answers(qs, probs),
                        }
                    )
                await asyncio.sleep(max(0.0, interval - (time.perf_counter() - t0)))

        tasks = [asyncio.create_task(receive()), asyncio.create_task(answer())]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
            for t in done:
                if not isinstance(t.exception(), WebSocketDisconnect):
                    await ws.send_json({"type": "error", "message": repr(t.exception())})
                    await ws.close(code=1011)
        finally:
            for t in tasks:
                t.cancel()

    return app


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="checkpoint folder or Hugging Face repo id")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--mel_floor", type=float, default=-6.8, help="absolute log10 mel floor (TODO: the trained value)")
    p.add_argument("--commit_seconds", type=float, default=8.0, help="stream piece size, a multiple of 2 s")
    p.add_argument("--max_audio_seconds", type=float, default=300.0, help="how much of a stream the model hears")
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    args = p.parse_args()
    engine = Engine(
        args.model,
        mel_floor=args.mel_floor,
        commit_seconds=args.commit_seconds,
        max_audio_seconds=args.max_audio_seconds,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    uvicorn.run(create_app(engine), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
