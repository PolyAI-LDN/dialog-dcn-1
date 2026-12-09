import asyncio
from concurrent.futures import Future
import threading
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from dialog_dcn.server import create_app


class FirstUpdateTest(unittest.TestCase):
    def test_interval_starts_after_first_eligible_audio(self):
        for immediate in (False, True):
            with self.subTest(immediate=immediate):
                checked_too_short = threading.Event()
                early_sleeps = []

                class Stream:
                    total_samples = 0

                    def append(self, pcm):
                        self.total_samples += len(pcm)

                    @property
                    def ready(self):
                        if self.total_samples < 1600:
                            checked_too_short.set()
                            return False
                        return True

                stream = Stream()

                class Engine:
                    def new_stream(self, context):
                        return stream

                    def stream_request(self, st):
                        return [], []

                    def submit_items(self, messages, items, questions):
                        result = Future()
                        result.set_result([{"Yes.": 1.0, "No.": 0.0}])
                        return result

                real_sleep = asyncio.sleep

                async def tracked_sleep(delay, *args, **kwargs):
                    if 0.09 < delay <= 0.1 and stream.total_samples < 1600:
                        early_sleeps.append(delay)
                    return await real_sleep(delay, *args, **kwargs)

                app = create_app(Engine(), first_update_when_ready=immediate)
                with patch("dialog_dcn.server.asyncio.sleep", tracked_sleep), TestClient(app) as client:
                    with client.websocket_connect("/v1/stream") as ws:
                        ws.send_json({"type": "start", "messages": [], "interval_ms": 100,
                                      "questions": [{"text": "Finished?", "options": ["Yes.", "No."]}]})
                        ws.send_bytes(bytes(640))
                        self.assertTrue(checked_too_short.wait(2))
                        for _ in range(4):
                            ws.send_bytes(bytes(640))
                        self.assertEqual(ws.receive_json()["answers"][0]["answer"], "Yes.")
                self.assertEqual(bool(early_sleeps), not immediate)


if __name__ == "__main__":
    unittest.main()
