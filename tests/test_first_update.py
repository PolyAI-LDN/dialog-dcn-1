import asyncio
import threading
import unittest
from concurrent.futures import Future
from unittest.mock import patch

from fastapi.testclient import TestClient

from dialog_dcn.server import create_app


class FirstUpdateTest(unittest.TestCase):
    def test_interval_starts_after_first_eligible_audio(self):
        for frame_samples in (320, 1600):
            with self.subTest(frame_samples=frame_samples):
                self._check_first_update(frame_samples)

    def _check_first_update(self, frame_samples):
        checked_too_short = threading.Event()
        early_sleeps = []
        later_sleeps = []
        interval_started = threading.Event()
        submitted_samples = []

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
                submitted_samples.append(stream.total_samples)
                result = Future()
                result.set_result([{"Yes.": 1.0, "No.": 0.0}])
                return result

        real_sleep = asyncio.sleep

        async def tracked_sleep(delay, *args, **kwargs):
            if 0.0 < delay <= 0.1:
                if stream.total_samples < 1600:
                    early_sleeps.append(delay)
                else:
                    later_sleeps.append(delay)
                    interval_started.set()
            return await real_sleep(delay, *args, **kwargs)

        app = create_app(Engine())
        with (
            patch("dialog_dcn.server.asyncio.sleep", tracked_sleep),
            TestClient(app) as client,
            client.websocket_connect("/v1/stream") as ws,
        ):
            ws.send_json(
                {
                    "type": "start",
                    "messages": [],
                    "interval_ms": 100,
                    "questions": [{"text": "Finished?", "options": ["Yes.", "No."]}],
                }
            )
            ws.send_bytes(bytes(frame_samples * 2))
            if frame_samples < 1600:
                self.assertTrue(checked_too_short.wait(2))
                self.assertEqual(submitted_samples, [])
            for _ in range(1600 // frame_samples - 1):
                ws.send_bytes(bytes(frame_samples * 2))
            self.assertEqual(ws.receive_json()["answers"][0]["answer"], "Yes.")
            self.assertTrue(interval_started.wait(2))
        self.assertEqual(submitted_samples, [1600])
        self.assertEqual(early_sleeps, [])
        self.assertTrue(later_sleeps)


if __name__ == "__main__":
    unittest.main()
