"""Buffer growth must preserve committed audio, hashes and history eviction."""

import unittest

import numpy as np

from dialog_dcn import features
from dialog_dcn.audio import SAMPLE_RATE
from dialog_dcn.engine import Engine, Stream


class ConcatenatingStream(Stream):
    def append(self, pcm):
        self.audio = np.concatenate([self.audio, pcm.astype(np.float32)])
        self.total_samples += len(pcm)
        self._commit()


def stream(cls=Stream, seconds=24):
    return cls(2 * SAMPLE_RATE, seconds * SAMPLE_RATE, 32 * SAMPLE_RATE, features.cut, features.MARGIN, features.MARGIN)


class StreamBufferTest(unittest.TestCase):
    def assert_same(self, actual, reference):
        np.testing.assert_array_equal(actual.audio, reference.audio)
        self.assertEqual(actual.total_samples, reference.total_samples)
        self.assertEqual(actual.start, reference.start)
        self.assertEqual(actual.sizes, reference.sizes)
        self.assertEqual(actual.ready, reference.ready)
        self.assertEqual([h for _, h in actual.items()], [h for _, h in reference.items()])

    def test_growth_merges_eviction_and_snapshot_ownership(self):
        actual, reference = stream(), stream(ConcatenatingStream)
        rng = np.random.default_rng(413)
        snapshots = []
        for i in range(5000):  # 100 seconds, with repeated wrap/compaction.
            pcm = rng.normal(0, 0.1, 320).astype(np.float32 if i % 2 else np.float64)
            actual.append(pcm)
            reference.append(pcm)
            if i % 5 == 0:
                self.assert_same(actual, reference)
            if i % 500 == 0:
                snapshots.extend((audio, audio.copy()) for audio, _ in actual.items())
            self.assertEqual(actual.audio.dtype, np.float32)
            self.assertLessEqual(
                len(actual._buffer), actual.max_samples + actual.commit_samples + actual.before + actual.after
            )
        for snapshot, copy in snapshots:
            np.testing.assert_array_equal(snapshot, copy)

    def test_context_change_evicts_outside_append(self):
        actual, reference = stream(seconds=60), stream(ConcatenatingStream, seconds=60)
        pcm = np.arange(48 * SAMPLE_RATE, dtype=np.float32)
        actual.append(pcm)
        reference.append(pcm)
        # Exercise Engine.set_context, which invokes _commit without append.
        engine = Engine.__new__(Engine)
        engine.max_context_audios, engine.max_samples = 8, 24 * SAMPLE_RATE
        engine.commit_samples, engine.after = actual.commit_samples, actual.after
        engine._clips = lambda messages: []
        engine.set_context(actual, [])
        engine.set_context(reference, [])
        self.assert_same(actual, reference)
        for _ in range(1500):
            actual.append(pcm[:320])
            reference.append(pcm[:320])
        self.assert_same(actual, reference)

    def test_prepopulated_large_empty_and_aliased_input(self):
        actual, reference = stream(), stream(ConcatenatingStream)
        for st in (actual, reference):
            st.audio = np.arange(700, dtype=np.float32)
            st.total_samples = 700
        for count in (0, 31, 40000, 2000000, 320, 320):
            pcm = np.arange(count, dtype=np.float64)
            actual.append(pcm)
            reference.append(pcm)
            self.assert_same(actual, reference)
        # Force compaction with input that aliases the retained backing array.
        while len(actual._buffer) - actual._buffer_offset - len(actual.audio) >= 320:
            actual.append(np.zeros(320, np.float32))
            reference.append(np.zeros(320, np.float32))
        pcm = actual.audio[:320]
        expected = pcm.copy()
        actual.append(pcm)
        reference.append(expected)
        self.assert_same(actual, reference)


if __name__ == "__main__":
    unittest.main()
