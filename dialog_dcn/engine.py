"""Dialog-DCN-1 on an in-process vLLM engine, for recordings and for live audio streams.

A stream's audio is committed in fixed pieces (8 s by default) once 20 ms of audio follows each piece. A committed
piece never changes, so its content hash lets vLLM reuse its features, its audio encoding and its place in the
prefix cache on every later update. Each update only processes the audio since the last commit.
"""

import hashlib
import os
import threading
from dataclasses import dataclass, field

import numpy as np
from transformers import AutoProcessor

from dialog_dcn import features
from dialog_dcn.audio import SAMPLE_RATE
from dialog_dcn.prompt import Message, Question, option_token_ids, probs_from_logprobs, render

MIN_AUDIO = SAMPLE_RATE // 10  # 0.1 s; shorter streams get no answer yet
MIN_ITEM = 3 * features.HOP  # 3 mel frames, the fewest that give one audio token


def _item(audio: np.ndarray) -> tuple[np.ndarray, str]:
    return audio, hashlib.sha1(audio.tobytes()).hexdigest()


@dataclass
class Stream:
    """One live audio stream: committed pieces, plus the open audio after them."""

    commit_samples: int
    max_samples: int
    audio: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    start: int = 0  # index in `audio` of the first committed piece (the audio before it is margin)
    committed: list[tuple[np.ndarray, str]] = field(default_factory=list)
    total_samples: int = 0

    def append(self, pcm: np.ndarray) -> None:
        self.audio = np.concatenate([self.audio, pcm.astype(np.float32)])
        self.total_samples += len(pcm)
        self._commit()

    def _commit(self) -> None:
        m = features.MARGIN
        while True:
            lo = self.start + len(self.committed) * self.commit_samples
            hi = lo + self.commit_samples
            if hi + m > len(self.audio):
                break
            left = self.audio[lo - m : lo] if lo >= m else None
            piece = self.audio[lo : hi + m]
            item = np.concatenate([left, piece]) if left is not None else np.pad(piece, (m, 0), mode="reflect")
            self.committed.append(_item(item))
        # Past the cap, drop the oldest quarter at once, so the prefix cache breaks rarely.
        while len(self.committed) * self.commit_samples > self.max_samples:
            drop = max(1, len(self.committed) // 4)
            self.committed = self.committed[drop:]
            self.start += drop * self.commit_samples
            cut = self.start - m
            self.audio, self.start = self.audio[cut:], m

    def items(self) -> list[tuple[np.ndarray, str]]:
        """Committed pieces plus the open tail, each with margins. Together they encode like the whole window."""
        m = features.MARGIN
        lo = self.start + len(self.committed) * self.commit_samples
        tail = self.audio[lo:]
        if len(tail) < MIN_ITEM:  # too short for an audio token yet
            return list(self.committed)
        # Reflected margins where there is no audio yet, matching the stock centred STFT at a recording's ends.
        item = np.pad(tail, (0 if lo >= m else m, m), mode="reflect")
        if lo >= m:
            item = np.concatenate([self.audio[lo - m : lo], item])
        return [*self.committed, _item(item)]

    @property
    def ready(self) -> bool:
        return len(self.audio) - self.start >= MIN_AUDIO


class Engine:
    def __init__(
        self,
        model: str,
        *,
        mel_floor: float | None = -7.0,
        commit_seconds: float = 8.0,
        max_audio_seconds: float = 300.0,
        max_context_audios: int = 8,
        max_context_audio_seconds: float = 60.0,
        gpu_memory_utilization: float = 0.85,
        max_model_len: int | None = None,
        **engine_kwargs,
    ):
        if commit_seconds * SAMPLE_RATE % features.SAMPLES_PER_WINDOW:
            raise ValueError("commit_seconds must be a multiple of 2 s, the audio encoder's window")
        features.install(mel_floor)
        # The engine runs in this process: no engine process left behind when the server stops, no IPC per update.
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        from vllm import LLM  # after install(), so vLLM's processor picks up the patched feature extractor

        self.commit_samples = int(commit_seconds * SAMPLE_RATE)
        self.max_samples = int(max_audio_seconds * SAMPLE_RATE)
        self.max_context_audios = max_context_audios
        self.max_context_samples = int(max_context_audio_seconds * SAMPLE_RATE)
        max_items = int(max_audio_seconds // commit_seconds) + 2 + max_context_audios
        # 25 audio tokens a second, plus room for the question.
        max_model_len = max_model_len or int((max_audio_seconds + max_context_audio_seconds) * 25) + 2048
        self.llm = LLM(
            model=model,
            hf_overrides={"architectures": ["Qwen2_5OmniModel"]},
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            enable_prefix_caching=True,
            limit_mm_per_prompt={"audio": max_items, "image": 0, "video": 0},
            **engine_kwargs,
        )
        self.processor = AutoProcessor.from_pretrained(model)
        self._lock = threading.Lock()

    def new_stream(self) -> Stream:
        return Stream(self.commit_samples, self.max_samples)

    def ask(self, messages: list[Message], questions: list[Question]) -> list[dict[str, float]]:
        """Questions about a conversation of recorded audio. The last audio is the one the questions are about."""
        for m in messages:
            if m.audio is not None and not MIN_AUDIO <= len(m.audio) <= self.max_samples:
                raise ValueError(f"each audio must be 0.1 to {self.max_samples / SAMPLE_RATE:.0f} s long")
        items = [_item(features.pad_reflect(m.audio)) for m in messages if m.audio is not None]
        return self.ask_items(messages, items, questions)

    def ask_stream(
        self, context: list[Message], stream: Stream, questions: list[Question]
    ) -> list[dict[str, float]] | None:
        """Questions about a stream's audio so far, after the context messages; None if it has less than 0.1 s."""
        if not stream.ready:
            return None
        return self.ask_items(*stream_request(context, stream), questions)

    def ask_items(
        self, messages: list[Message], items: list[tuple[np.ndarray, str]], questions: list[Question]
    ) -> list[dict[str, float]]:
        """`items` are every audio's items in order, with margins; the ones past the earlier audios are the last's."""
        from vllm import SamplingParams

        earlier = [m.audio for m in messages if m.audio is not None][:-1]
        n_earlier = len(earlier)
        if n_earlier > self.max_context_audios or sum(map(len, earlier)) > self.max_context_samples:
            raise ValueError(
                f"audio before the last: at most {self.max_context_audios} clips, "
                f"{self.max_context_samples / SAMPLE_RATE:.0f} s in all"
            )
        audio = [(a, SAMPLE_RATE) for a, _ in items]
        uuids = [u for _, u in items]
        prompts, params, ids = [], [], []
        for q in questions:
            q_ids = option_token_ids(self.processor.tokenizer, len(q.options))
            prompts.append(
                {
                    "prompt": render(self.processor, messages, q, last_audio_items=len(items) - n_earlier),
                    "multi_modal_data": {"audio": audio},
                    "multi_modal_uuids": {"audio": uuids},
                }
            )
            params.append(SamplingParams(max_tokens=1, temperature=0.0, logprob_token_ids=q_ids))
            ids.append(q_ids)
        with self._lock:  # one call at a time: all of an update's questions go through the engine together
            outputs = self.llm.generate(prompts, params, use_tqdm=False)
        answers = []
        for q, q_ids, out in zip(questions, ids, outputs):
            lp = out.outputs[0].logprobs[0]
            answers.append(probs_from_logprobs(q, np.array([lp[i].logprob for i in q_ids])))
        return answers


def stream_request(context: list[Message], stream: Stream) -> tuple[list[Message], list[tuple[np.ndarray, str]]]:
    """The messages and audio items for a stream: its audio is a user message after the context."""
    if any(m.audio is not None and len(m.audio) < MIN_AUDIO for m in context):
        raise ValueError("each context audio must be at least 0.1 s long")
    earlier = [_item(features.pad_reflect(m.audio)) for m in context if m.audio is not None]
    return [*context, Message("user", audio=_STREAM_PLACEHOLDER)], earlier + stream.items()


_STREAM_PLACEHOLDER = np.zeros(0, np.float32)
