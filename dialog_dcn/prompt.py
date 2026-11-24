"""Conversations, questions, the prompt around them, and reading the answer.

The model reads a conversation, as a list of messages, and answers multiple-choice questions about it. Messages can be
system prompts, the agent's turns as text, or user turns carrying audio and optional text. The question goes in a
system turn after the leading system prompts and before the rest of the conversation, written the way the training
data writes it:

    Question: Is this a music recording?
    Options:
    (A) Yes.
    (B) No.
    Answer with the letter of one option only.

Options are used exactly as written. Training wrote yes/no options as "Yes." and "No.", so write them that way.

The last audio in the conversation is the audio the question is about. When you stream, it is the audio that grows.
"""

from dataclasses import dataclass, field

import numpy as np

AUDIO_TOKEN = "<|AUDIO|>"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
ROLES = ("system", "user", "assistant")


@dataclass
class Message:
    """One turn. `audio` (16 kHz mono float32) is for user turns; it comes before the turn's text."""

    role: str
    text: str = ""
    audio: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}, got {self.role!r}")
        if self.audio is not None and self.role != "user":
            raise ValueError("only user messages carry audio")


@dataclass
class Question:
    text: str
    options: list[str]
    id: str = field(default="")

    def __post_init__(self) -> None:
        if not 2 <= len(self.options) <= len(LETTERS):
            raise ValueError(f"a question needs 2 to {len(LETTERS)} options, got {len(self.options)}")

    @classmethod
    def from_dict(cls, d: dict) -> "Question":
        return cls(text=d["text"], options=list(d["options"]), id=d.get("id", ""))


def question_text(q: Question) -> str:
    options = "\n".join(f"({LETTERS[i]}) {option.strip()}" for i, option in enumerate(q.options))
    return f"Question: {q.text.strip()}\nOptions:\n{options}\nAnswer with the letter of one option only."


def chat_messages(messages: list[Message], q: Question) -> list[dict]:
    """The conversation with the question inserted, as chat-template messages."""
    n_system = next((i for i, m in enumerate(messages) if m.role != "system"), len(messages))
    out = [{"role": "system", "content": m.text.strip()} for m in messages[:n_system]]
    out.append({"role": "system", "content": question_text(q)})
    for m in messages[n_system:]:
        if m.role == "user":
            blocks = [{"type": "audio"}] if m.audio is not None else []
            blocks += [{"type": "text", "text": m.text.strip()}] if m.text.strip() else []
            out.append({"role": "user", "content": blocks})
        else:
            out.append({"role": m.role, "content": m.text.strip()})
    return out


def render(processor, messages: list[Message], q: Question, last_audio_items: int = 1) -> str:
    """The prompt text, with the last audio split into `last_audio_items` consecutive audio items.

    Consecutive items share one audio span, so the model reads them as one continuous clip. Only the last audio
    grows while streaming, and everything before it stays the same, so earlier updates' prompts stay cached.
    """
    text = processor.apply_chat_template(chat_messages(messages, q), tokenize=False, add_generation_prompt=True)
    n_audio = sum(m.audio is not None for m in messages)
    if text.count(AUDIO_TOKEN) != n_audio or n_audio == 0:
        raise ValueError("the conversation needs at least one user message with audio")
    head, _, tail = text.rpartition(AUDIO_TOKEN)
    return head + AUDIO_TOKEN * last_audio_items + tail


def option_token_ids(tokenizer, n_options: int) -> list[int]:
    ids = [tokenizer.convert_tokens_to_ids(letter) for letter in LETTERS[:n_options]]
    if any(i is None or i == tokenizer.unk_token_id for i in ids):
        raise ValueError("option letters must each be a single token")
    return ids


def probs_from_logprobs(q: Question, logprobs: np.ndarray) -> dict[str, float]:
    """Renormalise the answer-letter log-probabilities over the options."""
    p = np.exp(logprobs - logprobs.max())
    p /= p.sum()
    return {option: float(p[i]) for i, option in enumerate(q.options)}
