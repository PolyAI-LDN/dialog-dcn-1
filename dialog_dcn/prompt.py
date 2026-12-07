"""Conversations, questions, the prompt around them, and reading the answer.

The model reads a conversation, as a list of messages, and answers multiple-choice questions about it. Messages can be
system prompts, the agent's turns as text, or user turns carrying audio and optional text. The question goes in a
system turn after the conversation, so several questions about the same audio share every token before the question
and the server processes that audio once for all of them. It looks like this:

    Question: Is this a music recording?
    Options:
    (A) Yes.
    (B) No.
    Answer with the letter of one option only.

Options are labelled A–Z, then a–z, α–ω and 0–9, up to 86. Options are used exactly as written. Write yes/no options
as "Yes." and "No.".

The last audio in the conversation is the audio the question is about. When you stream, it is the audio that grows.
"""

from dataclasses import dataclass, field

import numpy as np

# Option labels, up to 86 options. The answer is read from one token, so each label must be a single token.
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyzαβγδεζηθικλμνξοπρστυφχψω0123456789"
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
    """The conversation followed by the question, as chat-template messages."""
    out = []
    for m in messages:
        if m.role == "user":
            blocks = [{"type": "audio"}] if m.audio is not None else []
            blocks += [{"type": "text", "text": m.text.strip()}] if m.text.strip() else []
            out.append({"role": "user", "content": blocks})
        else:
            out.append({"role": m.role, "content": m.text.strip()})
    out.append({"role": "system", "content": question_text(q)})
    return out


def render(
    processor, messages: list[Message], q: Question, audio_items: list[int] | None = None, span=("", "")
) -> str:
    """The prompt text, with each audio split into its count in `audio_items` of consecutive audio items (default 1).

    Consecutive items share one audio span, so the model reads them as one continuous clip. Only the last audio
    grows while streaming, and everything before it stays the same, so earlier updates' audio stays cached. `span`
    is written around each audio's items, for a template that leaves it to the processor.
    """
    text = processor.apply_chat_template(chat_messages(messages, q), tokenize=False, add_generation_prompt=True)
    n_audio = sum(m.audio is not None for m in messages)
    token = processor.audio_token
    parts = text.split(token)
    if len(parts) - 1 != n_audio or n_audio == 0:
        raise ValueError("the conversation needs at least one user message with audio")
    counts = audio_items or [1] * n_audio
    if len(counts) != n_audio:
        raise ValueError(f"audio_items has {len(counts)} counts for {n_audio} audios")
    return parts[0] + "".join(span[0] + token * c + span[1] + p for c, p in zip(counts, parts[1:]))


def option_token_ids(tokenizer, n_options: int) -> list[int]:
    # encode, not convert_tokens_to_ids: byte-level vocabularies store non-ASCII letters like "α" as byte strings.
    ids = [tokenizer.encode(letter, add_special_tokens=False) for letter in LETTERS[:n_options]]
    if any(len(i) != 1 for i in ids):
        raise ValueError("option letters must each be a single token")
    return [i[0] for i in ids]


def probs_from_logprobs(q: Question, logprobs: np.ndarray) -> dict[str, float]:
    """Renormalise the answer-letter log-probabilities over the options."""
    p = np.exp(logprobs - logprobs.max())
    p /= p.sum()
    return {option: float(p[i]) for i, option in enumerate(q.options)}
