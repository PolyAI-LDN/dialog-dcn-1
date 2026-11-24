"""Questions, the prompt around them, and reading the answer.

The question is a system turn before the audio, written the way the training data writes it:

    Question: Is this a music recording?
    Options:
    (A) Yes.
    (B) No.
    Answer with the letter of one option only.
"""

from dataclasses import dataclass, field

import numpy as np

AUDIO_TOKEN = "<|AUDIO|>"
LETTERS = "ABCDEFGHIJKLMNOPQRST"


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


def _sentence(text: str) -> str:
    text = text.strip()
    return text if text[-1:] in ".?!" else text + "."


def question_text(q: Question) -> str:
    options = "\n".join(f"({LETTERS[i]}) {_sentence(option)}" for i, option in enumerate(q.options))
    return f"Question: {q.text.strip()}\nOptions:\n{options}\nAnswer with the letter of one option only."


def render(processor, q: Question, n_audio_items: int = 1) -> str:
    """The question goes before the audio, so streaming updates only add audio to the end of the prompt.

    Consecutive audio items share one audio span: the model reads them as one continuous clip.
    """
    messages = [
        {"role": "system", "content": question_text(q)},
        {"role": "user", "content": [{"type": "audio"}]},
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    assert text.count(AUDIO_TOKEN) == 1, text
    return text.replace(AUDIO_TOKEN, AUDIO_TOKEN * n_audio_items)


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
