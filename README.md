<img src="assets/header.png" alt="Dialog-DCN-1: open-source audio decision model, built for streaming" width="100%">

[![Licence: Apache 2.0](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
[![Weights on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20weights-Dialog--DCN--1-yellow)](https://huggingface.co/collections/PolyAI/dialog-dcn-1-6b17202d7673b011a1c72912)
[![EARS-bench on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20benchmark-EARS--bench-yellow)](https://huggingface.co/datasets/PolyAI/EARS-bench)
[![Landing page](https://img.shields.io/badge/web-poly.ai%2Fdialog--dcn--1-d9ee50)](https://poly.ai/dialog-dcn-1)

Dialog-DCN-1 is PolyAI's family of open-weight audio decision models. They answer multiple-choice questions about
audio, such as a phone call, from the audio itself. You can ask about a recording, or keep asking while a live call
streams in.

## What it was trained on

Here are some of the kinds of task in its training data. You write each question in your own words, so try others
too.

- Turn-taking: whether a speaker has finished, is pausing or is mid-sentence, and how long the gap before a reply is
- Backchannels, barge-ins, background speech and echo
- Who a speaker is addressing
- Speaker counting, diarization and speaker identification from voice samples
- Who said what, and the order of turns and events
- Whether a word or phrase was said, and whether a transcript is correct
- Spelled letters and digits, such as codes, numbers and names
- Emotion, stress and intonation, speaking rate, pitch and loudness
- Comparing two clips
- Language identification and multilingual speech
- Errors and glitches in synthetic speech
- Telephony tones: keypad tones, ringback, busy tones and beeps
- Sounds, changes in sound, and music
- Questions that need reasoning about what was said

## Quick start

Install the code with [uv](https://docs.astral.sh/uv/):

```
git clone https://github.com/PolyAI-LDN/dialog-dcn-1
cd dialog-dcn-1
uv sync
```

The examples use the 7B model. In bf16 it takes about 18 GB of GPU memory, and the first run downloads about 18 GB of
weights.

The model reads a conversation and answers a question about its last audio. The conversation is a list of messages:
system prompts, the agent's turns as text, and user turns with audio. In Python, with Hugging Face transformers:

```python
from dialog_dcn import Message, Question, load_audio
from dialog_dcn.hf import HFModel

model = HFModel()  # downloads PolyAI/Dialog-DCN-1-7B from Hugging Face
messages = [
    Message("system", "You answer the phone for a hotel. Booking references are 6 characters, letters and digits."),
    Message("assistant", "Could I have your booking reference, please?"),
    Message("user", audio=load_audio("examples/testdata/booking-reference.wav")),
]
question = Question("Has the caller finished reading out their booking reference?", ["Yes.", "No."])
print(model.ask(messages, question))  # a probability for each option
```

Save it as `quickstart.py` in the repo folder and run `uv run python quickstart.py`. It prints something like
`{'Yes.': 0.99, 'No.': 0.01}`.

`model.prompt(messages, question)` shows the prompt the checkpoint's chat template makes. The
[`examples/`](examples) folder has more, including asking several questions about one recording, streaming a call to
the server, and putting voice samples earlier in the conversation.

To stream live audio, start the server, which runs the model on vLLM:

```
uv run --extra server python -m dialog_dcn.server --port 8000
```

By default the server runs the checkpoint with 4-bit weights, `PolyAI/Dialog-DCN-1-7B-W4A16`. It downloads about 8 GB
and runs in about 12 GB of GPU memory. vLLM takes 85% of the GPU's memory unless you set `--gpu_memory_utilization`,
for example to 0.3 on a 40 GB GPU. Add `--model PolyAI/Dialog-DCN-1-7B` for the bf16 weights.

`POST /v1/ask` answers questions about recorded audio. `/v1/stream` is a WebSocket: send the conversation so far and
the questions, then 16 kHz 16-bit PCM audio, and it sends back answers about 10 times a second as the audio arrives.
[`dialog_dcn/client.py`](dialog_dcn/client.py) is a small Python client for both, and the server docstring in
[`dialog_dcn/server.py`](dialog_dcn/server.py) describes the messages.

A request can carry 10 minutes of audio, split across clips however you like. A stream hears its most recent audio,
up to whatever the earlier clips leave of those 10 minutes. To allow more, set `--max_audio_seconds`.

## Model sizes

Dialog-DCN-1 comes in three sizes, each with bf16 weights and 4-bit weights (W4A16). We recommend the 4-bit weights on
vLLM. They take far less GPU memory, and we don't expect any drop in accuracy from them. Pass the repo id as `--model`
to the server or as the first argument to `HFModel`.

| Model | bf16 | 4-bit | GPU memory for the 4-bit weights on vLLM |
| --- | --- | --- | --- |
| 7B | `PolyAI/Dialog-DCN-1-7B` | `PolyAI/Dialog-DCN-1-7B-W4A16` | 7 GB |
| 30B-A3B, a mixture of experts with 3B active | `PolyAI/Dialog-DCN-1-30B-A3B` | `PolyAI/Dialog-DCN-1-30B-A3B-W4A16` | 19 GB |
| E4B | `PolyAI/Dialog-DCN-1-E4B` | `PolyAI/Dialog-DCN-1-E4B-W4A16` | 10 GB |

vLLM needs room for the conversation on top of the weights. The bf16 weights take about 18 GB for the 7B, 17 GB for
the E4B and 70 GB for the 30B. The Hugging Face transformers path loads the 30B's 4-bit weights as bf16, so it needs
the 70 GB either way.

The server processes each stretch of a stream's audio once, so an update takes about the same time however long the
stream has run. On an A100 with the 4-bit weights, an update takes about 60 ms on the 7B and 30B and 135 ms on the
E4B.

## Licence

The code in this repository and the model weights on Hugging Face are licensed under Apache 2.0. The code's licence is
in [`LICENSE`](LICENSE). Each model repository has the same `LICENSE`, and a `NOTICE` naming the base model it was
built from.
