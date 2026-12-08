<a href="https://poly.ai/dialog-dcn-1"><img src="assets/header.png" alt="Dialog-DCN-1: open-source audio decision model, built for streaming" width="100%"></a>

[![Licence: Apache 2.0](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
[![Weights on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20weights-Dialog--DCN--1-yellow)](https://huggingface.co/collections/PolyAI/dialog-dcn-1-6b17202d7673b011a1c72912)
[![EARS-bench on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20benchmark-EARS--bench-yellow)](https://huggingface.co/datasets/PolyAI/EARS-bench)
[![Model page](https://img.shields.io/badge/model%20page-poly.ai%2Fdialog--dcn--1-d9ee50)](https://poly.ai/dialog-dcn-1)

Dialog-DCN-1 is PolyAI's open-source audio decision model, built for streaming. You ask multiple-choice questions in
your own words, and it answers from the audio as it arrives, updating its answers about 10 times a second. It answers
just as well about a finished recording.

## Quick start

Install the code with [uv](https://docs.astral.sh/uv/):

```
git clone https://github.com/PolyAI-LDN/dialog-dcn-1
cd dialog-dcn-1
uv sync
```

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
`{'Yes.': 0.99, 'No.': 0.01}`. This runs the 7B in bf16, which takes about 18 GB of GPU memory, and the first run
downloads about 18 GB of weights.

`model.prompt(messages, question)` shows the prompt the checkpoint's chat template makes. The
[`examples/`](examples) folder has more, including asking several questions about one recording, streaming a call to
the server, and putting voice samples earlier in the conversation.

## Streaming live audio

To stream live audio, start the server, which runs the model on vLLM:

```
uv run --extra server python -m dialog_dcn.server --port 8000
```

By default the server runs the 7B with 4-bit weights, `PolyAI/Dialog-DCN-1-7B-W4A16`. It downloads about 8 GB and
runs in about 8 GB of GPU memory, so one small GPU is enough. vLLM takes 85% of the GPU's memory unless you set
`--gpu_memory_utilization`, for example to 0.3 on a 40 GB GPU.

`POST /v1/ask` answers questions about recorded audio. `/v1/stream` is a WebSocket: send the conversation so far and
the questions, then 16 kHz 16-bit PCM audio, and it sends back answers about 10 times a second as the audio arrives.
[`dialog_dcn/client.py`](dialog_dcn/client.py) is a small Python client for both, and the server docstring in
[`dialog_dcn/server.py`](dialog_dcn/server.py) describes the messages.
[`examples/streaming_questions.py`](examples/streaming_questions.py) streams a recording to the server.

The server processes each stretch of a stream's audio once, so an update takes about the same time however long the
stream has run. On an A100 with the 4-bit weights, asking four questions after each 100 ms of a call streaming in real
time, the median update takes 85 ms on the 7B and 30B-A3B and 180 ms on the E4B. The
[model page](https://poly.ai/dialog-dcn-1#run) has figures for other GPUs.

The server is built for one user at a time, such as one live call. It runs one update at a time, so each extra stream
makes the others' updates wait. To serve many users at once, we recommend running a separate vLLM server and tuning it
for that load.

A request can carry 10 minutes of audio, split across clips however you like. A stream hears its most recent audio,
up to whatever the earlier clips leave of those 10 minutes. To allow more, set `--max_audio_seconds`.

## Model sizes

Dialog-DCN-1 comes in three sizes, each with bf16 weights and 4-bit weights (W4A16). They're built on
Qwen2.5-Omni-7B, Qwen3-Omni-30B-A3B and Gemma 4 E4B. Start with the 7B, which we recommend for live calls. The 30B-A3B
scores highest overall. We recommend the 4-bit weights on vLLM: they take far less GPU memory, and we don't expect any
drop in accuracy from them. Pass the repo id as `--model` to the server or as the first argument to `HFModel`.

| Model | bf16 | 4-bit | Size of the 4-bit weights |
| --- | --- | --- | --- |
| 7B | `PolyAI/Dialog-DCN-1-7B` | `PolyAI/Dialog-DCN-1-7B-W4A16` | 6.8 GiB |
| 30B-A3B, a mixture of experts with 3B active | `PolyAI/Dialog-DCN-1-30B-A3B` | `PolyAI/Dialog-DCN-1-30B-A3B-W4A16` | 18.1 GiB |
| E4B | `PolyAI/Dialog-DCN-1-E4B` | `PolyAI/Dialog-DCN-1-E4B-W4A16` | 9.6 GiB |

vLLM needs room for the conversation on top of the weights. The bf16 weights are 15.5 GiB for the 7B and 16.1 GiB
for the E4B, and the 30B-A3B needs about 70 GB of GPU memory in bf16. The Hugging Face transformers path loads the
30B-A3B's 4-bit weights as bf16, so it needs the 70 GB either way.

## What you can ask it

You write each question in your own words. These are some of the kinds of question it was trained on.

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

The [model page](https://poly.ai/dialog-dcn-1) has live demos of some of them.

## Results

We released [EARS-bench](https://huggingface.co/datasets/PolyAI/EARS-bench) (Every Answer Requires Sound) with the
models. It has 15,218 questions in 38 sets. All three sizes score above every other model we compared on EARS-bench,
and the 30B-A3B has the highest overall score. On its streaming questions, the 7B scores 0.897 and no other model
scores above 0.64.

The [model page](https://poly.ai/dialog-dcn-1#headline) has the full results, and the EARS-bench
[leaderboard](https://github.com/PolyAI-LDN/EARS-bench#leaderboard) has every model's scores.

## Licence

The code in this repository and the model weights on Hugging Face are licensed under Apache 2.0. The code's licence is
in [`LICENSE`](LICENSE). Each model repository has the same `LICENSE`, and a `NOTICE` naming the base model it was
built from. EARS-bench's data is under CC BY-NC 4.0, and its scorer under Apache 2.0.

## Community

Tell us what you build on our [Discord](https://discord.gg/wvyMKEpjkX).
