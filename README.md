# Dialog-DCN-1

Dialog-DCN-1 is PolyAI's open-source audio decision model. It answers multiple-choice questions about audio, such as a
phone call, from the audio itself. You can ask about a recording, or keep asking while a live call streams in.

[Weights on Hugging Face](#) (TBD) · [Landing page](#) (TBD) · [Model card](MODEL_CARD.md)

## What it was trained on

We trained Dialog-DCN-1 to listen to a call, as well as to follow the words. It can tell whether a caller has
finished, is pausing to think, or is just saying "mm-hm". It hears whether they're talking to the agent or to someone
in the room, and it tells voices apart. It hears how something is said, such as whether a caller sounds frustrated,
which word they stressed, or whether they asked a question. It follows letters and digits read out over the phone,
and whether the caller corrected the agent's read-back. It also hears the other sounds on the line, such as
voicemail beeps, keypad tones, hold music and phone menus. You write each question in your own words, so try
decisions beyond these too.

## Quick start

The model reads a conversation and answers a question about its last audio. The conversation is a list of messages:
system prompts, the agent's turns as text, and user turns with audio. In Python, with Hugging Face transformers:

```python
from dialog_dcn import Message, Question, load_audio
from dialog_dcn.hf import HFModel

model = HFModel(MODEL)  # a checkpoint folder or Hugging Face repo id (TBD)
messages = [
    Message("system", "You answer the phone for a hotel. Booking references are 6 characters, letters and digits."),
    Message("assistant", "Could I have your booking reference, please?"),
    Message("user", audio=load_audio("examples/testdata/booking-reference.wav")),
]
question = Question("Has the caller finished reading out their booking reference?", ["Yes.", "No."])
print(model.ask(messages, question))  # a probability for each option
```

`model.prompt(messages, question)` shows the prompt the checkpoint's chat template makes. The
[`examples/`](examples) folder has more, including asking several questions about one recording, streaming a call to
the server, and putting voice samples earlier in the conversation.

To stream live audio, start the server, which runs the model on vLLM:

```
uv run --extra server python -m dialog_dcn.server --model MODEL --port 8000
```

`POST /v1/ask` answers questions about recorded audio. `/v1/stream` is a WebSocket: send the conversation so far and
the questions, then 16 kHz 16-bit PCM audio, and it sends back answers about 10 times a second as the audio arrives.
[`dialog_dcn/client.py`](dialog_dcn/client.py) is a small Python client for both, and the server docstring in
[`dialog_dcn/server.py`](dialog_dcn/server.py) describes the messages.

## Licence

TBD.
