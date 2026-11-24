# Dialog-DCN-1

Dialog-DCN-1 is PolyAI's open-source audio decision model. It answers multiple-choice questions about audio, such as a
phone call, from the audio itself. You can ask about a recording, or keep asking while a live call streams in.

[Weights on Hugging Face](#) (TBD) · [Landing page](#) (TBD) · [Model card](MODEL_CARD.md)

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

`model.prompt(messages, question)` shows the prompt the checkpoint's chat template makes. There are three more
examples in [`examples/`](examples):

- `ask_questions.py` asks three questions about a recording of keypad tones.
- `streaming_questions.py` streams the booking-reference recording to the server in real time, asks three questions
  together on one stream, and prints the answers as they change.
- `in_context_audio.py` puts voice samples earlier in the conversation and asks who is speaking in the last clip.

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
