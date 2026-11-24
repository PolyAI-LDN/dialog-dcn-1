# Dialog-DCN-1

Dialog-DCN-1 is PolyAI's open-source audio decision model. It answers multiple-choice questions about audio, such as a
phone call, from the audio itself. You can ask about a recording, or keep asking while a live call streams in.

[Weights on Hugging Face](#) (TBD) · [Landing page](#) (TBD) · [Model card](MODEL_CARD.md)

## Quick start

Ask a question about a recording with Hugging Face transformers:

```
uv run python -m dialog_dcn.hf --model MODEL --audio examples/testdata/booking-reference.wav \
    --question "Has the caller finished speaking?" --option "Yes" --option "No"
```

It prints the probability of each option. `MODEL` is a checkpoint folder or Hugging Face repo id (TBD).

To stream live audio, start the server, which runs the model on vLLM:

```
uv run --extra server python -m dialog_dcn.server --model MODEL --port 8000
```

`POST /v1/ask` answers questions about a whole recording. `/v1/stream` is a WebSocket: send the questions, then
16 kHz 16-bit PCM audio, and it sends back answers about 10 times a second as the audio arrives.
`uv run --extra server python examples/stream_file.py` streams a file to it in real time. The server docstring in
[`dialog_dcn/server.py`](dialog_dcn/server.py) describes the messages.

## Licence

TBD.
