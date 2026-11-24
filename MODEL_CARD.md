---
# SKELETON: Hugging Face model card. Every TBD is filled in at release.
license: other            # TBD
license_name: TBD
library_name: transformers
pipeline_tag: audio-text-to-text
language:
- en
tags:
- audio
- decision-model
- voice-agents
- turn-taking
- speech
base_model: TBD
---

# Dialog-DCN-1

Dialog-DCN-1 answers questions about a phone call while the call is still going. You send it the call audio as it
arrives, with a multiple-choice question, and it returns a probability for each answer. We release the weights, so you
run it on your own GPU next to your existing voice agent.

<video controls width="720" src="examples/phone-menu/video.mp4"></video>

## Model details

| Property | Value |
|---|---|
| Developed by | PolyAI |
| Model type | Audio-native decision model (audio + text in, a probability per answer option out) |
| Input | Call audio, optional system prompt and conversation history, a multiple-choice question |
| Output | One probability per option letter, from a single forward pass |
| Base model | TBD |
| Licence | TBD |

## Downloads

| Variant | Size | Link |
|---|---|---|
| bf16 | TBD | TBD |
| W8A8-INT8 | TBD | TBD |
| W4A16 (if it passes the check below) | TBD | TBD |
| GGUF (after launch) | TBD | TBD |

## Hardware

| Variant | Weights size | Runs on | Question sets / s per GPU |
|---|---|---|---|
| bf16 | TBD | TBD | TBD |
| W8A8-INT8 | TBD | TBD | TBD |
| W4A16 (if it passes the check below) | TBD | TBD | TBD |

W4A16 ships at launch only if its answers match bf16 on at least 98% of questions in our decision benchmark, including answers given while the audio streams in. GGUF may follow after launch. bf16, W8A8-INT8 and W4A16 load in vLLM.

Measured with a throughput benchmark of the release model. Setup details TBD.

## Intended uses

- **Decisions inside a voice agent**, next to your own LLM: when to take the turn, whether the caller is talking to the
  agent, whether the same person is still speaking, whether a voicemail or phone menu answered.
- **Judging calls** after they end: tagging or scoring a recorded call with questions you write.
- **Reward signals** for reinforcement learning, since each answer is a probability.
- **A listening tool for other agents**, such as coding agents and assistants like PolyAI's Wren.

### Out of scope

TBD.

## How to use

```python
# TBD: load the weights, ask one question on one clip, read the option probabilities.
```

You can ask the same question again each time new audio arrives. TBD: streaming example.

## Evaluation

Accuracy on held-out test sets. TBD.

| Task | What it measures | Dialog-DCN-1 |
|---|---|---|
| Turn status | Complete, ongoing or empty, asked as the audio arrives | TBD |
| Speaker identity | Whether two clips are the same speaker, and which of several people is speaking | TBD |
| Caller aside | Talking to the agent or to someone else | TBD |
| Keyword said | Whether the caller said a given word | TBD |
| Telephony tones | Voicemail beep, ringing, busy, keypad tones | TBD |
| Timeline | What happened when: counts, gaps, order of sounds | TBD |
| Judge decisions | Questions a call reviewer would ask about the conversation | TBD |

Full tables: TBD (link to the landing page).

## Training data

TBD.

## Limitations

TBD.

## Citation

TBD.
