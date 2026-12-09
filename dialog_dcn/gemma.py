"""E4B (Gemma 4) audio items that carry their own encoder context, so pieces encode like the whole recording.

The E4B audio encoder looks back 193 tokens (7.7 s) and one 40 ms token ahead, so a piece encoded on its own differs
from that stretch of the whole recording. Each piece is sent with up to 8 s of the audio before it and one token
after it, and only the piece's own tokens are kept. Every kept token then saw what it would have seen in the whole
recording, and consecutive pieces in one <|audio> ... <audio|> span give the whole recording's tokens.

How much of an item is context travels in the item itself: a 160-sample header (MAGIC, then the leading and trailing
token counts to drop) before the audio. vLLM's processor then sees the context of an item it serves from its cache
too. The patch strips the header, makes the placeholder the item's own tokens only (with no <|audio> or <audio|>
around it, which the prompt writes), and keeps the encoder output's own tokens.
"""

import numpy as np

TOKEN = 640  # samples per audio token
CONTEXT = 200 * TOKEN  # at least the encoder's 193 tokens of reach back
HEADER_SAMPLES = 160
MAGIC = (12345, -12345, 23456, -23456)
SPAN = ("<|audio>", "<audio|>")


def with_header(audio: np.ndarray, lead: int, trail: int) -> np.ndarray:
    head = np.zeros(HEADER_SAMPLES, dtype=np.float32)
    head[:6] = np.array([*MAGIC, lead, trail], dtype=np.float32) / 32768
    return np.concatenate([head, np.asarray(audio, dtype=np.float32)])


def split_header(wav: np.ndarray) -> tuple[int, int, np.ndarray]:
    """The tokens to drop before and after an item's own, and its audio; an item with no header is a whole clip."""
    if len(wav) < HEADER_SAMPLES:
        return 0, 0, wav
    head = np.round(np.asarray(wav[:6], dtype=np.float64) * 32768).astype(np.int64)
    if tuple(head[:4]) != MAGIC:
        return 0, 0, wav
    return int(head[4]), int(head[5]), wav[HEADER_SAMPLES:]


def cut(audio: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """The item for audio[lo:hi] (lo on a token boundary): up to CONTEXT samples before it and one token after it."""
    start = max(lo - CONTEXT, 0)
    end = hi + TOKEN if hi + TOKEN <= len(audio) else hi
    # Always with a header, even (0, 0), so a recording's own first samples are never read as one.
    return with_header(audio[start:end], (lo - start) // TOKEN, (end - hi) // TOKEN)


def install() -> None:
    """Patch vLLM's Gemma 4 processor and model to read the header and keep only each item's own tokens."""
    import torch
    from vllm.model_executor.models import gemma4_mm
    from vllm.multimodal.inputs import MultiModalFieldConfig
    from vllm.multimodal.parse import AudioProcessorItems, MultiModalDataItems
    from vllm.multimodal.processing.processor import PromptReplacement, PromptUpdateDetails

    processor_cls = gemma4_mm.Gemma4MultiModalProcessor
    model_cls = gemma4_mm.Gemma4ForConditionalGeneration
    upstream_apply = processor_cls._apply_hf_processor_main
    upstream_fields = processor_cls._get_mm_fields_config
    upstream_updates = processor_cls._get_prompt_updates
    upstream_embed = model_cls.embed_multimodal
    upstream_process_audio = model_cls._process_audio_input

    def _apply_hf_processor_main(self, mm_items, hf_kwargs):
        if "audio" not in mm_items:
            return upstream_apply(self, mm_items, hf_kwargs)
        items = mm_items.get_items("audio", AudioProcessorItems)
        hf_processor = self.info.get_hf_processor()
        sampling_rate = hf_processor.feature_extractor.sampling_rate
        context, bodies = [], []
        for i in range(items.get_count()):
            lead, trail, body = split_header(items.get(i))
            total = self.info._compute_audio_num_tokens(len(body), sampling_rate, hf_processor.audio_seq_length)
            if lead < 0 or trail < 0 or lead + trail >= total:
                raise ValueError(f"an audio item has {total} tokens and cannot drop {lead} before and {trail} after")
            context.append((lead, trail, total - lead - trail))
            bodies.append(body)
        processed = upstream_apply(
            self, MultiModalDataItems({**mm_items, "audio": AudioProcessorItems(bodies)}), hf_kwargs
        )
        processed["audio_context"] = torch.tensor(context, dtype=torch.long)
        return processed

    def _get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs):
        fields = dict(upstream_fields(self, hf_inputs, hf_processor_mm_kwargs))
        fields["audio_context"] = MultiModalFieldConfig.batched("audio", keep_on_cpu=True)
        return fields

    def _get_prompt_updates(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs):
        updates = [
            u for u in upstream_updates(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs) if u.modality != "audio"
        ]
        if "audio" not in mm_items:
            return updates
        token_id = self.info.get_hf_processor(**hf_processor_mm_kwargs).audio_token_id

        # From the processed outputs, so an item served from the processor cache gets the same placeholder.
        def replacement(i: int):
            own = int(out_mm_kwargs["audio"][i]["audio_context"].data[2])
            return PromptUpdateDetails.select_token_id([token_id] * own, token_id)

        return [*updates, PromptReplacement(modality="audio", target=[token_id], replacement=replacement)]

    def embed_multimodal(self, **kwargs):
        context = kwargs.pop("audio_context", None)
        if isinstance(context, list | tuple):
            context = torch.stack([torch.as_tensor(row) for row in context]) if context else None
        self._audio_context = context
        try:
            return upstream_embed(self, **kwargs)
        finally:
            self._audio_context = None

    def _process_audio_input(self, audio_input):
        encodings = upstream_process_audio(self, audio_input)
        if self._audio_context is None:
            return encodings
        kept = []
        for encoding, (lead, trail, own) in zip(encodings, self._audio_context.tolist(), strict=True):
            tokens = encoding[lead : encoding.shape[0] - trail]
            if tokens.shape[0] != own:
                raise ValueError(f"an audio item kept {tokens.shape[0]} tokens, its placeholder has {own}")
            kept.append(tokens)
        return kept

    processor_cls._apply_hf_processor_main = _apply_hf_processor_main
    processor_cls._get_mm_fields_config = _get_mm_fields_config
    processor_cls._get_prompt_updates = _get_prompt_updates
    model_cls.embed_multimodal = embed_multimodal
    model_cls._process_audio_input = _process_audio_input
    model_cls._audio_context = None
