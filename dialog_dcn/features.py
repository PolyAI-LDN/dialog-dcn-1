"""Log-mel features that come out the same whether audio is sent as one clip or as consecutive pieces.

The Qwen2.5-Omni audio encoder works in fixed 2 s windows that never look across each other, so audio sent in
pieces encodes exactly like the whole clip, as long as each piece's features match the whole clip's. Whisper's
stock feature extractor breaks that in two ways, and the server fixes both:

- Its floor is each item's loudest value minus 8, so the same audio gets different features in a different item.
  The server uses one absolute floor instead.
- Its STFT pads each item's edges by reflection, so frames near an edge differ from the same frames inside a longer
  clip. Every audio item the server sends to vLLM carries MARGIN samples of real audio on each side, and the frames
  those samples add are dropped. At the true start and end of a recording the margin is reflected audio, which
  reproduces the stock centred STFT.
"""

import numpy as np
import torch
from transformers import BatchFeature, WhisperFeatureExtractor

N_FFT, HOP = 400, 160
MARGIN = 2 * HOP  # covers the STFT's reach past an item edge (N_FFT // 2) in whole frames
SAMPLES_PER_WINDOW = 200 * HOP  # one 2 s encoder window; pieces must be a whole number of windows to line up


def pad_reflect(audio: np.ndarray) -> np.ndarray:
    """A whole recording as one audio item: reflected margins on both sides."""
    return np.pad(audio, MARGIN, mode="reflect")


def log_mel(fe: WhisperFeatureExtractor, item: np.ndarray, floor: float | None) -> torch.Tensor:
    """Whisper log-mel of an item that carries MARGIN extra samples on each side, with those frames dropped."""
    x = torch.from_numpy(np.asarray(item, dtype=np.float32))
    stft = torch.stft(x, N_FFT, HOP, window=torch.hann_window(N_FFT), return_complex=True)
    mel = torch.from_numpy(fe.mel_filters).float().T @ (stft[..., :-1].abs() ** 2)
    log_spec = torch.clamp(mel, min=1e-10).log10()[:, MARGIN // HOP : -(MARGIN // HOP)]
    floor_t = torch.tensor(floor) if floor is not None else log_spec.max() - 8.0
    return (torch.maximum(log_spec, floor_t) + 4.0) / 4.0


def install(floor: float | None) -> None:
    """Make every WhisperFeatureExtractor in this process expect margins and use `floor` (None: stock floor)."""

    def call(self, raw_speech, return_tensors=None, **_kwargs) -> BatchFeature:
        items = raw_speech if isinstance(raw_speech, (list, tuple)) else [raw_speech]
        feats = [log_mel(self, np.asarray(a).reshape(-1), floor) for a in items]
        n = max(f.shape[1] for f in feats)
        input_features = torch.zeros(len(feats), feats[0].shape[0], n)
        attention_mask = torch.zeros(len(feats), n, dtype=torch.int32)
        for i, f in enumerate(feats):
            input_features[i, :, : f.shape[1]] = f
            attention_mask[i, : f.shape[1]] = 1
        out = {"input_features": input_features, "attention_mask": attention_mask}
        return BatchFeature(out if return_tensors == "pt" else {k: v.numpy() for k, v in out.items()})

    WhisperFeatureExtractor.__call__ = call
