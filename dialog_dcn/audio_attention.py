"""Qwen2.5-Omni audio optimization for the tested non-FlashAttention path.

Transformers splits Q/K/V using ``cu_seqlens.diff().tolist()`` in every
encoder layer. Compute the same split sizes once per encoder invocation and
pass Python metadata through the layers, avoiding 96 small device reads on
the 32-layer 7B audio tower. Tensor operations and attention are unchanged.
"""

from functools import wraps

import transformers
from packaging.version import Version

# Older Transformers releases retain their original encoder implementation.
MIN_TRANSFORMERS_VERSION = Version("5.22.2")


def split_lengths(feature_lengths: list[int], window: int) -> list[int]:
    """Lengths after the stride-2 conv, in exactly the encoder's chunk order."""
    return [(min(window, length - start) + 1) // 2 for length in feature_lengths for start in range(0, length, window)]


def install() -> bool:
    """Install on Transformers >=5.22.2; leave older versions unchanged."""
    if Version(transformers.__version__) < MIN_TRANSFORMERS_VERSION:
        return False
    from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as model

    attention = model.Qwen2_5OmniAudioAttention
    encoder = model.Qwen2_5OmniAudioEncoder
    if getattr(attention, "_dialog_dcn_split_cache", False):
        return True
    original_encoder = encoder.forward
    original_attention = attention.forward

    @wraps(original_encoder)
    def encoder_forward(self, *args, **kwargs):
        if not model.is_flash_attention_requested(self.config):
            lengths = kwargs.get("feature_lens", args[1] if len(args) > 1 else None)
            if lengths is not None:
                # One CPU read per encoder invocation, rather than three per layer.
                kwargs["_dialog_dcn_split_lengths"] = split_lengths(lengths.tolist(), self.n_window * 2)
        return original_encoder(self, *args, **kwargs)

    @wraps(original_attention)
    def attention_forward(self, hidden_states, cu_seqlens, max_seqlen=None, **kwargs):
        lengths = kwargs.pop("_dialog_dcn_split_lengths", None)
        if lengths is None or model.is_flash_attention_requested(self.config):
            return original_attention(self, hidden_states, cu_seqlens, max_seqlen=max_seqlen, **kwargs)
        seq_length, _ = hidden_states.size()
        if sum(lengths) != seq_length:
            raise ValueError("precomputed audio split lengths do not match the encoder sequence")
        query = self.q_proj(hidden_states).reshape(seq_length, self.num_heads, -1)
        key = self.k_proj(hidden_states).reshape(seq_length, self.num_heads, -1)
        value = self.v_proj(hidden_states).reshape(seq_length, self.num_heads, -1)
        query, key, value = [x.transpose(0, 1).unsqueeze(0) for x in (query, key, value)]
        attention_fn = model.ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, model.eager_attention_forward
        )
        splits = [x.split(lengths, dim=2) for x in (query, key, value)]
        outputs = [
            attention_fn(
                self,
                q,
                k,
                v,
                attention_mask=None,
                scaling=self.scaling,
                dropout=0.0 if not self.training else self.attention_dropout,
                is_causal=False,
                **kwargs,
            )[0]
            for q, k, v in zip(*splits)
        ]
        output = model.torch.cat(outputs, dim=1).reshape(seq_length, -1).contiguous()
        return self.out_proj(output)

    encoder.forward = encoder_forward
    attention.forward = attention_forward
    attention._dialog_dcn_split_cache = True
    return True
