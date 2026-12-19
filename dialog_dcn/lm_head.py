"""Prune vLLM's lm_head at load time to the single-token option letters.

Dialog-DCN-1 only reads single-token logprobs for option letters (LETTERS, up to 86 options) and renormalises them over
the question's options, where the full-vocabulary logsumexp cancels identically. Gathering only those rows into a
Tensor-Core-padded lm_head frees unused head weights before vLLM profiles memory and allocates the KV cache (594 MiB on
30B-A3B, ~1.01 GiB on 7B) and shrinks logits projection and log-softmax by >1,000x across all model sizes.

The same load hook makes the lm_head output fp32 logits, so option probabilities vary smoothly.
"""

from __future__ import annotations

import contextlib
import gc
import logging
import os
import threading
from collections.abc import Iterator
from dataclasses import dataclass

from dialog_dcn.prompt import LETTERS

logger = logging.getLogger(__name__)

# vLLM's sampler warmup runs with top_k=50; require at least this many gathered option rows.
_MIN_PRUNED_OPTIONS = 50
_PAD_TO = 64
_LOAD_LOCK = threading.Lock()


@dataclass
class PruneState:
    pruned: bool = False


def option_id_map(tokenizer) -> tuple[list[int], dict[int, int]]:
    """Every single-token option letter id in LETTERS order, plus original_id -> pruned index."""
    ids: list[int] = []
    remap: dict[int, int] = {}
    for letter in LETTERS:
        encoded = tokenizer.encode(letter, add_special_tokens=False)
        if len(encoded) == 1 and encoded[0] not in remap:
            remap[encoded[0]] = len(ids)
            ids.append(encoded[0])
    return ids, remap


def prune_model(model, option_ids: list[int], remap: dict[int, int]) -> bool:
    """Replace the model's lm_head with one holding only `option_ids`, returning True if applied."""
    import torch
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )

    if len(option_ids) < _MIN_PRUNED_OPTIONS:
        return False

    lm = getattr(model, "language_model", model)
    old_head = getattr(lm, "lm_head", None)
    old_lp = getattr(lm, "logits_processor", None)
    if old_head is None or old_lp is None or not hasattr(old_head, "weight"):
        return False
    if getattr(old_lp, "logits_as_input", False):
        return False
    if getattr(old_head, "tp_size", 1) != 1:
        return False
    if not isinstance(
        getattr(old_head, "quant_method", None),
        (UnquantizedEmbeddingMethod, UnquantizedLinearMethod),
    ):
        return False

    weight = old_head.weight
    if weight.ndim != 2 or max(option_ids) >= weight.shape[0]:
        return False

    n = len(option_ids)
    bias = getattr(old_head, "bias", None)
    new_head = ParallelLMHead(
        num_embeddings=n,
        embedding_dim=weight.shape[1],
        bias=bias is not None,
        params_dtype=weight.dtype,
        org_num_embeddings=n,
        padding_size=_PAD_TO,
        disable_tp=True,
    ).to(device=weight.device)

    idx = torch.tensor(option_ids, dtype=torch.long, device=weight.device)
    with torch.no_grad():
        new_head.weight.zero_()
        new_head.weight[:n].copy_(weight.index_select(0, idx))
        if bias is not None and new_head.bias is not None:
            new_head.bias.zero_()
            new_head.bias[:n].copy_(bias.index_select(0, idx))

    new_head.quant_method.process_weights_after_loading(new_head)

    changes = [(old_lp, "vocab_size", n), (old_lp, "org_vocab_size", n)]
    # Gemma 4 applies index_fill_ with _suppress_token_ids after compute_logits.
    suppress = getattr(model, "_suppress_token_ids", None)
    if suppress:
        remapped = [remap[t] for t in suppress if t in remap]
        changes.append((model, "_suppress_token_ids", remapped or None))
        if hasattr(model, "_suppress_token_ids_cache"):
            changes.append((model, "_suppress_token_ids_cache", {}))

    # If a vLLM attribute changed or is read-only, undo only the writes that succeeded.
    with contextlib.ExitStack() as rollback:
        for obj, name, value in changes:
            old = getattr(obj, name)
            setattr(obj, name, value)
            rollback.callback(setattr, obj, name, old)
        lm.lm_head = new_head
        rollback.pop_all()
    return True


def set_fp32_logits(model) -> bool:
    """Project each unquantized lm_head into fp32, so option log-odds aren't rounded to bf16's 0.125 grid."""
    import torch
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

    changed = False
    # Set on the module itself: vLLM builds some language models from a nested config that hf_overrides don't reach.
    for module in model.modules():
        processor = getattr(module, "logits_processor", None)
        method = getattr(getattr(module, "lm_head", None), "quant_method", None)
        # vLLM only supports an fp32 head_dtype for an unquantized lm_head.
        if isinstance(processor, LogitsProcessor) and isinstance(
            method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
        ):
            processor.head_dtype = torch.float32
            changed = True
    if not changed:
        logger.warning("Found no unquantized lm_head, so option probabilities keep the model's dtype")
    return changed


@contextlib.contextmanager
def adapt_on_load(option_ids: list[int], remap: dict[int, int], fp32_logits: bool = False) -> Iterator[PruneState]:
    """Hook vLLM's BaseModelLoader.load_model to prune lm_head and set fp32 logits before KV-cache memory profiling.

    Pruning needs at least _MIN_PRUNED_OPTIONS option ids; pass none to only set fp32 logits.
    """
    import torch
    from vllm.model_executor.model_loader.base_loader import BaseModelLoader

    state = PruneState()
    prune = len(option_ids) >= _MIN_PRUNED_OPTIONS
    if not (prune or fp32_logits):
        yield state
        return

    with _LOAD_LOCK:
        upstream = BaseModelLoader.load_model
        owner_pid = os.getpid()
        owner = threading.current_thread()

        def load_model(self, vllm_config, model_config, prefix: str = ""):
            model = upstream(self, vllm_config, model_config, prefix=prefix)
            # A fork inherits the hook and thread identity, but can't tell the parent to remap option ids.
            if os.getpid() != owner_pid or threading.current_thread() is not owner:
                return model
            if fp32_logits:
                set_fp32_logits(model)
            if not prune:
                return model
            try:
                if not prune_model(model, option_ids, remap):
                    return model
                state.pruned = True
            except Exception:
                logger.warning("Could not prune lm_head, keeping the full vocabulary", exc_info=True)

            # Release the old head or failed replacement before vLLM sizes the KV cache.
            gc.collect()
            accelerator = getattr(torch, "accelerator", torch.cuda)
            if accelerator.is_available():
                accelerator.empty_cache()
            return model

        BaseModelLoader.load_model = load_model
        try:
            yield state
        finally:
            BaseModelLoader.load_model = upstream
