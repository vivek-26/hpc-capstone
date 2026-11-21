"""Pythia model construction.

Design choices (and why):

* **Random initialisation, no checkpoint download.** Memory and step time do not depend on the
  weights' values (only memory and time are measured), and skipping the download saves paid pod time. Only the
  tiny ``config.json`` is fetched from the Hugging Face Hub.
* **Built on the meta device, then materialised.** No full-size CPU copy is ever made. Under
  FSDP the model is sharded *before* materialisation, so each GPU only ever allocates its shard;
  this is what makes models larger than one GPU constructible at all.
* **Deterministic, sharding-independent weights.** Each parameter is filled from its own
  generator seeded by ``(seed, parameter name)``, always generated on the compute device. A
  single GPU, DDP, ZeRO-1 and FSDP (with or without CPU offload) therefore start from
  bit-identical weights, which the correctness comparisons rely on.
* **Activation checkpointing by wrapping modules** with PyTorch's ``checkpoint_wrapper``
  (non-reentrant), so ``full``, ``every_k`` and attention-only (``attn``) variants share one
  mechanism and compose with FSDP the same way torchtitan does.
* **Causal SDPA without a materialised mask** (``attention: sdpa``, the default). Hugging Face
  transformers 4.57 builds a full ``[B, 1, S, S]`` boolean causal mask whenever no
  ``attention_mask`` is passed: its packed-sequence check on ``position_ids`` never returns None,
  which disables the shortcut that would call SDPA with ``is_causal=True``. With an explicit mask,
  SDPA cannot use FlashAttention; it falls back to the memory-efficient kernel computing every
  tile, and the mask is rebuilt on the CPU every forward. Every sequence here is full-length with
  no padding or packing, so plain causal attention is exactly the same math: ``sdpa`` registers an
  attention function that always calls SDPA with ``is_causal=True`` and a mask function that
  builds nothing. SDPA then picks FlashAttention where it supports the dtype and head dimension
  (BF16/FP16), and otherwise its causal memory-efficient kernel (e.g. FP32). ``sdpa_masked``
  keeps Hugging Face's default path, for a before/after comparison (the first GPU session found HF's path disables FlashAttention).
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import torch
from torch import nn

TINY = "tiny"
CAUSAL_SDPA = "hpc_sdpa_causal"  # registered with transformers below
ATTN_IMPL = {"sdpa": CAUSAL_SDPA, "sdpa_masked": "sdpa", "eager": "eager"}
_registered = False


def register_causal_sdpa() -> None:
    """Register ``CAUSAL_SDPA`` with transformers' attention and mask interfaces (idempotent)."""
    global _registered
    if _registered:
        return
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.masking_utils import AttentionMaskInterface

    def causal_sdpa(module, query, key, value, attention_mask, **kwargs):
        kwargs.pop("is_causal", None)
        return sdpa_attention_forward(module, query, key, value, None, is_causal=True, **kwargs)

    def no_mask(*args, **kwargs):
        return None  # nothing to build: the attention function above is causal by construction

    AttentionInterface.register(CAUSAL_SDPA, causal_sdpa)
    AttentionMaskInterface.register(CAUSAL_SDPA, no_mask)
    _registered = True


def hf_config(name: str):
    """GPTNeoXConfig for a Pythia size (e.g. ``pythia-1.4b``) or the local ``tiny`` test model."""
    from transformers import AutoConfig, GPTNeoXConfig

    if name == TINY:
        cfg = GPTNeoXConfig(
            vocab_size=512, hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
            intermediate_size=256, max_position_embeddings=2048, rotary_pct=0.25,
            use_parallel_residual=True, tie_word_embeddings=False,
        )
    else:
        repo = name if "/" in name else f"EleutherAI/{name}"
        cfg = AutoConfig.from_pretrained(repo)
    cfg.use_cache = False
    # Pythia uses no dropout; make sure, so recomputation in checkpointing is exact.
    cfg.attention_dropout = 0.0
    cfg.hidden_dropout = 0.0
    return cfg


def build_meta(name: str, attention: str, dtype: torch.dtype) -> nn.Module:
    from transformers import AutoModelForCausalLM

    cfg = hf_config(name)
    impl = ATTN_IMPL[attention]
    if impl == CAUSAL_SDPA:
        register_causal_sdpa()
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation=impl, dtype=dtype)
    return model


def layers(model: nn.Module) -> nn.ModuleList:
    return model.gpt_neox.layers


# ----------------------------------------------------------------------------------------------
# Activation checkpointing
# ----------------------------------------------------------------------------------------------
def checkpointed_layer_indices(n_layers: int, mode: str, every: int) -> list[int]:
    if mode == "full":
        return list(range(n_layers))
    if mode == "every_k":
        return [i for i in range(n_layers) if i % every == 0]
    return []


def apply_checkpointing(model: nn.Module, mode: str, every: int = 2) -> dict:
    """Wrap transformer blocks (or their attention) so activations are recomputed in backward."""
    if mode == "none":
        return {"checkpointed_layers": 0, "checkpointed_attention": 0}
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

    blocks = layers(model)
    if mode == "attn":
        for blk in blocks:
            blk.attention = checkpoint_wrapper(blk.attention)
        return {"checkpointed_layers": 0, "checkpointed_attention": len(blocks)}
    idx = checkpointed_layer_indices(len(blocks), mode, every)
    for i in idx:
        blocks[i] = checkpoint_wrapper(blocks[i])
    return {"checkpointed_layers": len(idx), "checkpointed_attention": 0}


# ----------------------------------------------------------------------------------------------
# Materialisation and deterministic initialisation
# ----------------------------------------------------------------------------------------------
def canonical_name(name: str) -> str:
    return name.replace("_checkpoint_wrapped_module.", "")


def _param_seed(seed: int, name: str) -> int:
    return (seed * 1_000_003 + zlib.crc32(canonical_name(name).encode())) % (2**63 - 1)


def _init_value(name: str, shape, dtype, compute_device, std: float, seed: int) -> torch.Tensor:
    lname = canonical_name(name)
    if lname.endswith("bias"):
        return torch.zeros(shape, dtype=dtype, device=compute_device)
    if "layernorm" in lname or "layer_norm" in lname or lname.endswith("final_layer_norm.weight"):
        return torch.ones(shape, dtype=dtype, device=compute_device)
    gen = torch.Generator(device=compute_device).manual_seed(_param_seed(seed, name))
    full = torch.empty(shape, dtype=torch.float32, device=compute_device)
    full.normal_(0.0, std, generator=gen)
    return full.to(dtype)


@torch.no_grad()
def materialize(model: nn.Module, param_device: torch.device, compute_device: torch.device, seed: int) -> None:
    """Allocate real storage for a meta model and fill it deterministically.

    ``param_device`` is where parameters live (CPU under FSDP CPU offload); buffers (RoPE
    frequencies) always go to ``compute_device``.
    """
    from torch.distributed.tensor import DTensor

    model.to_empty(device=param_device)
    std = getattr(model.config, "initializer_range", 0.02)
    for name, p in model.named_parameters():
        if isinstance(p, DTensor):
            full = _init_value(name, p.shape, p.dtype, compute_device, std, seed)
            local = p.to_local()
            placements = p.placements
            if len(placements) == 1 and placements[0].is_shard() and placements[0].dim == 0:
                mesh = p.device_mesh
                chunks = torch.chunk(full, mesh.size(), dim=0)
                rank = mesh.get_local_rank()
                src = chunks[rank] if rank < len(chunks) else full[:0]
                local.copy_(src.to(local.device))
            else:  # replicated (or other) placement
                local.copy_(full.to(local.device))
        else:
            p.copy_(_init_value(name, p.shape, p.dtype, compute_device, std, seed).to(p.device))
    # Non-persistent buffers (RoPE inverse frequencies) are recomputed on the compute device.
    for module in model.modules():
        if hasattr(module, "rope_init_fn") and hasattr(module, "inv_freq"):
            inv_freq, scaling = module.rope_init_fn(module.config, compute_device)
            module.register_buffer("inv_freq", inv_freq, persistent=False)
            module.original_inv_freq = module.inv_freq
            module.attention_scaling = scaling
    for module in model.modules():
        for bname, buf in list(module._buffers.items()):
            if buf is not None and buf.device != compute_device:
                module._buffers[bname] = buf.to(compute_device)


# ----------------------------------------------------------------------------------------------
# Parameter counts (used for FLOPs, MFU and the memory model)
# ----------------------------------------------------------------------------------------------
@dataclass
class ParamCounts:
    total: int
    embedding_in: int
    unembedding: int
    per_layer: int
    attention_per_layer: int
    n_layers: int
    hidden: int
    heads: int
    vocab: int
    intermediate: int

    @property
    def non_embedding(self) -> int:
        """Parameters that take part in matmuls (everything except the input embedding lookup)."""
        return self.total - self.embedding_in


def count_params(name: str) -> ParamCounts:
    """Exact parameter counts from a meta-device model (no memory allocated)."""
    model = build_meta(name, "sdpa", torch.float32)
    cfg = model.config
    blk = layers(model)[0]
    numel = lambda m: sum(p.numel() for p in m.parameters())
    return ParamCounts(
        total=numel(model),
        embedding_in=model.gpt_neox.embed_in.weight.numel(),
        unembedding=model.embed_out.weight.numel(),
        per_layer=numel(blk),
        attention_per_layer=numel(blk.attention),
        n_layers=cfg.num_hidden_layers,
        hidden=cfg.hidden_size,
        heads=cfg.num_attention_heads,
        vocab=cfg.vocab_size,
        intermediate=cfg.intermediate_size,
    )
