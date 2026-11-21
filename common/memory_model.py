"""Analytical memory model: predict before measuring.

All numbers are **bytes per GPU** for *this project's* implementation (so they include details
like FSDP's unsharded working set and autocast's weight-cast cache, not just the ZeRO paper's
idealised formulas). Every ``analyze.py`` plots measured values against these predictions and
the report discusses the gap.

Sources:
* model state: Rajbhandari et al., ZeRO (SC 2020); lecture Week 2 p.8 (16 B/param).
* optimizer-step temporary: measured in E0. PyTorch's default AdamW on CUDA is the
  "foreach" implementation; its step materialises sqrt(v) for every parameter at once, one
  full-size temporary in the dtype of the parameters being updated (+4 B/param for FP32 params,
  exactly +0.65 / +1.62 / +4.04 GB for Pythia-160M / 410M / 1B). It sets the peak once activations
  are small relative to the model (Pythia-1B at micro-batch 1, or any checkpointed run). Fused
  AdamW and bitsandbytes' 8-bit AdamW update tensor by tensor without it; with CPU offload the
  step runs on the CPU.
* activations: Korthikanti et al., "Reducing Activation Recomputation in Large Transformer
  Models" (2022): per layer ``s·b·h·(34 + 5·a·s/h)`` bytes with 16-bit activations, split as
  attention ``11·sbh + 5·a·s²·b``, MLP ``19·sbh``, layer norms ``4·sbh``. Pythia's parallel
  residual changes this slightly; the formula is an approximation and that is part of the
  analysis.
* gradients are not alive during forward/backward (fixed before E2). The harness calls
  ``optimizer.zero_grad(set_to_none=True)`` after every step, so a single-GPU step starts its
  forward with weights + optimizer state (+ master copy) only, and gradients reappear layer by
  layer in backward while activations are freed. E0/E1's phase data show it: Pythia-1B forward
  starts at 12.17 GB = weights + Adam state, not 16.2 GB. The model used to add the gradients
  to the forward/backward peak, which over-predicted it by 4 B/param (1B BF16 AMP: 21.3 GB
  predicted, 17.8 GB measured). Gradients do stay alive through forward/backward when
  (a) DDP / ZeRO-1 keep them in their persistent communication buckets
  (``gradient_as_bucket_view=True``), or (b) gradient accumulation runs a second micro-batch on
  top of the first one's gradients. Under (b) with FSDP the accumulated gradients are *unsharded*
  (FSDP2 skips the reduce-scatter until the last micro-batch and keeps every parameter's full
  gradient in the reduce dtype, FP32 under bf16_amp) unless ``fsdp_reduce_every_micro`` is set
  (added before E5). Without (a) or (b) the forward/backward peak is reached at
  the start of backward (activations all alive, no gradients); the end of backward (all
  gradients, no activations) equals the persistent state, which the optimizer-step branch
  already covers.
* logits: bytes per logit element at the start of backward, the moment the loss gradient is
  formed. Calibrated on E0/E1's backward peaks (all at micro-batch 1, seq 2048): 12 B in FP32
  (logits, log-softmax output and its gradient, 4 B each) and 14 B in 16-bit modes (the same
  FP32 chain after the upcast, plus the 16-bit logits). With these, the forward/backward peak of
  all 15 E0/E1 runs is predicted within 0.1 GB.
* checkpointing (refined after E2). The forward/backward peak is the larger of
  two moments, and checkpointing changes which one wins:
  - *forward peak*, inside the loss: every autocast weight copy still cached (2 B per matmul
    parameter, all layers), stored activations, and the loss's forward tensors (8 B per logit
    in FP32: logits + log-softmax output; 12 B in 16-bit modes: + the FP32 upcast and the 16-bit
    logits);
  - *backward start*: stored activations, the loss gradient (12 / 14 B per logit, above), and
    only the autocast copies that autograd saved for backward. Inside a checkpointed region
    autograd saves nothing, so its copies are freed when the forward leaves ``autocast`` and
    re-made layer by layer during recompute. Without checkpointing all copies survive (as before).
  Stored activations exclude the one layer being rematerialised during backward: by then the
  logits and their gradient are gone, so it never coincides with either peak. Fitted on E2's
  phase data (Pythia-1B, BF16 AMP, micro-batch 1–6): forward and backward peaks of every
  variant within 0.35 GB, all but ``attn`` within 0.2 GB (was up to 2.2 GB high).

* BF16-weight modes (refined after E4). ``bf16_pure`` and ``bf16_master`` run
  the model in BF16 without autocast, and the constants above were fitted on AMP runs. Their loss
  holds ~2 B per logit less at both peaks (10.2 / 12.2 B instead of 12 / 14; measured, the tensor
  responsible not yet identified in a snapshot), and each un-checkpointed layer stores ~2.3 sbh
  more. At
  micro-batch 1 without checkpointing the two nearly cancel (E1's pure / master peaks were already
  within 0.07 GB); with checkpointing at micro-batch 12 the old constants over-predicted by 2.2 GB.
  8-bit AdamW also counts bitsandbytes' block scales (2.03 B/param, not 2).

* Multi-GPU (refined after E5's first 4x RTX 4090 session). Fitted on E5's
  phase data (Pythia-1B / 1.4B, BF16 AMP, full checkpointing, p = 2 and 4):
  - *DDP / ZeRO-1 with accumulation hold two copies of the gradients.* The harness calls
    ``zero_grad(set_to_none=True)``, so the first ``no_sync`` micro-batch of a step allocates fresh
    ``.grad`` tensors instead of writing into DDP's bucket views (the bucket hooks do not run
    under ``no_sync``); the 4 B/param buckets stay allocated as well. Only the synchronising
    backward copies each gradient into its bucket and re-points ``.grad`` at the view. Measured:
    the second micro-batch starts at 20.3 GB on Pythia-1B (weights + Adam + buckets + gradients),
    4.05 GB above the old prediction, at p = 1, 2 and 4 alike (peak 23.4 GB vs 20.2).
    (``zero_grad(set_to_none=False)`` under DDP would avoid the copy; the harness keeps its
    behaviour so E0-E5 stay comparable.)
  - *FSDP's loss-time peaks hold no layer working set.* By the time the loss runs, the last block's
    gathered parameters are freed again (and in backward the first block is gathered only after
    the logits' gradient is gone), so both peaks hold the root's unsharded parameters (all
    parameters for ``fsdp_grad_op``) but not the 8 B/param working set of a block. The old model
    added it and over-predicted both peaks by 0.4-0.47 GB on 1B and 1.4B alike.
  - *FSDP's end of backward* is a third moment: all sharded FP32 gradients exist (on the GPU unless
    offloaded), and the root's gradients are being reduce-scattered. Measured 1.03-1.06 GB above
    weights + optimizer + sharded gradients at both sizes and both GPU counts (the root is the
    same 206 M embedding parameters in 1B and 1.4B): 5 B per root parameter, read as the root's
    FP32 reduce-scatter input (4 B) plus ``embed_in``'s BF16 gradient (1 B per root parameter).
    Fitted, not yet confirmed in a memory snapshot. It sets the backward peak of ``fsdp_full`` at
    p = 2 (was under-predicted by 0.7 / 1.5 GB on 1B / 1.4B).

    python -m common.memory_model --models pythia-410m,pythia-1b,pythia-1.4b,pythia-2.8b
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass

from .config import RunConfig
from .model import ParamCounts, checkpointed_layer_indices, count_params

GB = 1e9

# BF16-weight modes (bf16_pure, bf16_master: model weights in BF16, no autocast). Fitted after E4
# on 74 forward / backward phase peaks of E1 + E4 runs (1B-2.8B, micro-batch
# 1-12, with and without checkpointing and accumulation): residuals <= 0.11 GB, rms 0.04 GB.
BF16W_LOGITS_FWD = 10.2      # B per logit at the forward peak    (autocast: 12, FP32: 8)
BF16W_LOGITS_BWD = 12.2      # B per logit at the start of backward (autocast: 14, FP32: 12)
BF16W_EXTRA_ACT_SBH = 2.3    # extra B per s*b*h stored by every un-checkpointed layer (on top of 34)
# FSDP end of backward (fitted after E5): bytes per *root* parameter (embed_in + embed_out)
# alive on top of weights + optimizer + sharded gradients while the root's gradients are reduced.
FSDP_ROOT_RS_BYTES = 5.0
# bitsandbytes 8-bit AdamW: two uint8 moments + one FP32 absmax per 256-element block for each
# (E4: 2.06 GB measured on 1B vs 2.02 for 2 B/param).
ADAMW8BIT_BYTES = 2.0 + 2 * 4.0 / 256


def bf16_weights(cfg: RunConfig) -> bool:
    return cfg.precision in ("bf16_master", "bf16_pure")


@dataclass
class Prediction:
    weights: float
    grads: float
    optimizer: float
    master: float
    transient_fwd_bwd: float  # unsharded FSDP params & grads during fwd/bwd (autocast copies: below)
    transient_opt: float      # optimizer step: foreach AdamW temporary (+ bf16_master's FP32 grads)
    activations: float        # stored for backward (checkpointed layers: their input only)
    logits: float             # loss tensors at the start of backward
    cpu_offloaded: float      # bytes held in host RAM per rank (CPU offload)
    grads_live_fwd_bwd: float = 0.0  # gradient bytes alive during forward/backward (see docstring)
    logits_fwd: float = 0.0   # loss tensors at the forward peak (inside the loss)
    autocast_fwd: float = 0.0  # autocast 16-bit weight copies cached at the forward peak
    autocast_bwd: float = 0.0  # ... of those, the ones saved for backward (not in checkpointed regions)
    remat: float = 0.0        # one checkpointed layer rematerialised in backward (not at either peak)
    bwd_end: float = 0.0      # FSDP only: total bytes at the end of backward (root reduce-scatter)

    @property
    def persistent(self) -> float:
        """Weights + gradients + optimizer state (+ master copy): what is alive at the optimizer step."""
        return self.weights + self.grads + self.optimizer + self.master

    @property
    def _fwd_bwd_base(self) -> float:
        return (self.weights + self.optimizer + self.master + self.grads_live_fwd_bwd
                + self.activations + self.transient_fwd_bwd)

    @property
    def fwd_peak(self) -> float:
        """Inside the loss: all autocast copies still cached, the loss's forward tensors."""
        return self._fwd_bwd_base + self.logits_fwd + self.autocast_fwd

    @property
    def bwd_peak(self) -> float:
        """Start of backward: the loss gradient, only the autocast copies saved for backward."""
        return self._fwd_bwd_base + self.logits + self.autocast_bwd

    @property
    def bwd_phase_peak(self) -> float:
        """Highest point of the backward phase: its start, or (FSDP) its end."""
        return max(self.bwd_peak, self.bwd_end)

    @property
    def fwd_bwd_peak(self) -> float:
        return max(self.fwd_peak, self.bwd_phase_peak)

    @property
    def opt_step_peak(self) -> float:
        return self.persistent + self.transient_opt

    @property
    def peak(self) -> float:
        return max(self.fwd_bwd_peak, self.opt_step_peak)

    def as_dict(self) -> dict:
        d = {k: v / GB for k, v in asdict(self).items()}
        d["persistent"] = self.persistent / GB
        d["fwd_peak"] = self.fwd_peak / GB
        d["bwd_peak"] = self.bwd_peak / GB
        d["bwd_phase_peak"] = self.bwd_phase_peak / GB
        d["fwd_bwd_peak"] = self.fwd_bwd_peak / GB
        d["opt_step_peak"] = self.opt_step_peak / GB
        d["peak"] = self.peak / GB
        d["unit"] = "GB per GPU"
        return d


def bytes_per_param(cfg: RunConfig) -> dict[str, float]:
    w = 2.0 if cfg.precision in ("bf16_master", "bf16_pure") else 4.0
    g = w
    if cfg.optimizer == "adamw8bit":
        opt = ADAMW8BIT_BYTES
    elif cfg.precision == "bf16_pure":
        opt = 4.0  # Adam moments kept in bf16
    else:
        opt = 8.0
    master = 4.0 if cfg.precision == "bf16_master" else 0.0
    return {"weights": w, "grads": g, "optimizer": opt, "master": master}


def layer_activation_bytes(cfg: RunConfig, pc: ParamCounts) -> float:
    """Korthikanti's per-layer activations (one un-checkpointed layer)."""
    s, b, h, a = cfg.seq_len, cfg.micro_batch, pc.hidden, pc.heads
    scale = 2.0 if cfg.precision == "fp32" else 1.0
    sbh = s * b * h
    scores = 0.0 if cfg.attention.startswith("sdpa") else 5.0 * a * s * s * b
    extra = BF16W_EXTRA_ACT_SBH * sbh if bf16_weights(cfg) else 0.0
    return (11.0 * sbh + scores + 19.0 * sbh + 4.0 * sbh) * scale + extra


def activation_bytes(cfg: RunConfig, pc: ParamCounts) -> float:
    """Activations stored for backward (both peaks). Checkpointed layers keep their input only."""
    s, b, h, a, L = cfg.seq_len, cfg.micro_batch, pc.hidden, pc.heads, pc.n_layers
    scale = 2.0 if cfg.precision == "fp32" else 1.0      # formula assumes 16-bit activations
    sbh = s * b * h
    # SDPA kernels never store the s x s scores; sdpa_masked adds only a [b,1,s,s] bool mask (4 MB at s=2048)
    scores = 0.0 if cfg.attention.startswith("sdpa") else 5.0 * a * s * s * b
    attn = 11.0 * sbh + scores
    full_layer = (attn + 19.0 * sbh + 4.0 * sbh) * scale
    if bf16_weights(cfg):  # fitted after E4: BF16-weight layers store ~36.3 sbh, not 34
        full_layer += BF16W_EXTRA_ACT_SBH * sbh
    stored_input = 2.0 * sbh * scale

    if cfg.checkpointing == "none":
        return L * full_layer
    if cfg.checkpointing == "attn":
        return L * (full_layer - attn * scale + stored_input)
    idx = checkpointed_layer_indices(L, cfg.checkpointing, cfg.ckpt_every)
    n_ck = len(idx)
    # Checkpointed layers keep only their input. (One layer at a time is rematerialised during
    # backward: Prediction.remat, which coincides with neither peak.)
    return n_ck * stored_input + (L - n_ck) * full_layer


def logits_fwd_bytes(cfg: RunConfig, pc: ParamCounts) -> float:
    # At the forward peak, inside the loss (fitted on E2's checkpointed runs, see module docstring).
    per_elem = 8.0 if cfg.precision == "fp32" else BF16W_LOGITS_FWD if bf16_weights(cfg) else 12.0
    return cfg.seq_len * cfg.micro_batch * pc.vocab * per_elem


def autocast_copies(cfg: RunConfig, pc: ParamCounts) -> tuple[float, float]:
    """(at the forward peak, at the start of backward): autocast's 16-bit copies of matmul weights.

    All are cached during the forward pass. Autograd saves a copy for backward only outside
    checkpointed regions; inside one it saves nothing, so the copy is freed at the end of forward.
    """
    if cfg.precision not in ("fp16_amp", "bf16_amp") or cfg.parallel.startswith("fsdp"):
        return 0.0, 0.0
    fwd = 2.0 * pc.non_embedding
    L = pc.n_layers
    if cfg.checkpointing == "none":
        return fwd, fwd
    if cfg.checkpointing == "attn":
        return fwd, fwd - 2.0 * L * pc.attention_per_layer
    n_ck = len(checkpointed_layer_indices(L, cfg.checkpointing, cfg.ckpt_every))
    return fwd, fwd - 2.0 * n_ck * pc.per_layer


def logits_bytes(cfg: RunConfig, pc: ParamCounts) -> float:
    # At the start of backward (calibrated on E0/E1, see module docstring): FP32 logits,
    # log-softmax output and its gradient (4 B each); 16-bit modes add the 16-bit logits.
    per_elem = 12.0 if cfg.precision == "fp32" else BF16W_LOGITS_BWD if bf16_weights(cfg) else 14.0
    return cfg.seq_len * cfg.micro_batch * pc.vocab * per_elem


def effective_grad_accum(cfg: RunConfig, world: int) -> int:
    """Micro-steps per optimizer step, resolving ``global_batch_seqs`` as common/train.py does."""
    if cfg.global_batch_seqs is None:
        return cfg.grad_accum
    return max(1, cfg.global_batch_seqs // (cfg.micro_batch * max(1, world)))


def optimizer_step_temp(cfg: RunConfig, P: float, world: int) -> float:
    """Bytes per GPU of the foreach-AdamW step temporary (see module docstring)."""
    par = cfg.parallel
    fused = cfg.fused_adam and not par.startswith("fsdp")  # FSDP runs drop fused (common/parallel.py)
    if cfg.optimizer != "adamw" or fused or par == "fsdp_offload":
        return 0.0
    updated_b = 2.0 if cfg.precision == "bf16_pure" else 4.0  # bf16_master updates its FP32 master copy
    shards = max(1, world) if (par == "zero1" or par.startswith("fsdp")) else 1
    return updated_b * P / shards


def predict(cfg: RunConfig, world: int, pc: ParamCounts | None = None) -> Prediction:
    pc = pc or count_params(cfg.model)
    P = float(pc.total)
    N = max(1, world)
    bpp = bytes_per_param(cfg)
    compute_b = 4.0 if cfg.precision == "fp32" else 2.0
    w, g, opt, master = (bpp[k] * P for k in ("weights", "grads", "optimizer", "master"))
    transient_fwd = 0.0
    transient_opt = 0.0
    cpu = 0.0

    if cfg.precision == "bf16_master":
        # FP32 grads (4 B/param) materialised at the step, but MasterWeightsOptimizer frees each
        # BF16 grad (2 B/param, already counted in `grads`) as it converts it: net +2 B/param.
        transient_opt += (4.0 - 2.0) * P

    par = cfg.parallel
    if par == "zero1":
        opt /= N
        master /= N
    elif par.startswith("fsdp"):
        # Unsharded parameters alive at the two loss-time peaks: the root's (it is not resharded
        # between forward and backward), or every parameter under fsdp_grad_op. A block's working
        # set (gathered params + prefetch + unsharded grads, 8 B/param) never coincides with them
        # (refined after E5, see docstring).
        root = (pc.embedding_in + pc.unembedding) * compute_b
        transient_fwd += P * compute_b if par == "fsdp_grad_op" else root
        if par == "fsdp_offload":
            cpu = (w + g + opt) / N
            w = g = opt = 0.0
        else:
            w, g, opt = w / N, g / N, opt / N

    transient_opt += optimizer_step_temp(cfg, P, N)

    # Gradients alive through forward/backward: DDP/ZeRO-1 buckets are allocated once and kept;
    # with accumulation, micro-batches after the first run on top of the accumulated gradients.
    accum = effective_grad_accum(cfg, N) > 1
    keeps_grads = par in ("ddp", "zero1") or accum
    cast_fwd, cast_bwd = autocast_copies(cfg, pc)
    grads_live = g if keeps_grads else 0.0
    if par in ("ddp", "zero1") and accum:
        # set_to_none + no_sync: fresh .grad tensors next to DDP's buckets (refined after E5)
        grads_live = 2.0 * g
    if par.startswith("fsdp") and accum and not cfg.fsdp_reduce_every_micro:
        # FSDP2 skips the reduce-scatter on non-final micro-batches and keeps the *unsharded*
        # gradient of every parameter on the GPU, upcast to the reduce dtype (FP32 under bf16_amp:
        # FSDPParam.to_accumulated_grad_if_needed), also with CPU offload. So sharding does not
        # shrink the accumulated gradient (added before E5; confirmed by E5: the 2nd
        # micro-batch starts 4.05 GB above the sharded state on 1B at p = 2 and 4).
        grads_live = bpp["grads"] * P
    bwd_end = 0.0
    if par.startswith("fsdp"):
        # End of backward: sharded gradients complete (moved to the CPU under offload; with
        # accumulation the unsharded ones are reduced in place), root reduce-scatter in flight.
        grads_end = max(grads_live, g)
        bwd_end = (w + opt + master + grads_end
                   + FSDP_ROOT_RS_BYTES * (pc.embedding_in + pc.unembedding))

    return Prediction(
        weights=w, grads=g, optimizer=opt, master=master,
        transient_fwd_bwd=transient_fwd, transient_opt=transient_opt,
        activations=activation_bytes(cfg, pc), logits=logits_bytes(cfg, pc), cpu_offloaded=cpu,
        grads_live_fwd_bwd=grads_live,
        logits_fwd=logits_fwd_bytes(cfg, pc), autocast_fwd=cast_fwd, autocast_bwd=cast_bwd,
        remat=layer_activation_bytes(cfg, pc) if cfg.checkpointing in ("full", "every_k") else 0.0,
        bwd_end=bwd_end,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="pythia-410m,pythia-1b,pythia-1.4b,pythia-2.8b,pythia-6.9b")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument("--world", type=int, default=1)
    args = parser.parse_args()
    from .config import parse_overrides

    over = parse_overrides(args.set)
    cols = ("persistent", "activations", "logits", "autocast_fwd", "fwd_peak", "bwd_peak", "opt_step_peak", "peak",
            "cpu_offloaded")
    print(f"{'model':14s} {'params':>8s} " + " ".join(f"{c[:12]:>12s}" for c in cols) + "   (GB/GPU)")
    for name in args.models.split(","):
        cfg = RunConfig.from_dict({"model": name, **over})
        pc = count_params(name)
        d = predict(cfg, args.world, pc).as_dict()
        print(f"{name:14s} {pc.total / 1e9:7.2f}B " + " ".join(f"{d[c]:12.2f}" for c in cols))


if __name__ == "__main__":
    main()
