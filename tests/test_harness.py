"""CPU tests of the shared harness (no GPU needed).

    uv run pytest            # all tests (~1-2 min; distributed tests start 2 gloo processes)
    uv run pytest -m "not slow"
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

from common import memory_model, sweep, threads, trace_analysis
from common.config import RunConfig
from common.data import TokenBatches
from common.model import count_params
from common.train import run

ROOT = Path(__file__).resolve().parent.parent
BASE = {"model": "tiny", "data": "synthetic", "device": "cpu", "seq_len": 64, "warmup_steps": 0, "measure_steps": 3,
            "precision": "fp32", "record_grad_norm": True, "phase_memory": False, "num_threads": 2}


def _run(tmp_path: Path, **kw) -> dict:
    cfg = RunConfig.from_dict({**BASE, "out_dir": str(tmp_path), "profile_dir": str(tmp_path / "prof"), **kw})
    return run(cfg)


# ---------------------------------------------------------------------------------------------
def test_threads_detect_is_positive():
    alloc = threads.detect()
    assert alloc.threads >= 1
    assert threads.threads_per_process(4) >= 1


def test_data_slices_match_global_batch():
    """1 rank x 4 sequences == 4 micro-batches of 1 == 2 ranks x 2 sequences (same indices)."""
    dev = torch.device("cpu")
    one = TokenBatches("synthetic", 16, 4, 1, 1, 0, 7, 100, dev)
    acc = TokenBatches("synthetic", 16, 1, 4, 1, 0, 7, 100, dev)
    r0 = TokenBatches("synthetic", 16, 2, 1, 2, 0, 7, 100, dev)
    r1 = TokenBatches("synthetic", 16, 2, 1, 2, 1, 7, 100, dev)
    full = one.get(3, 0).clone()
    stacked = torch.cat([acc.get(3, i).clone() for i in range(4)])
    ranks = torch.cat([r0.get(3, 0).clone(), r1.get(3, 0).clone()])
    assert torch.equal(full, stacked)
    assert torch.equal(full, ranks)


def test_memory_model_basics():
    pc = count_params("tiny")
    P = pc.total
    fp32 = memory_model.predict(RunConfig(model="tiny", precision="fp32"), 1, pc)
    assert fp32.persistent == pytest.approx(16 * P)
    pure = memory_model.predict(RunConfig(model="tiny", precision="bf16_pure"), 1, pc)
    assert pure.persistent == pytest.approx(8 * P)
    z1 = memory_model.predict(RunConfig(model="tiny", precision="fp32", parallel="zero1"), 4, pc)
    assert z1.optimizer == pytest.approx(8 * P / 4)
    z3 = memory_model.predict(RunConfig(model="tiny", precision="fp32", parallel="fsdp_full"), 4, pc)
    assert z3.weights + z3.grads + z3.optimizer == pytest.approx(16 * P / 4)
    ck = memory_model.predict(RunConfig(model="tiny", checkpointing="full"), 1, pc)
    assert ck.activations < memory_model.predict(RunConfig(model="tiny"), 1, pc).activations


def test_checkpointing_does_not_change_the_math(tmp_path):
    ref = _run(tmp_path, name="none")
    for mode, extra in (("full", {}), ("attn", {}), ("every_k", {"ckpt_every": 2})):
        r = _run(tmp_path, name=mode, checkpointing=mode, **extra)
        assert r["losses"] == pytest.approx(ref["losses"], abs=1e-6)
        assert r["grad_norms"] == pytest.approx(ref["grad_norms"], rel=1e-5)


def test_grad_accumulation_equals_large_batch(tmp_path):
    big = _run(tmp_path, name="mb4", micro_batch=4, grad_accum=1)
    acc = _run(tmp_path, name="mb1x4", micro_batch=1, grad_accum=4)
    assert acc["losses"] == pytest.approx(big["losses"], abs=1e-5)
    assert acc["grad_norms"] == pytest.approx(big["grad_norms"], rel=1e-4)


@pytest.mark.parametrize("precision", ["fp16_amp", "bf16_amp", "bf16_master", "bf16_pure"])
def test_precision_modes_track_fp32(tmp_path, precision):
    ref = _run(tmp_path, name="fp32")
    r = _run(tmp_path, name=precision, precision=precision)
    assert r["status"] == "ok"
    assert r["losses"] == pytest.approx(ref["losses"], abs=5e-3)


def test_model_state_accounting(tmp_path):
    r = _run(tmp_path, name="acct", warmup_steps=1, measure_steps=1, phase_memory=True)
    P = r["params"]["total"]
    s = r["model_state_bytes"]
    assert s["params"]["cpu"] == 4 * P
    assert s["grads"]["cpu"] == 4 * P
    assert s["optimizer"]["cpu"] >= 8 * P


# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("path", sorted([*ROOT.glob("E*/configs/*.yaml"), *ROOT.glob("smoke/configs/*.yaml")]),
                         ids=lambda p: f"{p.parent.parent.name}/{p.name}")
def test_every_experiment_config_is_valid(path):
    spec = yaml.safe_load(path.read_text())
    runs = sweep.expand(spec, {}, path.parent.parent, int(spec.get("nproc", 1)))
    assert runs, "no runs"
    names = [r["name"] for r in runs]
    assert len(names) == len(set(names)), "duplicate run names"
    if spec.get("search"):
        assert spec["search"]["param"] in RunConfig.__dataclass_fields__


def test_trace_analysis_exposed_comm(tmp_path):
    events = [
        {"name": "ProfilerStep#1", "ts": 0, "dur": 100, "ph": "X"},
        {"name": "gemm", "cat": "kernel", "ts": 0, "dur": 60},
        {"name": "ncclKernel_AllReduce", "cat": "kernel", "ts": 40, "dur": 40},  # 20 overlapped, 20 exposed
    ]
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"traceEvents": events}))
    r = trace_analysis.analyze(p)
    assert r["exposed_comm_ms_per_step"] == pytest.approx(0.020)
    assert r["overlapped_comm_ms_per_step"] == pytest.approx(0.020)
    assert r["gpu_idle_ms_per_step"] == pytest.approx(0.020)
    # Real traces mark each step on the CPU and again on the GPU timeline: count it once
    events.append({"name": "ProfilerStep#1", "cat": "gpu_user_annotation", "ts": 0, "dur": 100, "ph": "X"})
    p.write_text(json.dumps({"traceEvents": events}))
    r = trace_analysis.analyze(p)
    assert r["profiled_steps"] == 1
    assert r["exposed_comm_ms_per_step"] == pytest.approx(0.020)
    assert r["gpu_idle_ms_per_step"] == pytest.approx(0.020)


# ---------------------------------------------------------------------------------------------
def _torchrun(tmp_path: Path, name: str, parallel: str, **extra) -> dict:
    cfg = {**BASE, "num_threads": 1, "micro_batch": 1, "global_batch_seqs": 4, "parallel": parallel,
           "name": name, "out_dir": str(tmp_path), "profile_dir": str(tmp_path / "prof"), **extra}
    cfg_path = tmp_path / f"{name}.cfg.json"
    cfg_path.write_text(json.dumps(cfg))
    env = dict(os.environ, GLOO_SOCKET_IFNAME="lo0" if sys.platform == "darwin" else os.environ.get("GLOO_SOCKET_IFNAME", ""))
    if not env["GLOO_SOCKET_IFNAME"]:
        env.pop("GLOO_SOCKET_IFNAME")
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nnodes", "1", "--nproc_per_node", "2",
           "--master_addr", "127.0.0.1", "--master_port", str(sweep._free_port()),
           "-m", "common.train", "--config", str(cfg_path)]
    subprocess.run(cmd, cwd=ROOT, env=env, check=True, timeout=300, capture_output=True)
    return json.loads((tmp_path / f"{name}.json").read_text())


@pytest.mark.slow
@pytest.mark.parametrize("parallel, extra", [("ddp", {}), ("zero1", {}), ("fsdp_full", {}), ("fsdp_offload", {}),
                                             ("fsdp_full", {"fsdp_reduce_every_micro": True})])
def test_sharding_matches_single_process(tmp_path, parallel, extra):
    # global batch 4 on 2 processes = 2 accumulation steps per rank, so the FSDP variants differ in
    # when they reduce-scatter (last micro-batch only vs every micro-batch)
    ref = _run(tmp_path, name="single", micro_batch=1, global_batch_seqs=4)
    r = _torchrun(tmp_path, f"d_{parallel}", parallel, **extra)
    assert r["losses"] == pytest.approx(ref["losses"], abs=1e-5)
    assert r["grad_norms"] == pytest.approx(ref["grad_norms"], rel=1e-4)
    if parallel.startswith("fsdp"):
        per_rank = r["per_rank"][0]["state"]["params"]["cpu"]
        assert per_rank == pytest.approx(4 * r["params"]["total"] / 2, rel=0.01)


# ---------------------------------------------------------------------------------------------
def test_causal_sdpa_matches_hf_masked_and_eager(monkeypatch):
    """attention=sdpa calls SDPA with is_causal=True and no mask (FlashAttention-eligible) and
    is exactly HF's masked path; eager agrees to float64 rounding (first GPU session: HF's path disabled FlashAttention)."""
    from transformers import AutoModelForCausalLM

    from common import model as M

    calls = []
    orig = torch.nn.functional.scaled_dot_product_attention

    def spy(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kw):
        calls.append((attn_mask is None, is_causal))
        return orig(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kw)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", spy)
    x = torch.randint(0, 500, (2, 64))
    out = {}
    for att in ("sdpa", "sdpa_masked", "eager"):
        calls.clear()
        torch.manual_seed(0)
        impl = M.ATTN_IMPL[att]
        if impl == M.CAUSAL_SDPA:
            M.register_causal_sdpa()
        m = AutoModelForCausalLM.from_config(M.hf_config("tiny"), attn_implementation=impl).double()
        r = m(input_ids=x, labels=x)
        r.loss.backward()
        out[att] = (r.logits.detach(), m.gpt_neox.layers[0].attention.query_key_value.weight.grad.clone(), set(calls))
    assert out["sdpa"][2] == {(True, True)}          # no mask, is_causal=True
    assert out["sdpa_masked"][2] == {(False, False)}  # HF default: explicit mask
    assert torch.equal(out["sdpa"][0], out["sdpa_masked"][0])
    assert torch.equal(out["sdpa"][1], out["sdpa_masked"][1])
    assert torch.allclose(out["sdpa"][0], out["eager"][0], atol=1e-6)
    assert torch.allclose(out["sdpa"][1], out["eager"][1], atol=1e-7)
