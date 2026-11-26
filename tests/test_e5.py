"""E5 preparation: offload backend, FSDP reduce option, FSDP accumulation memory,
combined acceptance requirements, alpha-beta model, configs and analysis on synthetic results."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch
import yaml

from common import calibrate, comm_model, memory_model, parallel, sweep
from common.config import RunConfig
from common.model import count_params

E5 = sweep.REPO_ROOT / "E5_sharding_scaling"


# ---------------------------------------------------------------------------------------------- harness
def test_offload_runs_get_a_cpu_backend():
    cuda = torch.device("cuda", 0)  # constructing the device object needs no GPU
    assert parallel.backend_for(RunConfig(parallel="fsdp_offload"), cuda) == "cuda:nccl,cpu:gloo"
    assert parallel.backend_for(RunConfig(parallel="fsdp_full"), cuda) == "nccl"
    assert parallel.backend_for(RunConfig(parallel="ddp"), cuda) == "nccl"
    assert parallel.backend_for(RunConfig(parallel="fsdp_offload"), torch.device("cpu")) == "gloo"


class _FakeFSDP:
    def __init__(self):
        self.calls = []

    def set_requires_gradient_sync(self, flag):
        self.calls.append(flag)


@pytest.mark.parametrize("every, expected", [(False, [False, False, True]), (True, [True, True, True])])
def test_fsdp_reduce_every_micro(every, expected):
    cfg = RunConfig(parallel="fsdp_full", fsdp_reduce_every_micro=every)
    m = _FakeFSDP()
    for micro in range(3):
        parallel.grad_sync(m, cfg, last_micro=micro == 2)
    assert m.calls == expected


def test_fsdp_reduce_every_micro_needs_fsdp():
    with pytest.raises(ValueError):
        RunConfig(parallel="ddp", fsdp_reduce_every_micro=True).validate()


def test_acceptance_combines_requirements():
    dev = {"index": 0, "host_gbps": {"h2d": 25.0}, "under_load": {"pcie.link.gen.current": "4",
                                                                  "pcie.link.width.current": "16"}}
    cal = {"cpu": {}, "devices": [dev, {**dev, "index": 1}], "runpod_mem_gb": "40"}
    assert calibrate.acceptance(cal, "multigpu", 45) == []                     # RAM not checked
    assert any("RAM" in p for p in calibrate.acceptance(cal, "multigpu,offload", 45))
    one = {**cal, "devices": [dev], "runpod_mem_gb": "100"}
    assert any("only 1 GPU" in p for p in calibrate.acceptance(one, "multigpu,offload", 45))
    assert calibrate.requirements("none") == set()
    with pytest.raises(ValueError):
        calibrate.requirements("multigpu,ofload")


# ---------------------------------------------------------------------------------------------- memory model
def test_fsdp_accumulation_keeps_unsharded_fp32_gradients():
    pc = count_params("pythia-1b")
    P = pc.total

    def live(world, **kw):
        cfg = RunConfig.from_dict({"model": "pythia-1b", "precision": "bf16_amp", "checkpointing": "full",
                                   "parallel": "fsdp_full", **kw})
        return memory_model.predict(cfg, world, pc).grads_live_fwd_bwd

    assert live(2) == 0                                                     # no accumulation
    assert live(2, global_batch_seqs=8) == pytest.approx(4 * P)            # unsharded, FP32
    assert live(4, global_batch_seqs=8) == pytest.approx(4 * P)            # sharding does not help
    assert live(2, global_batch_seqs=8, fsdp_reduce_every_micro=True) == pytest.approx(4 * P / 2)
    assert live(2, global_batch_seqs=8, parallel="fsdp_offload") == pytest.approx(4 * P)  # on the GPU
    assert live(2, global_batch_seqs=8, parallel="fsdp_offload", fsdp_reduce_every_micro=True) == 0
    # DDP is unchanged: its buckets keep the full gradient with or without accumulation
    ddp = RunConfig.from_dict({"model": "pythia-1b", "precision": "bf16_amp", "parallel": "ddp"})
    assert memory_model.predict(ddp, 2, pc).grads_live_fwd_bwd == pytest.approx(4 * P)


# ---------------------------------------------------------------------------------------------- alpha-beta
def _bench_rows(alpha, algbw, world=2):
    rows = []
    for op in comm_model.OPS:
        n = 8 * 1024
        while n <= 1024**3:
            rows.append({"op": op, "bytes": n, "time_us": (alpha + n / algbw) * 1e6})
            n *= 4
    return {"world": world, "rows": rows}


def test_alpha_beta_fit_recovers_latency_and_bandwidth(tmp_path):
    f = tmp_path / "comm_p2.json"
    f.write_text(json.dumps(_bench_rows(30e-6, 10e9)))
    fits = comm_model.load_fits(f)
    ar = fits["all_reduce"]
    assert ar.alpha_s == pytest.approx(30e-6, rel=1e-3)
    assert ar.algbw_gbps == pytest.approx(10.0, rel=1e-3)
    assert ar.busbw_gbps == pytest.approx(10.0, rel=1e-3)        # 2(p-1)/p = 1 at p = 2
    assert fits["all_gather"].busbw_gbps == pytest.approx(5.0, rel=1e-3)


def test_collective_volumes():
    pc = count_params("pythia-1b")
    P = pc.total
    ddp = comm_model.collectives("ddp", pc, k=4)
    assert ddp == [("all_reduce", 4 * P, pytest.approx(ddp[0][2]))] and ddp[0][2] > 100
    f1 = comm_model.collectives("fsdp_full", pc, k=1)
    f4 = comm_model.collectives("fsdp_full", pc, k=4)
    f4r = comm_model.collectives("fsdp_full", pc, k=4, reduce_every_micro=True)
    by = lambda colls, op: sum(n for o, n, _ in colls if o == op)
    assert by(f1, "reduce_scatter") == pytest.approx(4 * P)
    assert by(f4, "reduce_scatter") == pytest.approx(4 * P)        # last micro-batch only
    assert by(f4r, "reduce_scatter") == pytest.approx(16 * P)
    assert by(f4, "all_gather") == pytest.approx(4 * by(f1, "all_gather"))
    # Without accumulation FSDP (BF16 gathers, FP32 reduce) puts ~the same bytes on the bus as DDP
    ratio = comm_model.bus_bytes(f1, 2) / comm_model.bus_bytes(ddp, 2)
    assert ratio == pytest.approx(0.95, abs=0.01)  # 1B: embeddings (20%) are not re-gathered in backward
    # ... with k = 4 about 2.3x (2.5x if every parameter were re-gathered)
    assert comm_model.bus_bytes(f4, 2) / comm_model.bus_bytes(ddp, 2) == pytest.approx(2.3, abs=0.02)
    grad_op = comm_model.collectives("fsdp_grad_op", pc, k=1)
    assert by(grad_op, "all_gather") < by(f1, "all_gather")


# ---------------------------------------------------------------------------------------------- configs
def _runs(name, nproc=2):
    path = E5 / "configs" / f"{name}.yaml"
    return sweep.expand(yaml.safe_load(path.read_text()), {}, E5, nproc)


@pytest.mark.parametrize("name", ["correctness", "memory", "scaling_strong", "scaling_weak", "profile", "nsys",
                                  "validation"])
def test_e5_every_run_uses_expandable_segments(name):
    for p in (2, 4):
        for r in _runs(name, p):
            assert r["alloc_conf"] == "expandable_segments:True", r["name"]


def test_e5_correctness_has_noise_floor_and_bf16_set():
    names = {r["name"] for r in _runs("correctness")}
    assert {"corr_single", "corr_single_repeat", "corr_bf16_single", "corr_bf16_single_repeat",
            "corr_bf16_fsdp_full_p2", "corr_bf16_fsdp_full_reduce_p2", "corr_bf16_fsdp_offload_p2"} <= names


def test_e5_memory_predictions():
    """README section 2: DDP OOMs at 1.4B (with fused AdamW too), every sharded mode fits."""
    pred = {r["name"]: memory_model.predict(RunConfig.from_dict(r), 2).peak / 1e9 for r in _runs("memory")}
    assert pred["ddp_model1p4b_p2"] > 24 and pred["ddp_fused_model1p4b_p2"] > 24
    # fused removes the 4 GB foreach temporary, but DDP's forward peak (gradient buckets alive) is next:
    assert pred["ddp_fused_model1b_p2"] == pytest.approx(pred["ddp_model1b_p2"] - 0.86, abs=0.05)
    for mode in ("zero1", "fsdp_grad_op", "fsdp_full", "fsdp_offload"):
        assert pred[f"{mode}_model1p4b_p2"] < 22, mode


# ---------------------------------------------------------------------------------------------- analysis
def _result(name, variant, parallel_, world, median_s, k=1, peak=10.0, losses=None, model="pythia-1b", **cfg_kw):
    cfg = RunConfig.from_dict({"name": name, "model": model, "precision": "bf16_amp", "checkpointing": "full",
                               "parallel": parallel_, "grad_accum": k, "tags": {"variant": variant},
                               "alloc_conf": "expandable_segments:True", **cfg_kw}).to_dict()
    return {"config": cfg, "status": "ok", "world_size": world, "grad_accum": k,
            "timing": {"median_s": median_s}, "throughput": {"tokens_per_s": 2048 * k * world / median_s},
            "memory": {"peak_allocated_gb": peak, "phases_gb": {"forward": {"peak": peak - 1, "start": 5.0}}},
            "env": {"pod_id": "testpod", "gpu_name": "NVIDIA GeForce RTX 4090"},
            "losses": losses or [10.0, 9.0], "grad_norms": [1.0, 1.0]}


def test_e5_analysis_on_synthetic_results(tmp_path):
    exp = tmp_path / "E5"
    res = exp / "results"
    res.mkdir(parents=True)
    runs = []
    for mode in ("ddp", "fsdp_full"):
        for p, t in ((1, 1.3), (2, 0.9)):
            for rep in (1, 2, 3):
                runs.append(_result(f"strong_{mode}_p{p}_r{rep}", f"strong_{mode}", mode, p, t * (1 + 0.01 * rep),
                                    k=8 // p))
    runs += [_result("ddp_model1b_p2", "ddp", "ddp", 2, 0.25, peak=20.3),
             _result("fsdp_full_model1b_p2", "fsdp_full", "fsdp_full", 2, 0.3, peak=10.2),
             _result("corr_single", None, "none", 1, 0.1, model="pythia-160m"),
             _result("corr_ddp_p2", None, "ddp", 2, 0.1, model="pythia-160m", losses=[10.0, 9.000001])]
    for r in runs:
        (res / f"{r['config']['name']}.json").write_text(json.dumps(r))
    hw = tmp_path / "hardware" / "2xRTX4090" / "testpod"
    hw.mkdir(parents=True)
    (hw / "comm_p2.json").write_text(json.dumps(_bench_rows(30e-6, 10e9)))

    spec = importlib.util.spec_from_file_location("e5_analyze", E5 / "analyze.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(exp, root=tmp_path)

    scaling = (res / "scaling.md").read_text()
    assert "Karp" in scaling and "strong" in scaling
    assert (res / "comm_model.md").exists() and (res / "comm_fit.md").exists()
    assert (res / "memory.md").exists() and (res / "phases.md").exists() and (res / "scaling_memory.md").exists()
    assert "corr_ddp_p2" in (res / "correctness.md").read_text()
    # Karp-Flatt: speedup 1.3/0.9 = 1.444 at p = 2 -> e = (1/1.444 - 0.5) / 0.5 = 0.385
    assert mod.karp_flatt(1.3 / 0.9, 2) == pytest.approx(0.3846, abs=1e-3)


def test_oom_stub_keeps_its_gpu_count():
    """OOM stubs written by common/sweep.py have no world_size: the GPU count comes from tags.nproc,
    so the p=2 and p=4 OOMs of one mode stay apart (found on the first 4x4090 session)."""
    from common import analysis
    stub = {"config": {"name": "ddp_model1p4b_p4", "model": "pythia-1.4b", "parallel": "ddp",
                       "precision": "bf16_amp", "tags": {"variant": "ddp", "nproc": 4}}, "status": "oom"}
    assert analysis.world_of(stub) == 4
    assert analysis.flatten(stub)["world"] == 4
    assert analysis.world_of({"config": {}, "world_size": 2}) == 2
    assert analysis.world_of({"config": {}}) == 1


def test_e5_measured_memory_refinements():
    """Memory model refinements fitted on E5's first session."""
    pc = count_params("pythia-1b")
    P = pc.total
    root = pc.embedding_in + pc.unembedding

    def pred(world, **kw):
        cfg = RunConfig.from_dict({"model": "pythia-1b", "precision": "bf16_amp", "checkpointing": "full", **kw})
        return memory_model.predict(cfg, world, pc)

    # DDP + accumulation: set_to_none grads next to the buckets -> two gradient copies (measured 23.4 GB)
    acc = pred(2, parallel="ddp", global_batch_seqs=8)
    assert acc.grads_live_fwd_bwd == pytest.approx(8 * P)
    assert acc.peak / 1e9 == pytest.approx(23.4, abs=0.1)
    assert pred(2, parallel="ddp").grads_live_fwd_bwd == pytest.approx(4 * P)   # no accumulation: buckets only
    assert pred(1, parallel="none", grad_accum=4).grads_live_fwd_bwd == pytest.approx(4 * P)  # E3 unchanged
    # FSDP: no block working set at the loss peaks; end of backward = state + sharded grads + root reduce
    full2 = pred(2, parallel="fsdp_full")
    assert full2.transient_fwd_bwd == pytest.approx(2 * root)
    assert full2.bwd_end == pytest.approx(12 * P / 2 + 4 * P / 2 + 5 * root)
    assert full2.bwd_phase_peak / 1e9 == pytest.approx(9.14, abs=0.1)        # measured backward peak
    assert full2.fwd_peak / 1e9 == pytest.approx(7.81, abs=0.1)              # measured forward peak
    off = pred(4, parallel="fsdp_offload")
    assert off.peak / 1e9 == pytest.approx(1.93, abs=0.1)                    # grads on the CPU: start of bwd wins
    # Non-FSDP predictions have no end-of-backward branch
    assert pred(1, parallel="none").bwd_end == 0
