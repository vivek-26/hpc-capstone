"""CPU tests of the profiling / evidence pipeline (no GPU needed).

Covers: trace summary (categories, phases, data check, operator roofline), memory-snapshot
timeline, nvidia-smi telemetry parsing, repeats / trade-off / cost helpers, the sweep's
out_subdir, a profiled CPU run end to end, and the report builder on synthetic evidence.
"""

from __future__ import annotations

import datetime as dt
import json

import pandas as pd
import pytest

from common import analysis as A
from common import calibrate, memory_model, snapshot_analysis, sweep, telemetry
from common import profile_analysis as PA
from common import profile_report as R
from common.config import RunConfig
from common.model import count_params
from common.train import run

BASE = {"model": "tiny", "data": "synthetic", "device": "cpu", "seq_len": 64, "warmup_steps": 0, "measure_steps": 3,
        "precision": "fp32", "phase_memory": False, "num_threads": 2}


# ---------------------------------------------------------------------------------------------
def _gpu_trace() -> list[dict]:
    """One profiled step: data (H2D copy), forward (a bf16 GEMM), backward (a layer-norm kernel)."""
    bf16 = "c10::BFloat16"
    return [
        {"ph": "X", "cat": "user_annotation", "name": "ProfilerStep#3", "ts": 0, "dur": 1000, "pid": 1, "tid": 1},
        {"ph": "X", "cat": "user_annotation", "name": "data", "ts": 10, "dur": 40, "pid": 1, "tid": 1},
        {"ph": "X", "cat": "user_annotation", "name": "forward", "ts": 60, "dur": 340, "pid": 1, "tid": 1},
        {"ph": "X", "cat": "user_annotation", "name": "backward", "ts": 410, "dur": 390, "pid": 1, "tid": 1},
        {"ph": "X", "cat": "user_annotation", "name": "optimizer", "ts": 810, "dur": 140, "pid": 1, "tid": 1},
        {"ph": "X", "cat": "cpu_op", "name": "aten::copy_", "ts": 15, "dur": 20, "pid": 1, "tid": 1,
         "args": {"Input Dims": [[1, 2048], [1, 2048], []], "Input type": ["long int", "long int", "Scalar"]}},
        {"ph": "X", "cat": "cpu_op", "name": "aten::linear", "ts": 95, "dur": 60, "pid": 1, "tid": 1,
         "args": {"Input Dims": [[2048, 1024], [4096, 1024]], "Input type": [bf16, bf16]}},
        {"ph": "X", "cat": "cpu_op", "name": "aten::mm", "ts": 100, "dur": 50, "pid": 1, "tid": 1,
         "args": {"Input Dims": [[2048, 1024], [1024, 4096]], "Input type": [bf16, bf16]}},
        # backward op runs on the autograd thread (tid 2) while the main thread sits in "backward"
        {"ph": "X", "cat": "cpu_op", "name": "aten::native_layer_norm_backward", "ts": 420, "dur": 20, "pid": 1,
         "tid": 2, "args": {"Input Dims": [[2048, 1024], [2048, 1024]], "Input type": ["float", "float"]}},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaMemcpyAsync", "ts": 20, "dur": 5, "pid": 1, "tid": 1,
         "args": {"correlation": 3}},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 120, "dur": 5, "pid": 1, "tid": 1,
         "args": {"correlation": 1}},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 430, "dur": 5, "pid": 1, "tid": 2,
         "args": {"correlation": 2}},
        {"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy HtoD (Pinned -> Device)", "ts": 30, "dur": 10, "pid": 0,
         "tid": 7, "args": {"correlation": 3}},
        {"ph": "X", "cat": "kernel", "name": "sm89_xmma_gemm_bf16bf16_bf16f32_f32_tn_n", "ts": 130, "dur": 200,
         "pid": 0, "tid": 7, "args": {"correlation": 1}},
        {"ph": "X", "cat": "kernel", "name": "void at::native::vectorized_layer_norm_kernel<float>", "ts": 440,
         "dur": 30, "pid": 0, "tid": 7, "args": {"correlation": 2}},
    ]


def test_profile_summary_categories_phases_and_data_check():
    s = PA.summarize_events(_gpu_trace())
    assert s["mode"] == "gpu" and s["profiled_steps"] == 1
    assert s["categories_ms"]["gemm"] == pytest.approx(0.200)
    assert s["categories_ms"]["norm"] == pytest.approx(0.030)
    assert s["categories_ms"]["memcpy"] == pytest.approx(0.010)
    # kernels belong to the phase open on the CPU when they were launched (backward = other thread)
    assert s["phase_categories_ms"]["forward"]["gemm"] == pytest.approx(0.200)
    assert s["phase_categories_ms"]["backward"]["norm"] == pytest.approx(0.030)
    assert s["phase_categories_ms"]["data"]["memcpy"] == pytest.approx(0.010)
    # busy 240 us of a 1000 us step; the data range is 40 us of which the GPU was busy for 10
    assert s["gpu_busy_ms_per_step"] == pytest.approx(0.240)
    assert s["gpu_idle_frac"] == pytest.approx(0.76)
    assert s["data"]["gpu_idle_during_data_ms_per_step"] == pytest.approx(0.030)
    assert s["attributed_frac"] == pytest.approx(1.0)


def test_profile_summary_roofline_uses_innermost_op():
    s = PA.summarize_events(_gpu_trace())
    mm = next(o for o in s["ops"] if o["op"] == "aten::mm")  # innermost op, not aten::linear
    flops = 2 * 2048 * 1024 * 4096
    nbytes = (2048 * 1024 + 1024 * 4096 + 2048 * 4096) * 2
    assert mm["dtype"] == "bf16"
    assert mm["intensity"] == pytest.approx(flops / nbytes)
    assert mm["achieved_tflops"] == pytest.approx(flops / 200e-6 / 1e12)
    assert not any(o["op"] == "aten::linear" for o in s["ops"])


def test_op_cost_attention_is_causal():
    q = [2, 16, 2048, 64]  # B, H, S, D
    fwd = PA.op_cost("aten::_flash_attention_forward", [q, q, q], ["c10::BFloat16"] * 3)
    bwd = PA.op_cost("aten::_flash_attention_backward", [q, q, q, q, q], ["c10::BFloat16"] * 5)
    assert fwd["flops"] == pytest.approx(2 * 2 * 16 * 2048 * 2048 * 64)
    assert bwd["flops"] == pytest.approx(2.5 * fwd["flops"])


def test_roofline_ceilings_and_bound():
    s = PA.summarize_events(_gpu_trace())
    s["meta"] = {"precision": "bf16_amp"}
    s["ceilings"] = {"calibrated": {"matmul_tflops": {"bf16": 160.0, "fp32": 55.0}, "hbm_gbps": 900.0}}
    t = R.ops_table(s).set_index("op")
    assert t.loc["aten::mm", "bound"] == "compute"
    assert t.loc["aten::native_layer_norm_backward", "bound"] == "memory"
    assert 0 < t.loc["aten::mm", "pct_of_roof"] < 100


# ---------------------------------------------------------------------------------------------
def test_snapshot_timeline_persistent_vs_transient():
    ev = [
        {"action": "alloc", "addr": 1, "size": 100, "time_us": 0, "frames": [
            {"filename": "/x/common/model.py", "line": 5, "name": "build"}]},
        {"action": "alloc", "addr": 2, "size": 50, "time_us": 1000, "frames": [
            {"filename": "/site-packages/torch/nn/functional.py", "line": 1, "name": "linear"},
            {"filename": "/site-packages/transformers/modeling_gpt_neox.py", "line": 9, "name": "forward"}]},
        {"action": "free_requested", "addr": 2, "size": 50, "time_us": 2000},
        {"action": "free_completed", "addr": 2, "size": 50, "time_us": 2000},
        {"action": "alloc", "addr": 3, "size": 30, "time_us": 3000},
        {"action": "free_completed", "addr": 3, "size": 30, "time_us": 4000},
    ]
    snap = {"device_traces": [ev], "segments": [{"device": 0, "blocks": [{"size": 100, "state": "active_allocated"}]}]}
    m = snapshot_analysis.summarize(snap)
    assert m["peak_bytes"] == 150 and m["baseline_bytes"] == 0
    assert m["persistent_at_peak_bytes"] == 100 and m["transient_at_peak_bytes"] == 50
    assert m["peak_t"] == pytest.approx(1.0)  # ms
    assert m["top_at_peak"][0]["size_mb"] == pytest.approx(100 / 1e6)
    assert m["top_at_peak"][1]["where"].startswith("modeling_gpt_neox.py:9")


# ---------------------------------------------------------------------------------------------
def test_telemetry_parse_and_windows():
    fields = telemetry.BASE_FIELDS + ["clocks_event_reasons.active"]
    t0 = dt.datetime(2026, 11, 21, 10, 0, 0)
    lines = []
    for i, (clk, temp, mask) in enumerate([(2520, 40, "0x0"), (2520, 55, "0x0"), (2400, 80, "0x20"), (2300, 83, "0x20")]):
        ts = (t0 + dt.timedelta(seconds=i)).strftime(telemetry.TS_FORMAT)[:-3]
        lines.append(f"{ts}, {clk}, 2520, 10501, {temp}, 400.5, 100, P2, {mask}")
    lines.append("garbage line")
    rows = telemetry.parse_csv("\n".join(lines), fields)
    assert len(rows) == 4
    s = telemetry.summarize(rows, {"measure_start": t0 + dt.timedelta(seconds=1.5),
                                   "measure_end": t0 + dt.timedelta(seconds=10)})
    assert s["warmup"]["n"] == 2 and s["measure"]["n"] == 2
    assert s["measure"]["sm_clock_mhz"]["min"] == 2300
    assert s["measure"]["temperature_c"]["max"] == 83
    assert s["measure"]["throttle_reasons"] == ["sw_thermal_slowdown"]
    assert s["series"][0][0] == pytest.approx(-1.5)


def test_telemetry_is_a_noop_on_cpu(tmp_path):
    import torch

    t = telemetry.GpuTelemetry(True, torch.device("cpu"), tmp_path / "x.csv")
    t.start()
    t.mark("measure_start")
    assert t.stop() is None


# ---------------------------------------------------------------------------------------------
def _df(rows):
    df = pd.DataFrame(rows)
    df["status"] = "ok"
    return df


def test_collapse_repeats_takes_median_and_spread():
    df = _df([{"name": "strong_ddp_p2_r1", "variant": "strong_ddp", "median_s": 1.0, "tokens_per_s": 100.0},
              {"name": "strong_ddp_p2_r2", "variant": "strong_ddp", "median_s": 1.2, "tokens_per_s": 90.0},
              {"name": "strong_ddp_p2_r3", "variant": "strong_ddp", "median_s": 1.1, "tokens_per_s": 95.0},
              {"name": "single", "variant": "x", "median_s": 2.0, "tokens_per_s": 50.0}])
    out = A.collapse_repeats(df).set_index("name")
    assert out.loc["strong_ddp_p2", "median_s"] == pytest.approx(1.1)
    assert out.loc["strong_ddp_p2", "n_repeats"] == 3
    assert out.loc["strong_ddp_p2", "repeat_spread"] == pytest.approx(0.2 / 1.1)
    assert out.loc["single", "n_repeats"] == 1


def test_tradeoff_and_cost():
    df = _df([{"variant": "none", "micro_batch": 1, "peak_alloc_gb": 20.0, "tokens_per_s": 1000.0},
              {"variant": "full", "micro_batch": 1, "peak_alloc_gb": 12.0, "tokens_per_s": 750.0},
              {"variant": "amp", "micro_batch": 1, "peak_alloc_gb": 18.0, "tokens_per_s": 1200.0}])
    out = A.add_tradeoff(df, "none", ["micro_batch"]).set_index("variant")
    assert out.loc["full", "gb_per_pct_lost"] == pytest.approx(8.0 / 25.0)
    assert out.loc["amp", "tradeoff"] == "free"
    row = A.flatten({"config": {"name": "r"}, "status": "ok", "throughput": {"tokens_per_s": 3600.0},
                     "world_size": 2, "env": {"gpu_name": "NVIDIA GeForce RTX 4090"}})
    assert row["usd_per_mtok"] == pytest.approx(0.89 * 2 / (3600 * 3600) * 1e6)


def test_sweep_out_subdir(tmp_path):
    spec = {"experiment": "E2_checkpointing", "out_subdir": "profiling", "base": {"model": "tiny"},
            "variants": [{"name": "prof_a"}]}
    runs = sweep.expand(spec, {}, sweep.REPO_ROOT / "E2_checkpointing")
    assert runs[0]["out_dir"].endswith("E2_checkpointing/results/profiling")
    assert runs[0]["profile_dir"].endswith("E2_checkpointing/profiles")


def test_sweep_variant_grid_replaces_spec_grid():
    spec = {"experiment": "E3_grad_accumulation", "base": {"model": "tiny"}, "grid": {"micro_batch": [1, 2]},
            "variants": [{"name": "a"}, {"name": "b", "grid": {"micro_batch": [3, 6]}}]}
    runs = sweep.expand(spec, {}, sweep.REPO_ROOT / "E3_grad_accumulation")
    assert [r["name"] for r in runs] == ["a_mb1", "a_mb2", "b_mb3", "b_mb6"]
    assert all("grid" not in r for r in runs)
    assert runs[2]["tags"]["variant"] == "b"


def test_sweep_child_env_strips_allocator_variables(monkeypatch):
    """Allocator settings come only from a run's config (applied and verified in common/train.py)."""
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env = sweep.child_env({"name": "x", "alloc_conf": "expandable_segments:True"})
    assert "PYTORCH_ALLOC_CONF" not in env and "PYTORCH_CUDA_ALLOC_CONF" not in env


def test_train_records_alloc_conf_and_probe_steps(tmp_path):
    cfg = RunConfig.from_dict({**BASE, "name": "probe", "out_dir": str(tmp_path), "profile_dir": str(tmp_path / "p"),
                               "probe": True, "probe_steps": 3, "alloc_conf": "expandable_segments:True"})
    r = run(cfg)
    assert r["status"] == "ok"
    assert len(r["losses"]) == 3                     # probe length is configurable (default 4)
    assert r["allocator"]["alloc_conf"] == "expandable_segments:True"
    assert RunConfig().probe_steps >= 4              # >= 4 steps near the limit (E2)


def test_memory_model_e3_accumulation_predictions():
    """E3 README section 2: accumulation adds the full gradient to every micro-batch after the first,
    which lowers the largest micro-batch (full 6 -> 4, none 2 -> 1) at global batch 24."""
    limit = 24.7
    pc = count_params("pythia-1b")

    def peak(ck, mb, accum):
        cfg = RunConfig(model="pythia-1b", precision="bf16_amp", seq_len=2048, micro_batch=mb, checkpointing=ck,
                        global_batch_seqs=24 if accum else None)
        return memory_model.predict(cfg, 1, pc)

    g = 4.0 * pc.total / 1e9
    assert peak("full", 4, True).grads_live_fwd_bwd / 1e9 == pytest.approx(g)
    assert peak("full", 4, True).peak / 1e9 < limit < peak("full", 6, True).peak / 1e9
    assert peak("full", 6, False).peak / 1e9 < limit                       # E2: 6 fits without accumulation
    assert peak("none", 1, True).peak / 1e9 < limit < peak("none", 2, True).peak / 1e9
    assert peak("none", 2, False).peak / 1e9 < limit                       # E2: 2 fits without accumulation
    # at micro-batch 1 with full checkpointing the optimizer step still sets the peak either way
    assert peak("full", 1, True).peak == pytest.approx(peak("full", 1, False).peak)


# ---------------------------------------------------------------------------------------------
def test_profiled_cpu_run_and_reports(tmp_path):
    exp = tmp_path / "EX"
    cfg = RunConfig.from_dict({**BASE, "name": "prof_tiny", "torch_profile": True, "out_dir": str(exp / "results"),
                               "profile_dir": str(exp / "profiles")})
    res = run(cfg)
    assert res["status"] == "ok"
    s = json.loads((exp / "profiles" / "prof_tiny_rank0.profile.json").read_text())
    assert s["mode"] == "cpu"
    assert {"forward", "backward", "optimizer", "data"} <= set(s["phases_ms"])
    assert s["categories_ms"].get("gemm", 0) > 0
    assert s["ops"] and s["meta"]["precision"] == "fp32"

    # a long validation run compared with two short repeats
    short = {"status": "ok", "timing": {"median_s": 0.10, "iqr_s": 0.002}, "memory": {"peak_allocated_gb": 5.0}}
    for i in (1, 2):
        (exp / "results" / f"short_r{i}.json").write_text(json.dumps(short))
    (exp / "results" / "validation").mkdir()
    series = [[t, 2520 - t, 60 + t / 10, 400, 100] for t in range(0, 300, 5)]
    long = {"status": "ok", "config": {"name": "validate_short", "tags": {"compare_to": "short"}},
            "step_times_s": [0.1005] * 3000, "memory": {"peak_allocated_gb": 5.0},
            "gpu_telemetry": {"series": series, "measure": {"temperature_c": {"max": 89.0}, "throttle_reasons": []}}}
    (exp / "results" / "validation" / "validate_short.json").write_text(json.dumps(long))

    R.all_reports(exp)
    assert (exp / "plots" / "profile_categories.png").exists()
    assert (exp / "plots" / "profile_phases.png").exists()
    assert (exp / "results" / "profile.md").exists()
    assert "aten::" in (exp / "results" / "profile_ops.md").read_text()
    assert (exp / "plots" / "validation_validate_short.png").exists()
    v = R.validation_rows(exp)[0]
    assert v["n_short_runs"] == 2
    assert v["long_vs_short_pct"] == pytest.approx(0.5)
    assert v["verdict"] == "short runs OK"


# ---------------------------------------------------------------------------------------------
def test_cpu_speed_check_rejects_slow_host(monkeypatch):
    """Pod 3: 38 us per GPU op launch, 660 ns per Python loop step -> reject."""
    monkeypatch.delenv("HPC_ALLOW_SLOW_CPU", raising=False)
    slow = {"cpu": {"launch_us": 38.2, "python_loop_ns_per_iter": 660.0}, "devices": []}
    fast = {"cpu": {"launch_us": 8.0, "python_loop_ns_per_iter": 60.0}, "devices": []}
    assert len(calibrate.acceptance(slow, "none", 0)) == 2
    assert calibrate.acceptance(fast, "none", 0) == []
    monkeypatch.setenv("HPC_ALLOW_SLOW_CPU", "1")
    assert calibrate.acceptance(slow, "none", 0) == []


def test_cpu_speed_measures_python_loop():
    c = calibrate.cpu_speed()  # no CUDA here: Python loop (+ /proc/cpuinfo on Linux) only
    assert 0 < c["python_loop_ns_per_iter"] < calibrate.MAX_PYTHON_NS


def test_calibration_ceiling_is_best_gemm_shape():
    """Pod 4 (E0): 8192^3 FP32 gave 54.2 TFLOP/s but training GEMMs reached 60.9 -> use the best shape."""
    shapes = {"fp32": {"8192x8192x8192": 54.2, "2048x2048x8192": 61.0}, "bf16": {"8192x8192x8192": 165.6,
                                                                              "2048x2048x8192": 150.0}}
    c = calibrate.ceilings_from_shapes(shapes)
    assert c["matmul_tflops"] == {"fp32": 61.0, "bf16": 165.6}
    assert c["matmul_tflops_square8192"]["fp32"] == 54.2


def test_memory_model_optimizer_step_temporary():
    """Foreach AdamW adds one full-size temporary at the step (E0: +4.04 GB on Pythia-1B, FP32)."""
    from common import memory_model
    from common.model import count_params

    pc = count_params("tiny")
    P = pc.total

    def t(**kw):
        return memory_model.predict(RunConfig.from_dict({"model": "tiny", **kw}), 1, pc).transient_opt

    assert t(precision="fp32") == pytest.approx(4 * P)
    assert t(precision="bf16_amp") == pytest.approx(4 * P)
    assert t(precision="bf16_pure") == pytest.approx(2 * P)
    assert t(precision="bf16_master") == pytest.approx(6 * P)       # FP32 grads - freed BF16 grads + temporary on the master copy
    assert t(precision="fp32", fused_adam=True) == 0
    assert t(precision="bf16_amp", optimizer="adamw8bit") == 0
    p2 = memory_model.predict(RunConfig.from_dict({"model": "tiny", "precision": "bf16_amp", "parallel": "fsdp_full",
                                                   "fused_adam": True}), 2, pc)
    assert p2.transient_opt == pytest.approx(4 * P / 2)              # FSDP ignores fused; sharded temporary
    off = memory_model.predict(RunConfig.from_dict({"model": "tiny", "precision": "bf16_amp",
                                                    "parallel": "fsdp_offload"}), 2, pc)
    assert off.transient_opt == 0                                     # step runs on the CPU


def test_memory_model_gradients_not_alive_in_forward():
    """zero_grad(set_to_none=True): a single-GPU step starts forward with weights + optimizer
    state only (E1: Pythia-1B forward starts at 12.17 GB, not 16.2). Gradients stay alive through
    forward/backward only in DDP/ZeRO-1 buckets, or under gradient accumulation."""
    from common import memory_model
    from common.model import count_params

    pc = count_params("tiny")
    P = pc.total

    def p(world=1, **kw):
        return memory_model.predict(RunConfig.from_dict({"model": "tiny", "precision": "fp32", **kw}), world, pc)

    single = p()
    assert single.grads == pytest.approx(4 * P)                       # still part of the persistent state
    assert single.grads_live_fwd_bwd == 0
    assert single.fwd_bwd_peak == pytest.approx(12 * P + single.activations + single.logits)
    assert single.peak == pytest.approx(max(single.fwd_bwd_peak, 16 * P + 4 * P))
    assert p(grad_accum=4).grads_live_fwd_bwd == pytest.approx(4 * P)
    assert p(micro_batch=2, global_batch_seqs=8).grads_live_fwd_bwd == pytest.approx(4 * P)
    assert p(micro_batch=2, global_batch_seqs=2).grads_live_fwd_bwd == 0
    assert p(world=2, parallel="ddp").grads_live_fwd_bwd == pytest.approx(4 * P)
    assert p(world=2, parallel="fsdp_full").grads_live_fwd_bwd == 0
    # fused AdamW (no step temporary): the end of backward (all gradients alive) still bounds the peak
    assert p(fused_adam=True, micro_batch=1).peak >= 16 * P


def test_hfu_counts_executed_recompute():
    """Non-reentrant checkpointing skips each block's MLP down-projection (E2 profile), and under
    attention-only checkpointing recomputes just QKV + attention."""
    from common import metrics
    from common.model import count_params

    pc = count_params("tiny")
    h, i, s = pc.hidden, pc.intermediate, 2048
    base = metrics.model_flops_per_token(pc, s)
    full = metrics.hardware_flops_per_token(pc, s, pc.n_layers, 0)
    assert full - base == pytest.approx(pc.n_layers * (2 * (pc.per_layer - (i * h + h)) + 4 * h * s))
    attn = metrics.hardware_flops_per_token(pc, s, 0, pc.n_layers)
    assert attn - base == pytest.approx(pc.n_layers * (2 * (3 * h * h + 3 * h) + 4 * h * s))
    assert metrics.hardware_flops_per_token(pc, s, 0, 0) == base


def test_memory_model_checkpointing_autocast_copies():
    """E2: inside checkpointed regions autograd saves no autocast weight copy, so only copies of
    non-checkpointed matmuls survive into backward; all are cached at the forward peak."""
    from common import memory_model
    from common.model import count_params

    pc = count_params("tiny")

    def p(**kw):
        return memory_model.predict(RunConfig.from_dict({"model": "tiny", "precision": "bf16_amp", **kw}), 1, pc)

    none, full = p(), p(checkpointing="full")
    assert none.autocast_fwd == none.autocast_bwd == pytest.approx(2 * pc.non_embedding)
    assert full.autocast_fwd == pytest.approx(2 * pc.non_embedding)
    assert full.autocast_bwd == pytest.approx(2 * pc.non_embedding - 2 * pc.n_layers * pc.per_layer)
    attn = p(checkpointing="attn")
    assert attn.autocast_bwd == pytest.approx(2 * pc.non_embedding - 2 * pc.n_layers * pc.attention_per_layer)
    half = p(checkpointing="every_k", ckpt_every=2)
    assert full.autocast_bwd < half.autocast_bwd < none.autocast_bwd
    assert p(precision="fp32").autocast_fwd == 0
    # stored activations exclude the rematerialised layer, reported separately
    assert full.remat > 0 and none.remat == 0
    assert full.activations < none.activations
    assert full.fwd_bwd_peak == max(full.fwd_peak, full.bwd_peak)


# ----------------------------------------------------------------------------------------------
# E4 preparation: configs, ladder design, fused AdamW under accumulation
# ----------------------------------------------------------------------------------------------
E4 = sweep.REPO_ROOT / "E4_composition"
OOM_AT_GB = 24.7


def _e4_runs(name: str) -> list[dict]:
    import yaml

    path = E4 / "configs" / f"{name}.yaml"
    return sweep.expand(yaml.safe_load(path.read_text()), {}, E4)


def test_e4_every_run_uses_expandable_segments():
    for name in ("correctness", "pareto", "throughput", "maxbatch", "profile"):
        for r in _e4_runs(name):
            assert r.get("alloc_conf") == "expandable_segments:True", (name, r["name"])


def test_e4_ladder_runs_each_combination_up_to_its_first_predicted_oom():
    """pareto.yaml replaces the model search: each grid must end at exactly one predicted-OOM rung."""
    by_variant: dict[str, list[float]] = {}
    for r in _e4_runs("pareto"):
        peak = memory_model.predict(RunConfig.from_dict(r), 1).peak / 1e9
        by_variant.setdefault(r["tags"]["variant"], []).append(peak)
    for variant, peaks in by_variant.items():
        assert all(p <= OOM_AT_GB for p in peaks[:-1]), variant
        assert peaks[-1] > OOM_AT_GB, variant


def test_e4_fused_adamw_exposes_the_accumulated_gradient():
    base = {"model": "pythia-1.4b", "precision": "bf16_amp", "checkpointing": "full", "fused_adam": True}
    no_acc = memory_model.predict(RunConfig.from_dict(base), 1).peak / 1e9
    acc = memory_model.predict(RunConfig.from_dict({**base, "global_batch_seqs": 24}), 1).peak / 1e9
    assert no_acc < OOM_AT_GB < acc
    # foreach AdamW on 1B: the optimizer-step branch hides accumulation entirely (E3: 20.24 either way)
    fe = {"model": "pythia-1b", "precision": "bf16_amp", "checkpointing": "full"}
    assert memory_model.predict(RunConfig.from_dict(fe), 1).peak == pytest.approx(
        memory_model.predict(RunConfig.from_dict({**fe, "global_batch_seqs": 24}), 1).peak)


def test_flatten_reports_fused_adam():
    row = A.flatten({"config": {"name": "r", "fused_adam": True, "optimizer": "adamw"}, "status": "ok"})
    assert row["fused_adam"] is True


def test_check_bnb_skips_without_cuda(monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("check_bnb", sweep.REPO_ROOT / "scripts" / "check_bnb.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod.torch.cuda, "is_available", lambda: False)
    assert mod.main() == 0


def test_bf16_weight_constants_refined_after_e4():
    """E4: BF16-weight modes hold less in the loss and a little more per stored layer."""
    pc = count_params("pythia-1b")
    n = 2048 * 12 * pc.vocab
    cfg = RunConfig(model="pythia-1b", precision="bf16_pure", checkpointing="full", micro_batch=12,
                    optimizer="adamw8bit", global_batch_seqs=24)
    assert memory_model.logits_bytes(cfg, pc) == pytest.approx(12.2 * n)
    assert memory_model.logits_fwd_bytes(cfg, pc) == pytest.approx(10.2 * n)
    # measured 22.77 GB (backward_accum); the AMP-fitted constants predicted 24.99 (an OOM)
    assert memory_model.predict(cfg, 1, pc).peak / 1e9 == pytest.approx(22.77, abs=0.15)
    # AMP unchanged
    amp = RunConfig(model="pythia-1b", precision="bf16_amp", micro_batch=12)
    assert memory_model.logits_bytes(amp, pc) == pytest.approx(14.0 * n)
    # 8-bit AdamW counts the block scales: 2 + 8/256 B/param
    assert memory_model.bytes_per_param(cfg)["optimizer"] == pytest.approx(2.03125)
