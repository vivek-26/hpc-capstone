"""E7 preparation: the ladder brackets every predicted boundary with margin, per-p
rungs (nproc_in), the 24.6 GB cap everywhere, host-RAM measurement and the host_oom status, the OOM
location, and the analysis on synthetic results."""

from __future__ import annotations

import importlib.util
import json
import shutil

import pytest
import yaml

from common import analysis as A
from common import hostmem, memory_model, sweep
from common.config import RunConfig

ROOT = sweep.REPO_ROOT
E7 = ROOT / "E7_max_model"
CAP = 24.6


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _runs(name, nproc, exp=E7):
    return sweep.expand(yaml.safe_load((exp / "configs" / f"{name}.yaml").read_text()), {}, exp, nproc)


# ---------------------------------------------------------------------------------------------- configs
def test_ladder_runs_per_gpu_count():
    names = {p: {r["name"] for r in _runs("ladder", p)} for p in (1, 2, 4)}
    assert names[1] == {"fsdp_full_model1b_p1", "fsdp_full_model1p4b_p1", "fsdp_full_pure_model1p4b_p1",
                        "fsdp_full_pure_model2p8b_p1", "fsdp_offload_model6p9b_p1", "fsdp_offload_model12b_p1"}
    assert names[2] == {"fsdp_full_model1p4b_p2", "fsdp_full_model2p8b_p2", "fsdp_full_pure_model2p8b_p2",
                        "fsdp_full_pure_model6p9b_p2"}
    assert len(names[4]) == 12 and "fsdp_full_pure_model12b_p4" in names[4] and "ddp_model1p4b_p4" in names[4]
    assert sum(len(v) for v in names.values()) == 22


@pytest.mark.parametrize("name", ["ladder", "correctness", "profile"])
def test_every_e7_run_is_capped_with_expandable_segments(name):
    for p in (1, 2, 4):
        for r in _runs(name, p):
            assert r["memory_cap_gb"] == CAP, r["name"]
            assert r["alloc_conf"] == "expandable_segments:True", r["name"]
            assert "memory_fraction" not in r, r["name"]


def test_nproc_in_selects_and_validates(tmp_path):
    exp = tmp_path / "EX"
    spec = {"experiment": "EX", "base": {"model": "tiny"},
            "variants": [{"name": "a", "parallel": "fsdp_full", "nproc_in": [2]},
                         {"name": "b", "parallel": "fsdp_full", "nproc_in": [1, 4]},
                         {"name": "c", "parallel": "fsdp_full"}]}
    old = sweep.REPO_ROOT
    try:
        sweep.REPO_ROOT = tmp_path
        assert [r["name"] for r in sweep.expand(spec, {}, exp, 2)] == ["a_p2", "c_p2"]
        assert [r["name"] for r in sweep.expand(spec, {}, exp, 4)] == ["b_p4", "c_p4"]
        bad = {**spec, "variants": [{"name": "x", "nproc_in": 4}]}
        with pytest.raises(ValueError, match="nproc_in"):
            sweep.expand(bad, {}, exp, 4)
    finally:
        sweep.REPO_ROOT = old


def _pred(r, p):
    world = p if r.get("parallel", "none") != "none" else 1
    return memory_model.predict(RunConfig.from_dict(r), world)


def test_ladder_brackets_every_boundary_with_margin():
    """Per configuration and p: the lower rung fits with >= 3 GB to spare, the upper rung is predicted
    to OOM by >= 3 GB (offload: both fit, host RAM below the 250 GB the pod must have)."""
    for p in (1, 2, 4):
        groups: dict[str, list] = {}
        for r in _runs("ladder", p):
            groups.setdefault(r["tags"]["variant"], []).append(r)
        for variant, runs in groups.items():
            peaks = [_pred(r, p).peak / 1e9 for r in runs]
            if variant == "fsdp_offload":
                assert all(v < 4.0 for v in peaks), (variant, p, peaks)
                hosts = [_pred(r, p).cpu_offloaded * p / 1e9 for r in runs]
                assert max(hosts) < 200 and max(hosts) == pytest.approx(16 * 11.846, rel=0.01)
                continue
            assert len(runs) == 2, (variant, p)
            assert peaks[0] <= CAP - 3.0, (variant, p, peaks)
            assert peaks[1] >= CAP + 3.0, (variant, p, peaks)


def test_correctness_and_profile_runs_fit():
    for name in ("correctness", "profile"):
        for r in _runs(name, 4):
            assert _pred(r, 4).peak / 1e9 < CAP - 3.0, r["name"]


def test_predicted_oom_moment_accounts_for_lazy_optimizer_state():
    mod = _load("e7_analyze_p", E7 / "analyze.py")
    at = {cfg["name"]: mod.first_branch_over(_pred(cfg, p)) for cfg, p in mod.ladder_runs()}
    assert at["zero1_model2p8b_p4"] == "forward, step 0"         # replicated weights + buckets + casts
    assert at["ddp_model1p4b_p4"] == "optimizer, step 0"         # step 0's forward has no Adam state
    assert at["fsdp_full_pure_model12b_p4"] == "optimizer, step 0"
    assert at["fsdp_full_pure_model6p9b_p4"] is None and at["fsdp_offload_model12b_p1"] is None


# ---------------------------------------------------------------------------------------------- host RAM
def test_hostmem_readers(monkeypatch):
    assert hostmem.parse_oom_kills("low 0\nhigh 0\nmax 3\noom 2\noom_kill 1\noom_group_kill 0\n") == 1
    assert hostmem.parse_oom_kills("oom_kill_disable 0\nunder_oom 0\noom_kill 4\n") == 4   # cgroup v1
    assert hostmem.parse_oom_kills(None) is None
    assert hostmem.rss_peak_bytes() > 10e6
    values = iter([1, 100e9, 150e9, 180e9, 170e9, 170e9, 170e9])  # first read: the enabled check
    monkeypatch.setattr(hostmem, "cgroup_usage_bytes", lambda: int(next(values, 170e9)))
    monkeypatch.setattr(hostmem, "cgroup_limit_bytes", lambda: int(471e9))
    s = hostmem.HostMemorySampler(True, interval_s=0.01)
    s.start()
    out = hostmem.summary(s)["cgroup"]
    assert out["baseline_gb"] == pytest.approx(100) and out["peak_gb"] == pytest.approx(180)
    assert out["delta_gb"] == pytest.approx(80) and out["limit_gb"] == pytest.approx(471)
    monkeypatch.setattr(hostmem, "cgroup_usage_bytes", lambda: None)
    assert hostmem.HostMemorySampler(True).stop() is None   # no cgroup (macOS): disabled


def test_host_rss_sum_over_ranks():
    r = {"host_memory": {"rss_peak_gb": 30.0}, "per_rank": [{"host_rss_peak_gb": v} for v in (30, 31, 29, 30)]}
    assert A._host_rss_sum(r) == pytest.approx(120)
    assert A._host_rss_sum({"host_memory": {"rss_peak_gb": 5.0}}) == 5.0


def test_sweep_records_host_oom(tmp_path):
    runner = sweep.Runner({}, tmp_path, 1, False, False)
    cfg = {"name": "x", "out_dir": str(tmp_path)}
    log = tmp_path / "x.log"
    log.write_text("torch.distributed.elastic... Signal 9 (SIGKILL) received by PID 1234\n")
    old = sweep.REPO_ROOT
    try:
        sweep.REPO_ROOT = tmp_path
        res = tmp_path / "x.json"
        assert runner._status(res, log, -9, False, cfg, 0.0, host_oom=True) == "host_oom"
        assert json.loads(res.read_text())["status"] == "host_oom"
        res.unlink()
        assert runner._status(res, log, -9, False, cfg, 0.0, host_oom=False) == "failed"
        res.unlink()
        log.write_text("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB\n")
        assert runner._status(res, log, 1, False, cfg, 0.0, host_oom=True) == "oom"   # GPU OOM wins
    finally:
        sweep.REPO_ROOT = old
    assert "host_oom" in sweep.DONE


def test_oom_info_from_log():
    mod = _load("e7_analyze_o", E7 / "analyze.py")
    text = ("[train] rank 2: out of memory in optimizer at step 0\n"
            "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.60 GiB. GPU 2 has a total capacity "
            "of 79.25 GiB of which 54.1 GiB is free. Including non-PyTorch memory, this process has 23.75 GiB "
            "memory in use. Of the allocated memory 22.10 GiB is allocated by PyTorch, and 512.00 MiB is reserved "
            "by PyTorch but unallocated.\n")
    info = mod.oom_info(text)
    assert info["oom_phase"] == "optimizer" and info["oom_step"] == 0
    assert info["oom_alloc_gb"] == pytest.approx(22.10 * 2**30 / 1e9)
    assert info["oom_request_gb"] == pytest.approx(1.6 * 2**30 / 1e9)


# ---------------------------------------------------------------------------------------------- analysis
def _ok_result(cfg, p, peak, median_s, host=None):
    rc = RunConfig.from_dict(cfg).to_dict()
    world = p if cfg.get("parallel", "none") != "none" else 1
    tps = 2048 * world / median_s
    r = {"config": rc, "status": "ok", "world_size": world, "grad_accum": 1, "timing": {"median_s": median_s},
         "throughput": {"tokens_per_s": tps, "tokens_per_s_per_gpu": tps / world},
         "memory": {"peak_allocated_gb": peak}, "env": {"pod_id": "nv", "gpu_name": "NVIDIA A100-SXM4-80GB"},
         "losses": [10.0, 9.5], "grad_norms": [1.0, 0.9]}
    if host is not None:
        r["host_memory"] = {"rss_peak_gb": host / world, "cgroup": {"delta_gb": host + 10, "limit_gb": 471.0}}
        r["per_rank"] = [{"host_rss_peak_gb": host / world} for _ in range(world)]
    return r


def test_e7_analysis_on_synthetic_results(tmp_path):
    exp = tmp_path / "E7_max_model"
    res = exp / "results"
    (res / "logs").mkdir(parents=True)
    shutil.copytree(E7 / "configs", exp / "configs")
    mod = _load("e7_analyze_s", E7 / "analyze.py")
    for cfg, p in mod.ladder_runs(exp=exp):
        pred = _pred(cfg, p)
        name = cfg["name"]
        if pred.peak / 1e9 <= CAP:
            host = pred.cpu_offloaded * p / 1e9 + 16 if cfg["parallel"] == "fsdp_offload" else None
            r = _ok_result(cfg, p, pred.peak / 1e9 + 0.05, 1.0, host)
        else:
            log = f"E7_max_model/results/logs/{name}.log"
            (tmp_path / log).write_text("[train] rank 0: out of memory in optimizer at step 0\n"
                                        "CUDA out of memory. Of the allocated memory 23.90 GiB is allocated by PyTorch\n")
            r = {"config": cfg, "status": "oom", "returncode": 1, "log": log}
        (res / f"{name}.json").write_text(json.dumps(r))
    for name in ("corr_pure_single", "corr_pure_single_repeat", "corr_pure_fsdp_full_p4"):
        cfg = {"name": name, "model": "pythia-160m", "precision": "bf16_pure", "tags": {"variant": name}}
        (res / f"{name}.json").write_text(json.dumps(_ok_result(cfg, 1, 3.0, 0.1)))

    mod.main(exp=exp, root=tmp_path)
    mx = A.pd.read_csv(res / "max_model.csv")
    row = lambda v, p: mx[(mx["variant"] == v) & (mx["p"] == p)].iloc[0]
    assert row("fsdp_full_pure", 4)["max_fit"] == "pythia-6.9b" and row("fsdp_full_pure", 4)["first_oom"] == "pythia-12b"
    assert row("fsdp_full", 1)["max_fit"] == "pythia-1b" and row("fsdp_full", 2)["max_fit"] == "pythia-1.4b"
    assert row("fsdp_offload", 1)["max_fit"] == "pythia-12b"
    assert "top of the Pythia family" in row("fsdp_offload", 4)["limit"]
    assert "optimizer, step 0" in row("ddp", 4)["limit"]
    assert mx["as_predicted"].all()
    assert "corr_pure_fsdp_full_p4" in (res / "correctness.md").read_text()
    off = (res / "offload.md").read_text()
    assert "pythia-12b" in off and "FSDP full + pure BF16" in off
    for plot in ("max_model", "max_vs_p", "peak_vs_pred", "offload"):
        assert (exp / "plots" / f"{plot}.png").exists(), plot


def test_e7_predict_tables(tmp_path):
    exp = tmp_path / "E7_max_model"
    (exp / "results").mkdir(parents=True)
    shutil.copytree(E7 / "configs", exp / "configs")
    mod = _load("e7_analyze_t", E7 / "analyze.py")
    mod.predict_tables(exp)
    text = (exp / "results" / "predictions_max.md").read_text()
    assert "| FSDP full + pure BF16 | 4 | pythia-6.9b |" in text
    assert "| FSDP full + CPU offload | 1 | pythia-12b |" in text
