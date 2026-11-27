"""E6 preparation: NVLink acceptance, the 24.6 GB allocator cap, E6 configs = E5's,
memory predictions under the cap, alpha-beta predictions and the PCIe-vs-NVLink analysis on synthetic
results."""

from __future__ import annotations

import importlib.util
import json

import pytest
import yaml

from common import calibrate, comm_model, memory_model, sweep, train
from common.config import RunConfig

ROOT = sweep.REPO_ROOT
E5 = ROOT / "E5_sharding_scaling"
E6 = ROOT / "E6_interconnect"
CONFIGS = ["correctness", "memory", "scaling_strong", "scaling_weak", "profile", "nsys", "validation"]

A100_TOPO = (
    "\x1b[4m\tGPU0\tGPU1\tGPU2\tGPU3\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID\x1b[0m\n"
    "GPU0\t X \tNV12\tNV12\tNV12\t0-63\t0\t\tN/A\n"
    "GPU1\tNV12\t X \tNV12\tNV12\t0-63\t0\t\tN/A\n"
    "GPU2\tNV12\tNV12\t X \tNV12\t64-127\t1\t\tN/A\n"
    "GPU3\tNV12\tNV12\tNV12\t X \t64-127\t1\t\tN/A\n\nLegend:\n\n  X    = Self\n"
    "  NV#  = Connection traversing a bonded set of # NVLinks\n"
)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------------------------- NVLink check
def test_gpu_links_parses_both_topologies():
    assert calibrate.gpu_links(A100_TOPO) == {f"{i}-{j}": "NV12" for i in range(4) for j in range(i + 1, 4)}
    pcie = calibrate.gpu_links((ROOT / "hardware/4xRTX4090/hu58t50afe96u7/topo_session.txt").read_text())
    assert pcie == {"0-1": "NODE", "0-2": "SYS", "0-3": "SYS", "1-2": "SYS", "1-3": "SYS", "2-3": "NODE"}


def test_nvlink_acceptance():
    dev = {"index": 0, "host_gbps": {"h2d": 25.0}, "under_load": {"pcie.link.gen.current": "4",
                                                                  "pcie.link.width.current": "16"}}
    devs = [{**dev, "index": i} for i in range(4)]
    nv = {"cpu": {}, "devices": devs, "runpod_mem_gb": "500",
          "topology": {"gpu_links": calibrate.gpu_links(A100_TOPO)}}
    assert calibrate.acceptance(nv, "multigpu,nvlink,offload", 45) == []
    pcie = {**nv, "topology": {"gpu_links": {"0-1": "NV12", "0-2": "SYS", "0-3": "NV12", "1-2": "NV12",
                                             "1-3": "NV12", "2-3": "NV12"}}}
    problems = calibrate.acceptance(pcie, "multigpu,nvlink", 0)
    assert len(problems) == 1 and "0-2 (SYS)" in problems[0]
    assert calibrate.acceptance(pcie, "multigpu", 0) == []        # E5's requirement ignores the links
    assert any("NVLink" in p for p in calibrate.acceptance({**nv, "topology": {}}, "nvlink", 0))
    assert any("only 1 GPU" in p for p in calibrate.acceptance({**nv, "devices": devs[:1]}, "nvlink", 0))


# ---------------------------------------------------------------------------------------------- memory cap
def test_memory_cap_gb_matches_a_4090_allocator():
    cfg = RunConfig(memory_cap_gb=24.6)
    a100 = 85.1e9  # A100-SXM4-80GB total_memory (~79.2 GiB)
    assert train.memory_fraction_for(cfg, a100) * a100 / 1e9 == pytest.approx(24.6)
    assert train.memory_fraction_for(cfg, 25.25e9) == pytest.approx(24.6 / 25.25)  # on a 4090: ~no-op
    assert train.memory_fraction_for(cfg, 20e9) is None                            # smaller device
    assert train.memory_fraction_for(RunConfig(memory_fraction=0.3), a100) == 0.3   # old knob unchanged
    assert train.memory_fraction_for(RunConfig(), a100) is None
    with pytest.raises(ValueError):
        RunConfig(memory_fraction=0.3, memory_cap_gb=24.6).validate()


# ---------------------------------------------------------------------------------------------- configs
def _runs(exp, name, nproc):
    return sweep.expand(yaml.safe_load((exp / "configs" / f"{name}.yaml").read_text()), {}, exp, nproc)


@pytest.mark.parametrize("name", CONFIGS)
def test_e6_configs_are_e5s_plus_the_cap(name):
    """The PCIe side of E6 is E5's results, paired by run name: every run must be the same job."""
    for p in (1, 2, 4):
        e5 = {r["name"]: r for r in _runs(E5, name, p)}
        e6 = {r["name"]: r for r in _runs(E6, name, p)}
        assert e5.keys() == e6.keys()
        for n, r in e6.items():
            assert r["memory_cap_gb"] == 24.6, n
            assert r["alloc_conf"] == "expandable_segments:True", n
            strip = lambda d: {k: v for k, v in d.items()
                               if k not in ("experiment", "memory_cap_gb", "out_dir", "profile_dir")}
            assert strip(r) == strip(e5[n]), n


def test_e6_memory_predictions_under_the_cap():
    """Same OOMs as on the 4090: DDP at 1.4B; everything else fits under 24.6 GB, incl. E5's tightest
    run (DDP + accumulation, 23.4 GB)."""
    peaks = {}
    for name in ("memory", "scaling_strong", "scaling_weak"):
        for p in ((2, 4) if name == "memory" else (1, 2, 4)):  # run.sh: memory.yaml at p > 1 only
            for r in _runs(E6, name, p):
                cfg = RunConfig.from_dict(r)
                if cfg.global_batch_seqs:
                    cfg.grad_accum = cfg.global_batch_seqs // (cfg.micro_batch * p)
                peaks[r["name"]] = memory_model.predict(cfg, p).peak / 1e9
    ooms = {n for n, v in peaks.items() if v > 24.6}
    assert ooms == {"ddp_model1p4b_p2", "ddp_model1p4b_p4", "ddp_fused_model1p4b_p2", "ddp_fused_model1p4b_p4"}
    assert 23.0 < peaks["strong_ddp_p4_r1"] < 24.0


# ---------------------------------------------------------------------------------------------- predictions
def test_e6_predictions_nvlink_scales_pcie_does_not():
    mod = _load("e6_analyze", E6 / "analyze.py")
    nv = {p: mod.placeholder_fits(p, 200.0, 25.0) for p in (2, 4)}
    assert nv[4]["all_reduce"].busbw_gbps == pytest.approx(200.0)
    rows = mod.predict_rows(nv, mod.COMPUTE[mod.NVLINK], mod.NVLINK)
    strong4 = [r for r in rows if r["kind"] == "strong" and r["p"] == 4]
    assert len(strong4) == 4 and all(r["eff_lo"] > 0.7 for r in strong4)
    assert all(r["comm_over_compute"] < 0.35 for r in rows)
    # PCIe at E5's measured 1.47 GB/s (p = 4): communication-bound, efficiency below 0.1
    pcie = {4: mod.placeholder_fits(4, 1.47, 50.0)}
    for r in mod.predict_rows(pcie, mod.COMPUTE[mod.PCIE], mod.PCIE):
        if r["kind"] == "strong":
            assert r["eff_hi"] < 0.1, r["mode"]


# ---------------------------------------------------------------------------------------------- analysis
def _bench(world, alpha, busbw):
    rows = []
    for op in comm_model.OPS:
        algbw = busbw * 1e9 / comm_model.BUS_FACTOR[op](world)
        n = 8 * 1024
        while n <= 1024**3:
            t = alpha + n / algbw
            rows.append({"op": op, "bytes": n, "time_us": t * 1e6, "algbw_gbps": n / t / 1e9,
                         "busbw_gbps": n / t / 1e9 * comm_model.BUS_FACTOR[op](world)})
            n *= 4
    return {"world": world, "rows": rows}


def _result(name, variant, par, world, median_s, pod, gpu, k=1, peak=10.0):
    cfg = RunConfig.from_dict({"name": name, "model": "pythia-1b", "precision": "bf16_amp", "checkpointing": "full",
                               "parallel": par, "grad_accum": k, "tags": {"variant": variant},
                               "alloc_conf": "expandable_segments:True"}).to_dict()
    tps = 2048 * k * world / median_s
    return {"config": cfg, "status": "ok", "world_size": world, "grad_accum": k, "timing": {"median_s": median_s},
            "throughput": {"tokens_per_s": tps, "tokens_per_s_per_gpu": tps / world},
            "memory": {"peak_allocated_gb": peak, "phases_gb": {"forward": {"peak": peak - 1, "start": 5.0}}},
            "env": {"pod_id": pod, "gpu_name": gpu}, "losses": [10.0, 9.0], "grad_norms": [1.0, 1.0]}


def test_e6_analysis_on_synthetic_results(tmp_path):
    sides = {"E5": ("pcie", "NVIDIA GeForce RTX 4090", "4xRTX4090", 1.3, 1.47),
             "E6": ("nvpod", "NVIDIA A100-SXM4-80GB", "4xA100-SXM4-80GB", 0.76, 200.0)}
    for exp, (pod, gpu, ptype, t1, busbw) in sides.items():
        res = tmp_path / exp / "results"
        res.mkdir(parents=True)
        for mode in ("ddp", "fsdp_full"):
            for p in (1, 2, 4):
                t = t1 if p == 1 else t1 / p * (1.1 if exp == "E6" else 4.0 * p)
                for rep in (1, 2, 3):
                    r = _result(f"strong_{mode}_p{p}_r{rep}", f"strong_{mode}", mode, p, t, pod, gpu, k=8 // p)
                    (res / f"{r['config']['name']}.json").write_text(json.dumps(r))
            r = _result(f"{mode}_model1b_p2", mode, mode, 2, 0.2, pod, gpu, peak=10.0 if exp == "E5" else 10.05)
            (res / f"{r['config']['name']}.json").write_text(json.dumps(r))
        hw = tmp_path / "hardware" / ptype / pod
        hw.mkdir(parents=True)
        for p in (2, 4):
            (hw / f"comm_p{p}.json").write_text(json.dumps(_bench(p, 30e-6, busbw)))

    mod = _load("e6_analyze_t", E6 / "analyze.py")
    mod.main(exp=tmp_path / "E6", e5_exp=tmp_path / "E5", root=tmp_path)
    out = tmp_path / "E6" / "results"
    comm = (out / "interconnect_comm.md").read_text()
    assert "NVLink / PCIe" in comm and "136" in comm  # 200 / 1.47
    scaling = (out / "scaling_vs.md").read_text()
    assert "NVLink efficiency" in scaling and "0.909" in scaling  # E6 strong at p: 1 / 1.1
    assert "ddp_model1b_p2" in (out / "memory_vs.md").read_text()
    assert (out / "comm_model_vs.md").exists() and (out / "network_roofline.md").exists()
    assert (tmp_path / "E6" / "plots" / "network_roofline.png").exists()
    assert "E6 (A100 NVLink)" in (out / "scaling.md").read_text()  # E5's tables, retitled
