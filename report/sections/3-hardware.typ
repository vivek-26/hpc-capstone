#import "../template.typ": *

= Hardware Specifications <sec:hardware>

== Compute platform and software stack <sec:platform>

All GPU work ran on Runpod Secure Cloud pods rented by the hour. A laptop was used only for editing,
CPU tests and analysis. Every pod ran the same container image, and `setup.sh` recorded the software
versions on each pod (`hardware/<pod-type>/<pod-id>/software.txt`). They were identical on all nine pods
(@tab:software).

#figure(
  caption: caption-for([Software stack, identical on every pod.], [Software stack]),
  table(
    columns: (auto, 1fr),
    table.header[component][version],
    [container image], [`runpod/pytorch:2.1.0-cu1281-torch291-ubuntu2404`],
    [Python, PyTorch], [3.12.3, 2.9.1+cu128],
    [CUDA, cuDNN, NCCL], [12.8, 9.10.2, 2.27.5],
    [transformers, bitsandbytes], [4.57.6, 0.50.2],
    [Nsight Systems], [2025.6.3],
  ),
) <tab:software>

Using rented pods means each session may land on a different host machine, even for the same GPU
type. The project treated this as something to measure rather than assume: every pod was calibrated
and checked at the start of its session (@sec:calibration), and every result file records the pod it
ran on.

== Machines used <sec:pods>

@tab:pods lists every pod, with values measured on the pod itself. Single-GPU experiments (E0–E4)
used one RTX 4090 (24 GB, Ada). The scaling study used four RTX 4090s connected through PCIe (E5) and
four A100 SXM 80 GB connected by NVLink (E6, E7).

#figure(
  caption: caption-for([Pods used, one row per session. RAM is the container's memory limit; H2D is pinned
    host-to-GPU bandwidth; launch is CPU time per small GPU operation; all measured by
    `common/calibrate.py` (`hardware/*/*/calibration.json`). BF16 is the best of six GEMM shapes per
    GPU (range over the four GPUs on multi-GPU pods).], [Pods used]),
  text(size: 7.5pt, table(
    columns: (auto, auto, auto, auto, auto, auto, auto, auto, auto),
    align: (left, left, left, left, right, right, right, right, right),
    table.header[pod][used for][GPUs][host CPU][RAM (GB)][BF16 (TFLOP/s)][HBM (GB/s)][H2D (GB/s)][launch (µs)],
    [`2vehn25g8xav8x`], [rejected], [1× RTX 4090], [AMD EPYC 7B13], [41], [163], [919], [22.9], [38#super[a]],
    [`d55fcxr8rggur9`], [E0], [1× RTX 4090], [Intel Xeon Gold 6133], [50], [166], [920], [6.2], [8.4],
    [`i59ofmlojollar`], [E1], [1× RTX 4090], [Intel Xeon Gold 6133], [50], [167], [920], [7.9], [8.7],
    [`dngym7fiq7xme8`], [E2], [1× RTX 4090], [AMD EPYC 7K62], [31], [171], [920], [13.4], [7.7],
    [`myx9c5tr4hxhea`], [E3], [1× RTX 4090], [Intel Xeon Gold 6133], [50], [167], [920], [7.9], [14.6],
    [`iiyefr7o4b33eg`], [E4], [1× RTX 4090], [AMD Threadripper 7960X], [83], [169], [920], [26.6], [2.9],
    [`hu58t50afe96u7`], [E5], [4× RTX 4090], [AMD EPYC 7452 (2 sockets)], [574], [161–166], [943], [22.3], [8.0],
    [`xz60d4jibj3lac`], [E6], [4× A100 SXM], [Intel Xeon Platinum 8470], [471], [270–272], [1,758], [25.8], [5.9],
    [`cxugow1fr9kffr`], [E7], [4× A100 SXM], [AMD EPYC 7742], [1,001], [251–260], [1,764], [25.4], [7.5],
  )),
) <tab:pods>
#text(size: 8pt)[#super[a] Measured before the CPU check was automated; recorded in `common/calibrate.py`.]

== Calibration and acceptance check <sec:calibration>

The course's advice is to measure your own roofs rather than trust datasheets @course-week5.
`common/calibrate.py` runs at the start of every session and measures, on that pod:

- *Compute ceilings:* the best of six square and transformer-shaped matrix multiplications per data
  type (BF16, FP16, TF32, FP32). These are the roofs for the roofline plots and the "calibrated" MFU.
- *Memory bandwidth:* a large device-to-device copy (920–943 GB/s on the RTX 4090s, 1.76 TB/s on the A100s).
- *Host link:* pinned host-to-device and device-to-host bandwidth, also under load on all GPUs at once.
- *Host CPU speed:* CPU time per small GPU operation launch, and per iteration of a plain Python loop.

*The acceptance check exists because of a bad host.* The first pod (`2vehn25g8xav8x`) had a normal GPU
but a host CPU about ten times slower than usual: 38 µs of CPU time per GPU operation launch (normal
5–12 µs) and 660 ns per Python loop iteration. Training was then limited by the CPU: on Pythia-160M the
GPU was idle 93% of the time, and Pythia-410M and 1B took the same step time. Throughput on that pod
would have measured the host, not the techniques. Since then every pod must pass limits of 20 µs per
launch and 200 ns per loop iteration, roughly three times away from both a normal server and the bad
host, before any experiment runs. Sessions that use CPU offload also require at least 20 GB/s of pinned
host-to-GPU bandwidth on every GPU (PCIe 4.0 ×16 class) and enough host RAM, and E6 and E7 require an
NVLink connection between every pair of GPUs.

The check also explains a spread visible in @tab:pods: host-to-GPU bandwidth ranged from 6.2 to
26.6 GB/s on nominally identical RTX 4090 pods. This does not matter for single-GPU training, where data
is moved once, but it decides whether CPU offload is viable.

== GPU interconnect <sec:interconnect-hw>

The two multi-GPU pod types differ in how GPUs talk to each other, which is what E6 compares:

- *4× RTX 4090 (E5).* Consumer GPUs without peer-to-peer access. NCCL reports "P2P is disabled between
  connected GPUs" and uses its `SHM/direct` transport: every byte goes GPU → host memory → GPU over two
  PCIe links. GPUs 0–1 and 2–3 sit on different NUMA nodes of a two-socket host, so a four-GPU ring also
  crosses the socket interconnect, the NUMA effect the course warns about @course-week2.
- *4× A100 SXM (E6, E7).* Every pair of GPUs is connected by twelve NVLink links (`NV12` in
  `nvidia-smi topo -m`), and NCCL uses direct peer-to-peer transfers.

@tab:busbw gives the collective bandwidth measured on each pod with `common/comm_bench.py`, fitted with
the α-β model of @sec:p-sharding. NVLink is 36–43 times faster at two GPUs and 120–128 times faster at
four. On PCIe the bandwidth *falls* from two to four GPUs because of the cross-socket hops; on NVLink it
rises.

#figure(
  caption: caption-for([Collective bandwidth (bus bandwidth, nccl-tests convention) and latency α fitted on
    8 KB–1 GB BF16 messages (`E6_interconnect/results/interconnect_comm.md`).], [Collective bandwidth, PCIe against NVLink]),
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    align: (right, left, right, right, right, right, right),
    table.header[p][collective][PCIe α (µs)][PCIe GB/s][NVLink α (µs)][NVLink GB/s][NVLink / PCIe],
    [2], [all-reduce], [57.3], [3.75], [21.2], [157], [42],
    [2], [all-gather], [42.6], [3.34], [19.7], [119], [36],
    [2], [reduce-scatter], [43.7], [3.33], [20.8], [144], [43],
    [4], [all-reduce], [46.9], [1.47], [23.6], [177], [120],
    [4], [all-gather], [46.6], [1.27], [19.5], [156], [123],
    [4], [reduce-scatter], [50.8], [1.30], [21.0], [167], [128],
  ),
) <tab:busbw>

== Controlling for hardware variation <sec:hw-variation>

The evaluation guidelines take differences in hardware into account, and so did the experiment design:

- *Comparisons within one pod.* Every comparison that a conclusion rests on (one technique against its
  reference) was made between runs on the same pod in the same session.
- *Repeated configurations across pods.* Where an experiment re-ran an earlier configuration, the
  results agreed: E1's FP32 runs repeated E0 within 1–1.5% in step time with identical peak memory;
  E3's controls repeated E2 within 0.7–1.3%; E4 repeated E1 within 0.6% and E3 within 0.8%; E7's DDP run
  repeated E6 within 0.7%. Memory never differed between pods.
- *The same memory budget on different GPUs.* An A100 has 80 GB, so E6 and E7 capped each process at
  24.6 GB of allocator memory (`memory_cap_gb`), which is what an RTX 4090's allocator can reach once the
  CUDA context and NCCL buffers are taken out. With the cap, E6 reproduced every E5 memory peak within
  0.013 GB and the same out-of-memory outcomes, so E5 and E6 differ only in the interconnect and the
  GPU's speed.
- *Telemetry.* GPU clocks, temperature, power and throttle reasons were sampled during every run
  (`common/telemetry.py`). The RTX 4090s ran into their software power cap under sustained FP32 load
  (clocks 2,280–2,715 MHz in E0); the A100s held 1,410 MHz with no throttling throughout E6.

The whole project used about \$26 of on-demand GPU time.
