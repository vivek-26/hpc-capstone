#import "../template.typ": *

= Project Objective <sec:objective>

== Problem statement <sec:problem>

Training a neural network needs far more memory than the model's weights. With FP32 weights and the
AdamW optimizer, every parameter carries four bytes of weight, four of gradient and eight of optimizer
state (the two Adam moments): sixteen bytes per parameter before a single activation is stored. The
course puts it bluntly: a 7B-parameter model needs about 112 GB of training state, so an 80 GB GPU
"cannot hold it. Not slow: impossible" @course-week2.

The same arithmetic applies at the scale a student can rent. On one 24 GB RTX 4090, Pythia-1B
(1.01 B parameters) needs 16.2 GB of model state and Pythia-1.4B needs 22.6 GB, which leaves no room for
activations. Of the three ways a single machine runs out (compute, memory and I/O
@course-week2), this project is about the second: *how large a model can be trained on a fixed GPU
memory budget, and how much throughput is given up to get there?*

== Objectives <sec:objectives>

The project brief (Option 6) asks to investigate mixed precision, gradient checkpointing, gradient
accumulation and FSDP/ZeRO to reduce memory requirements and enable larger-model training. The project
turned this into four measurable objectives:

+ *Memory saved* by each technique, predicted from first principles before the run and then measured.
+ *Throughput cost* of each technique, as tokens per second, model FLOPs utilisation (MFU) and memory
  saved per percent of throughput lost.
+ *The largest trainable model*: on one 24 GB GPU, and on four GPUs with 24 GB each.
+ *Scaling of the sharded configurations*: strong and weak scaling over PCIe (RTX 4090) and over NVLink
  (A100), explained with a communication model.

== Approach <sec:approach-summary>

The course's performance-analysis loop is *model → measure → locate → fix one thing*
@course-week5. The project applies it to memory as well as to time:

- *Model.* An analytical memory model (`common/memory_model.py`) predicts the peak memory of every
  configuration from its parameter count, precision, optimizer, checkpointing policy, micro-batch,
  accumulation and sharding mode. A step-time model and an α-β communication model predict
  throughput. Each experiment's predictions were written in its README (§2, headed "written before
  running") before the GPU session, so the model was not fitted to the results afterwards.
- *Measure.* Short steady-state runs on rented GPUs, one fresh process per configuration, with peak
  memory recorded overall and per training phase (@sec:methodology).
- *Locate.* Where the measurement departs from the prediction, profiles (PyTorch profiler, Nsight
  Systems), CUDA memory snapshots and GPU telemetry show why.
- *Fix one thing.* Each experiment changes one variable against a measured reference. When the model
  was wrong, it was corrected and then tested on the next experiment's unseen configurations.

Eight experiments follow this loop: a baseline (E0), one technique at a time (E1–E3), combinations on
one GPU (E4), sharding across GPUs (E5), the same sharding over a faster interconnect (E6), and the
largest model that trains with everything combined (E7).

== Scope <sec:scope>

Every question here concerns memory and time per training step, and both reach a steady state within a
few steps. No model is trained to convergence: numerical effects of each technique are checked
separately against a measured noise floor (@sec:correctness), including runs of 500–1,000 steps for the
precision modes where drift can appear late. Tensor, pipeline and sequence parallelism are out of scope;
all multi-GPU work is data-parallel (DDP, ZeRO, FSDP), which is what the brief names.

== Organisation of this report <sec:organisation>

@sec:baseline describes the starting configuration and its measured performance.
@sec:hardware documents the hardware and how differences between machines were controlled.
@sec:approaches explains each technique and what was predicted for it. @sec:performance presents
the analysis methodology and the performance before and after each change. @sec:results summarises the
improvements, the key findings and the challenges met, and @sec:conclusion concludes.
