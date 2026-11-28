#import "../template.typ": *

= Conclusion <sec:conclusion>

== Outcomes <sec:outcomes>

The four objectives of @sec:objectives were met:

+ *Memory saved per technique* was predicted before every run and measured. Model state matched the
  bytes-per-parameter formulas exactly (16 for FP32 and AMP, 8 for pure BF16, $4 + 12 \/ p$ for ZeRO-1, $16 \/ p$
  for FSDP), and the model predicted every out-of-memory boundary of E3 and E7 and all but one (a run
  predicted exactly at the limit) of E4.
+ *Throughput cost* was measured for every technique and explained by profiles: from a 2.02× gain (BF16 AMP) to a
  14–16% loss (full checkpointing) and a 12× loss (CPU offload at 6.9B).
+ *Largest trainable model* on 24 GB per GPU: 1B → 2.8B on one GPU → 6.9B on four GPUs without offload → 12B with
  offload.
+ *Scaling*: slower than one GPU on PCIe RTX 4090s, 0.83–0.95 strong-scaling efficiency on NVLink A100s, both
  predicted by an α-β model fitted on each pod.

== Learnings <sec:learnings>

- *Find the binding constraint, then act on it.* The limit moved from the optimizer step to model state, to
  communication and then to the host. Each technique helped only against the constraint that was binding at the
  time: checkpointing saved nothing while the optimizer step set the peak, and overlap could not help while
  communication was 20 times the compute.
- *Predict before measuring.* Writing the prediction first turned every surprise into a finding: the AdamW
  temporary, DDP's second gradient copy, the cheaper recompute and the A100's modest speed-up were all found as
  gaps between a prediction and a measurement.
- *The implementation matters as much as the textbook formula.* The largest effects that were not in the
  formulas (the foreach optimizer temporary, autocast's weight copies under checkpointing, FSDP's unsharded
  accumulated gradients, the NCCL protocol) were properties of PyTorch and NCCL, found only by measuring them.
- *Course rules of thumb need their conditions checked.* The batch-size lever, the 1.5× FSDP volume and the
  +33% recompute cost each held under conditions that this workload did not meet, and the measurements showed
  which condition failed.

== Limitations <sec:limitations>

- *One sequence length (2,048) and mostly micro-batch 1.* The roofline result of E3 does not transfer to short
  sequences, and the ladder in E7 is for micro-batch 1 without accumulation.
- *No training to convergence.* Numerical effects were checked against noise floors over 10–1,000 steps on small
  models; the drift of pure BF16 over a full training run would be larger.
- *Nsight Compute was unavailable*, so kernel efficiency comes from an analytical roofline, with byte counts as
  lower bounds on traffic.
- *Untested optimisations*: chunked cross-entropy (the logits limit the largest micro-batch after checkpointing),
  NCCL protocol tuning on the RTX 4090s, `torch.compile`, and gradient zeroing in place for DDP with accumulation.
- *Known gaps in the memory model* after E7: one FSDP block's backward working set under offload (0.9–2.5 GB) and
  host memory 20% above 16 B/param at 12B. Neither changed a result.
- *Different host machines* for the two A100 sessions; offload speed depends on the host and was measured on one.

== Future work <sec:future>

- Chunked or fused cross-entropy, to remove the logits limit and test how far checkpointing then raises the batch.
- Stochastic rounding or compensated summation for pure BF16, to keep its speed and memory without the drift.
- NCCL tuning (`NCCL_PROTO=Simple`) on the PCIe RTX 4090s, to separate hardware limits from configuration.
- Offload on a host with more memory bandwidth and threads, and a measurement of its host-memory limit
  (extrapolated at about 50B parameters on the E7 host's 1 TB).
- Tensor or pipeline parallelism once data parallelism is past its useful batch size.
