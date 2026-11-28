// HPC Capstone Project report.
// Structure follows "HPC Capstone Project – Submission & Evaluation Guidelines", §3
// (Objective, Baseline, Hardware, Approaches, Performance Analysis, Results, Conclusion).
//
// Build (from anywhere):   bash report/build.sh          -> report/main.pdf (draft, shows #todo boxes)
//                          bash report/build.sh final    -> fails if any #todo is left
//                          bash report/build.sh watch    -> rebuilds on every save

#import "template.typ": *

#show: report.with(
  title: [Memory-Efficient Training \ of Large Neural Networks],
  short-title: [Memory-Efficient Training of Large Neural Networks],
  subtitle: [How large a model fits on a fixed GPU memory budget, and what it costs in throughput],
  course: [HPC Capstone Project · Option 6],
  institution: [IIT Bombay · ePGD],
  authors: (
    (name: "Vivek Kumar", id: "EO ID x2vik929"),
  ),
  date: [December 2026],
  abstract: [
    Training a model needs far more memory than its weights: with FP32 weights and AdamW, sixteen bytes per
    parameter before any activation. This project asks how large a model can be trained on a fixed budget of
    24 GB per GPU, and what each memory technique costs in throughput. Mixed precision, activation
    checkpointing, gradient accumulation, fused and 8-bit optimizers, ZeRO/FSDP sharding and CPU offload were
    applied to the Pythia models on rented RTX 4090 and A100 GPUs. Every configuration's peak memory was
    predicted from first principles before it ran, then measured, and the gaps were explained with profiles.
    The largest trainable model grew from 1B parameters (FP32 baseline) to 2.8B on one GPU, 6.9B on four GPUs
    without offload, and 12B with offload, and the memory model predicted almost every boundary in advance. On one GPU the
    limit was the optimizer step, not the activations. Across GPUs the interconnect decided everything: the
    same sharded training ran slower on four PCIe RTX 4090s than on one, and at 83–95% strong-scaling
    efficiency on four NVLink A100s, both predicted by an α-β communication model.
  ],
)

// Front matter: contents, figures, tables (roman page numbers).
#outline(title: [Contents], depth: 2, indent: auto)
#pagebreak()
#[
  // Figure and table entries in regular body text (the bold style is for chapters in Contents).
  #show outline.entry: set text(font: serif, weight: "regular", size: 10pt)
  #show outline.entry: set block(above: 0.75em)
  #outline(title: [List of Figures], target: figure.where(kind: image))
  #v(1cm)
  #outline(title: [List of Tables], target: figure.where(kind: table))
]

// Main matter: arabic page numbers from 1.
#set page(numbering: "1")
#counter(page).update(1)

#include "sections/1-objective.typ"
#include "sections/2-baseline.typ"
#include "sections/3-hardware.typ"
#include "sections/4-approaches.typ"
#include "sections/5-performance.typ"
#include "sections/6-results.typ"
#include "sections/7-conclusion.typ"

#bibliography("refs.bib", title: [References], style: "ieee")

#show: appendix
#include "sections/appendix.typ"
