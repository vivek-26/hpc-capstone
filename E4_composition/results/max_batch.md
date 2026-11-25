### E4: best throughput per combination (Pythia-1B, global batch 24)

| combination | max micro-batch | probes | peak GB | pred GB | tokens/s at mb 1 | tokens/s at max | gain % | MFU at max |
|---|---|---|---|---|---|---|---|---|
| AMP+ckpt+fused | 4 | 4:ok, 8:oom, 6:oom | 23.4 | 23.5 | 13,274 | 15,255 | 14.9 | 0.578 |
| pure+ckpt+8bit | 12 | 4:ok, 8:ok, 12:ok | 22.8 | 22.8 | 16,894 | 17,494 | 3.55 | 0.663 |
| pure+fused | 4 | 4:ok, 8:oom, 6:oom | 22.8 | 22.9 | 19,816 | 20,423 | 3.06 | 0.774 |
