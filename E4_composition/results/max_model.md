### E4: largest trainable model per combination (gb1 = no accumulation, gb24 = accumulation to 24)

| set | combination | largest model that ran | peak GB | pred GB | first model that OOMed | its pred GB |
|---|---|---|---|---|---|---|
| gb1 | FP32 | pythia-1b | 20.3 | 20.2 | pythia-1.4b | 28.3 |
| gb1 | AMP | pythia-1b | 20.3 | 20.2 | pythia-1.4b | 28.3 |
| gb1 | AMP+ckpt | pythia-1b | 20.3 | 20.2 | pythia-1.4b | 28.3 |
| gb1 | pure+ckpt | pythia-1.4b | 14.2 | 14.1 | pythia-2.8b | 27.8 |
| gb1 | AMP+fused | pythia-1b | 17.8 | 17.7 | pythia-1.4b | 24.5 |
| gb1 | AMP+ckpt+fused | pythia-1.4b | 22.7 | 22.6 | pythia-2.8b | 44.4 |
| gb1 | master+ckpt+fused | pythia-1b | 18.4 | 18.2 | pythia-1.4b | 25.5 |
| gb1 | pure+fused | pythia-2.8b | 24 | 24 | pythia-6.9b | 54.9 |
| gb1 | pure+ckpt+fused | pythia-2.8b | 22.2 | 22.2 | pythia-6.9b | 54.9 |
| gb1 | AMP+ckpt+8bit | pythia-1.4b | 14.2 | 14.2 | pythia-2.8b | 27.8 |
| gb1 | pure+8bit | pythia-2.8b | 18.5 | 18.5 | pythia-6.9b | 41.4 |
| gb1 | pure+ckpt+8bit | pythia-2.8b | 16.8 | 16.7 | pythia-6.9b | 41.4 |
| gb24 | FP32 | pythia-1b | 22 | 22 | — | — |
| gb24 | AMP | pythia-1b | 21.8 | 21.7 | — | — |
| gb24 | AMP+ckpt | pythia-1b | 20.3 | 20.2 | — | — |
| gb24 | AMP+fused | pythia-1b | 21.8 | 21.7 | — | — |
| gb24 | AMP+ckpt+fused | pythia-1b | 19.4 | 19.4 | pythia-1.4b | 26.7 |
| gb24 | pure+fused | pythia-1.4b | 16.2 | 16.2 | — | — |
| gb24 | pure+ckpt+fused | pythia-2.8b | 23.8 | 23.8 | — | — |
| gb24 | AMP+ckpt+8bit | pythia-1.4b | 18.3 | 18.3 | — | — |
| gb24 | pure+8bit | pythia-2.8b | 24.1 | 24.1 | — | — |
| gb24 | pure+ckpt+8bit | pythia-2.8b | 18.4 | 18.3 | — | — |
