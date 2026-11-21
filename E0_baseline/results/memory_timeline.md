### E0_baseline: memory snapshot summary

| run | peak GB | persistent at peak GB | transient at peak GB | measured weights + optimizer GB | measured grads GB | unrecorded baseline GB |
|---|---|---|---|---|---|---|
| snapshot_410m | 9.56 | 4.88 | 4.68 | 4.86 | — | 0.00105 |

### E0_baseline: largest live allocations at the memory peak


**snapshot_410m**

| MB | persistent | allocated at |
|---|---|---|
| 412 | False | loss_utils.py:36 fixed_cross_entropy |
| 412 | False | torch::unwind::unwind() |
| 412 | False | torch::unwind::unwind() |
| 206 | True | model.py:162 materialize |
| 206 | True | model.py:162 materialize |
| 206 | True | train.py:171 run |
| 206 | True | train.py:171 run |
| 206 | True | train.py:171 run |
| 206 | True | train.py:171 run |
| 33.6 | False | modeling_gpt_neox.py:46 forward |
| 33.6 | False | activations.py:85 forward |
| 33.6 | False | modeling_gpt_neox.py:46 forward |

