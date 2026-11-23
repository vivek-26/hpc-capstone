### E2_checkpointing: do short runs give the right answer? (pass = within 2%)

| long run | short run | # short runs | steps | seconds | short median s | long: first 30 steps s | long median s | long vs short % | drift (last vs first 100) % | short peak GB | long peak GB | clock first 30 s MHz | clock last 30 s MHz | clock change % | max °C | throttle reasons | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| validate_full_mb1 | full_mb1 | 1 | 1500 | 333 | 0.221 | 0.221 | 0.221 | 0.245 | -0.0412 | 20.3 | 20.3 | 2.7e+03 | 2.7e+03 | 0 | 62 | — | short runs OK |
| validate_none_mb1 | none_mb1 | 1 | 1500 | 292 | 0.194 | 0.194 | 0.195 | 0.355 | 0.444 | 20.3 | 20.3 | 2.72e+03 | 2.7e+03 | -0.552 | 61 | sw_power_cap | short runs OK |
