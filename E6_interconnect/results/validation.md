### E6_interconnect: do short runs give the right answer? (pass = within 2%)

| long run | short run | # short runs | steps | seconds | short median s | long: first 30 steps s | long median s | long vs short % | drift (last vs first 100) % | short peak GB | long peak GB | clock first 30 s MHz | clock last 30 s MHz | clock change % | max °C | throttle reasons | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| validate_fsdp_full_p2 | strong_fsdp_full_p2 | 3 | 300 | 171 | 0.562 | 0.567 | 0.567 | 0.895 | -0.499 | 12 | 12 | 1.41e+03 | 1.41e+03 | 0 | 63 | — | short runs OK |
