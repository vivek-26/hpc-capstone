| experiment | configuration | largest model |
|---|---|---|
| E0 | 1 GPU · FP32 + AdamW | pythia-1b |
| E4 | 1 GPU · FP32 | pythia-1b |
| E4 | 1 GPU · AMP | pythia-1b |
| E4 | 1 GPU · AMP+ckpt | pythia-1b |
| E4 | 1 GPU · pure+ckpt | pythia-1.4b |
| E4 | 1 GPU · AMP+fused | pythia-1b |
| E4 | 1 GPU · AMP+ckpt+fused | pythia-1.4b |
| E4 | 1 GPU · master+ckpt+fused | pythia-1b |
| E4 | 1 GPU · pure+fused | pythia-2.8b |
| E4 | 1 GPU · pure+ckpt+fused | pythia-2.8b |
| E4 | 1 GPU · AMP+ckpt+8bit | pythia-1.4b |
| E4 | 1 GPU · pure+8bit | pythia-2.8b |
| E4 | 1 GPU · pure+ckpt+8bit | pythia-2.8b |
| E4 | 1 GPU · FP32 (accumulation to 24) | pythia-1b |
| E4 | 1 GPU · AMP (accumulation to 24) | pythia-1b |
| E4 | 1 GPU · AMP+ckpt (accumulation to 24) | pythia-1b |
| E4 | 1 GPU · AMP+fused (accumulation to 24) | pythia-1b |
| E4 | 1 GPU · AMP+ckpt+fused (accumulation to 24) | pythia-1b |
| E4 | 1 GPU · pure+fused (accumulation to 24) | pythia-1.4b |
| E4 | 1 GPU · pure+ckpt+fused (accumulation to 24) | pythia-2.8b |
| E4 | 1 GPU · AMP+ckpt+8bit (accumulation to 24) | pythia-1.4b |
| E4 | 1 GPU · pure+8bit (accumulation to 24) | pythia-2.8b |
| E4 | 1 GPU · pure+ckpt+8bit (accumulation to 24) | pythia-2.8b |
| E7 | 4 GPUs · DDP | pythia-1b |
| E7 | 4 GPUs · ZeRO-1 | pythia-1.4b |
| E7 | 4 GPUs · FSDP grad-op (ZeRO-2) | pythia-2.8b |
| E7 | 1 GPU · FSDP full (ZeRO-3) | pythia-1b |
| E7 | 2 GPUs · FSDP full (ZeRO-3) | pythia-1.4b |
| E7 | 4 GPUs · FSDP full (ZeRO-3) | pythia-2.8b |
| E7 | 1 GPU · FSDP full + pure BF16 | pythia-1.4b |
| E7 | 2 GPUs · FSDP full + pure BF16 | pythia-2.8b |
| E7 | 4 GPUs · FSDP full + pure BF16 | pythia-6.9b |
| E7 | 1 GPU · FSDP full + CPU offload | pythia-12b |
| E7 | 4 GPUs · FSDP full + CPU offload | pythia-12b |