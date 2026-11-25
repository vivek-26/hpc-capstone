"""Fast GPU check of bitsandbytes' 8-bit AdamW before a sweep relies on it (E4 run.sh).

    python scripts/check_bnb.py

bitsandbytes is the one dependency E0-E3 never ran on a GPU. A broken install (no CUDA binary
for this torch / CUDA, wrong GPU arch) would otherwise surface as a failed run in the middle of
a sweep. This takes a few seconds: three steps of AdamW8bit on FP32 and BF16 parameters (the
two precisions E4 uses with it), checks that the moments really are 8-bit and that the update
tracks PyTorch's AdamW. Exit code 0 = OK, 1 = do not run the 8-bit configurations.
"""

from __future__ import annotations

import sys

import torch


def main() -> int:
    if not torch.cuda.is_available():
        print("[check_bnb] no CUDA device: skipped")
        return 0
    try:
        import bitsandbytes as bnb
    except Exception as err:  # noqa: BLE001
        print(f"[check_bnb] FAIL: cannot import bitsandbytes: {err}")
        return 1
    print(f"[check_bnb] bitsandbytes {bnb.__version__}, torch {torch.__version__}, "
          f"{torch.cuda.get_device_name()}")
    ok = True
    for dtype in (torch.float32, torch.bfloat16):
        torch.manual_seed(0)
        w0 = torch.randn(1024, 4096, device="cuda") * 0.02
        grads = [torch.randn_like(w0) * 1e-3 for _ in range(3)]
        updated = {}
        for name in ("adamw", "adamw8bit"):
            p = torch.nn.Parameter(w0.clone().to(dtype))
            opt = (bnb.optim.AdamW8bit if name == "adamw8bit" else torch.optim.AdamW)(
                [p], lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
            for g in grads:
                p.grad = g.to(dtype)
                opt.step()
            torch.cuda.synchronize()
            updated[name] = (p.detach().float() - w0.to(dtype).float())
            if name == "adamw8bit":
                st = opt.state[p]
                dtypes = {k: v.dtype for k, v in st.items() if isinstance(v, torch.Tensor) and v.numel() == p.numel()}
                if not dtypes or any(d != torch.uint8 for d in dtypes.values()):
                    print(f"[check_bnb] FAIL {dtype}: moments are not 8-bit: {dtypes}")
                    ok = False
        ref, q = updated["adamw"], updated["adamw8bit"]
        rel = float((q - ref).norm() / ref.norm())
        changed = float(q.abs().max()) > 0
        print(f"[check_bnb] {str(dtype):15s} update vs AdamW: relative difference {rel:.3f}, params changed: {changed}")
        if not changed or not rel < 0.25 or not torch.isfinite(q).all():
            print(f"[check_bnb] FAIL {dtype}: 8-bit update does not track AdamW")
            ok = False
    print("[check_bnb] OK" if ok else "[check_bnb] FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
