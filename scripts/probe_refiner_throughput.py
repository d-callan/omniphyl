#!/usr/bin/env python
"""GPU throughput probe for refiner architecture candidates
(tol-v3-architecture-and-throughput-review.md, step 3).

Measures the full training step (forward + vectorized refiner_loss +
backward + clip + optimizer) on SYNTHETIC inputs at production chunk
geometry, per architecture config x batch size. Synthetic data is
deliberate: the probe isolates GPU compute throughput, which is what
the B19 fix and the h=96/128/192 screen decision hinge on. Annotation
density is fixed (documented below) and comparable to CDS-dense
B1-stratified training chunks -- the loss-term workload is realistic,
but real data loading/DDP overhead is NOT measured here (that is what
the gh-dev 1-epoch smoke or the first real epoch quantifies).

Usage:
  python scripts/probe_refiner_throughput.py [--steps 40] [--out json]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from omniphyl.refiner import OmniPhylRefiner  # noqa: E402
import train_refiner as tr  # noqa: E402

# the three candidates from the review doc: (tag, hidden, dilations,
# tfm_layers, tfm_pos_enc) -- v2 as-deployed, the mid compromise, and
# v3 as configured for the screen
CONFIGS = [
    ("v2_h96", 96, (1, 2, 4, 8, 16, 32, 64, 128), 2, False),
    ("mid_h128", 128, (1, 2, 4, 8, 16, 32, 64, 128, 256), 2, True),
    ("v3_h192", 192, (1, 2, 4, 8, 16, 32, 64, 128, 256), 4, True),
]


def synth_batch(B, L, device, rng):
    """One CDS-dense synthetic batch: ~10 labelled sites per channel,
    ~20 intron pairs and ~20 competing-start sets per item -- the
    upper end of what B1 CDS-stratified sampling produces, so the
    measured loss cost is conservative (real batches average lower)."""
    x = torch.randn(B, 22, L, device=device)
    cond = torch.zeros(B, 21, device=device)
    y_state = torch.randint(0, 7, (B, L), device=device)
    y_phase = torch.randint(0, 6, (B, L), device=device)
    y_site = torch.zeros(B, 8, L, device=device)
    pairs, compete = [], []
    for b in range(B):
        for ch in range(8):
            pos = rng.choice(L - 20, size=10, replace=False) + 10
            y_site[b, ch, torch.as_tensor(pos, device=device)] = 1.0
        pairs.append([(int(d), int(d + 200), True)
                      for d in rng.choice(L - 300, size=20,
                                          replace=False)])
        compete.append([(int(s), [int(s), int(s + 30), int(s + 60),
                                  int(s + 90)], True)
                        for s in rng.choice(L - 150, size=20,
                                            replace=False)])
    return x, cond, y_state, y_site, y_phase, pairs, compete


def probe_config(tag, hidden, dilations, tfm_layers, pos_enc,
                 bs, L, steps, warmup, device):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = OmniPhylRefiner(hidden=hidden, dilations=dilations,
                            rnn_pool=8, tfm_pool=64,
                            tfm_layers=tfm_layers, nhead=max(4, hidden // 32),
                            n_phase=6, tfm_pos_enc=pos_enc).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    rng = np.random.default_rng(0)
    model.train()
    times = []
    for i in range(warmup + steps):
        x, cond, ys, yt, yph, pairs, compete = synth_batch(
            bs, L, device, rng)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            sl, tl, pl = model(x, cond)
            loss = tr.refiner_loss(sl, tl, pl, ys, yt, yph,
                                   pairs=pairs, compete=compete)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if i >= warmup:
            times.append(dt)
    vram_gb = torch.cuda.max_memory_allocated() / 2**30
    mean_ms = 1e3 * float(np.mean(times))
    p10_ms = 1e3 * float(np.percentile(times, 10))
    chunks_s = bs / float(np.mean(times))
    return {
        "config": tag, "batch_size": bs, "params_m": round(nparams / 1e6, 2),
        "step_ms_mean": round(mean_ms, 1), "step_ms_p10": round(p10_ms, 1),
        "chunks_per_s": round(chunks_s, 2),
        "mbases_per_s": round(chunks_s * L / 1e6, 1),
        "peak_vram_gb": round(vram_gb, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=40,
                    help="timed steps per (config, batch size)")
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=32768)
    ap.add_argument("--batch-sizes", type=int, nargs="+",
                    default=[16, 32])
    ap.add_argument("--train-chunks", type=int, default=46134,
                    help="per-epoch train chunks of the ToL panel "
                         "(for the printed epoch-time extrapolation)")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("FATAL: probe requires a CUDA GPU")
    dev = "cuda"
    gpu = torch.cuda.get_device_name(0)
    print(f"# gpu: {gpu}; synthetic CDS-dense batches, bf16, "
          f"L={args.chunk}", flush=True)
    rows = []
    for tag, h, dil, tl_, pe in CONFIGS:
        for bs in args.batch_sizes:
            try:
                r = probe_config(tag, h, dil, tl_, pe, bs, args.chunk,
                                 args.steps, args.warmup, dev)
            except torch.cuda.OutOfMemoryError:
                r = {"config": tag, "batch_size": bs, "error": "OOM"}
            rows.append(r)
            if "error" in r:
                print(f"{tag} bs{bs}: OOM", flush=True)
                continue
            # epoch-time extrapolation: the ToL panel's train chunks
            # spread over `world` GPUs; epochs are world-invariant in
            # wall time only if compute-bound
            for world in (1, 2):
                ep_h = (args.train_chunks / world
                        / r["chunks_per_s"] / 3600)
                r[f"epoch_h_world{world}"] = round(ep_h, 2)
            print(f"{tag} bs{bs}: {r['step_ms_mean']} ms/step "
                  f"({r['chunks_per_s']} chunks/s, "
                  f"{r['peak_vram_gb']} GB) -> "
                  f"epoch ~{r['epoch_h_world2']} h on 2 GPUs / "
                  f"~{r['epoch_h_world1']} h on 1", flush=True)
    out = {"gpu": gpu, "chunk": args.chunk, "rows": rows}
    print("PROBE_JSON " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
