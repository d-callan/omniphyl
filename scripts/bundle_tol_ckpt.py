#!/usr/bin/env python3
"""Bundle Stage-1 + Refiner checkpoints into one hardware-portable
omniphyl_tol_v1_bundled.pt (plan sec 4.5 step 3C).

Sanitization so `omniphyl annotate`/`profile` load on any downstream
host (x86_64, aarch64, CUDA, ROCm, MPS, CPU):
  - DDP "module." prefixes and torch.compile "_orig_mod." infixes are
    stripped from every state-dict key (recursively, at any depth).
  - every tensor is detached to CPU, contiguous, float32 (integer
    dtypes are preserved -- embeddings/index tensors stay int).
  - non-tensor metadata is reduced to JSON-safe primitives (Path ->
    str, set -> sorted list, unknown objects -> str()) so the file
    never needs a custom unpickler class at load time.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch


def clean_key(k):
    """Strip DDP/compile wrappers from a state-dict key."""
    while True:
        new = k
        if new.startswith("module."):
            new = new[len("module."):]
        new = new.replace("_orig_mod.", "")
        if new == k:
            return k
        k = new


def sanitize(obj):
    """Recursively make a checkpoint JSON/pickle-portable."""
    if isinstance(obj, torch.Tensor):
        t = obj.detach().cpu().contiguous()
        return t.float() if t.is_floating_point() else t
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            nk = clean_key(k) if isinstance(k, str) else k
            out[nk] = sanitize(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(sanitize(v) for v in obj
                      if isinstance(v, (str, int, float)))
    if isinstance(obj, Path):
        return str(obj)
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, bytes):
        return obj
    return str(obj)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage1", required=True, type=Path)
    ap.add_argument("--refiner", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--metadata-json", type=Path, default=None,
                    help="also write a JSON metadata sidecar "
                         "(tensors dropped, paths as strings)")
    args = ap.parse_args()

    stage1 = torch.load(args.stage1, map_location="cpu",
                        weights_only=False)
    refiner = torch.load(args.refiner, map_location="cpu",
                         weights_only=False)
    bundle = {
        "bundle_format": "omniphyl_tol_v1",
        "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "stage1_source": str(args.stage1),
        "refiner_source": str(args.refiner),
        "stage1": sanitize(stage1),
        "refiner": sanitize(refiner),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, args.out)

    n_s1 = sum(1 for _ in _tensors(bundle["stage1"]))
    n_rf = sum(1 for _ in _tensors(bundle["refiner"]))
    mb = args.out.stat().st_size / 1e6
    print(f"bundled: stage1 {n_s1} tensors + refiner {n_rf} tensors "
          f"-> {args.out} ({mb:.1f} MB)")

    if args.metadata_json:
        def no_tensor(o):
            if isinstance(o, torch.Tensor):
                return f"<tensor {tuple(o.shape)} {o.dtype}>"
            if isinstance(o, dict):
                return {k: no_tensor(v) for k, v in o.items()}
            if isinstance(o, list):
                return [no_tensor(v) for v in o]
            return o
        args.metadata_json.write_text(json.dumps(
            {k: no_tensor(v) for k, v in bundle.items()
             if k not in ("stage1", "refiner")} |
            {"stage1": {k: no_tensor(v) for k, v
                        in bundle["stage1"].items()
                        if isinstance(v, dict) is False
                        or k not in ("state_dict", "model_state")},
             "refiner_keys": list(bundle["refiner"])},
            indent=2, default=str) + "\n")
        print(f"metadata -> {args.metadata_json}")
    return 0


def _tensors(obj):
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _tensors(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _tensors(v)


if __name__ == "__main__":
    sys.exit(main())
