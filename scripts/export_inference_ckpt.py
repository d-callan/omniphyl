#!/usr/bin/env python3
"""Export an inference-only bundle from a training checkpoint bundle.

The v2 bundled checkpoint carries Adam optimizer + scheduler state for
the 106.5M-param stage-1 model, inflating it to 1.3 GB. Inference needs
only the two model state dicts plus metadata. This script strips
training state and optionally casts weights to fp16, producing an
artifact suitable for distribution as a release asset.

Usage:
    python scripts/export_inference_ckpt.py \\
        /path/omniphyl_tol_v2_bundled.pt /path/out_inference.pt [--fp16]
"""
import argparse
import sys

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--fp16", action="store_true",
                    help="cast float32 weights to float16 (halves size; "
                         "inference code must upcast or run fp16)")
    args = ap.parse_args()

    ckpt = torch.load(args.src, map_location="cpu", weights_only=False)
    if "stage1" not in ckpt or "refiner" not in ckpt:
        sys.exit("not a bundled checkpoint (missing stage1/refiner keys)")

    def clean(sd):
        out = {}
        for k, v in sd.items():
            if hasattr(v, "numel") and v.is_floating_point():
                out[k] = v.half() if args.fp16 else v.clone()
            else:
                out[k] = v
        return out

    stage1 = {k: v for k, v in ckpt["stage1"].items()
              if k not in ("optimizer", "scheduler")}
    stage1["model"] = clean(stage1["model"])
    refiner = dict(ckpt["refiner"])
    refiner["model"] = clean(refiner["model"])

    out = {"bundle_format": ckpt.get("bundle_format"),
           "created": ckpt.get("created"),
           "stage1_source": ckpt.get("stage1_source"),
           "refiner_source": ckpt.get("refiner_source"),
           "inference_export": True,
           "fp16": args.fp16,
           "stage1": stage1,
           "refiner": refiner}
    torch.save(out, args.dst)
    import os
    print(f"wrote {args.dst}: {os.path.getsize(args.dst)/1e6:.0f} MB"
          f" (fp16={args.fp16})")


if __name__ == "__main__":
    main()
