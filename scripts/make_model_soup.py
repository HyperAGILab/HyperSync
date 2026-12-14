"""Create Weight-Space Model Soup from complementary HyperSync-420M v2 checkpoints
(e.g., Stage B Ep 1 best_jamendo.pt + Stage B Ep 3 best.pt) in FP32 and save BF16 compact checkpoint.
Never modifies original checkpoints!
"""
from __future__ import annotations

import argparse
import pathlib
import torch


def make_soup(ckpt_a: pathlib.Path, ckpt_b: pathlib.Path, out_path: pathlib.Path, alpha_b: float = 0.5):
    ca = torch.load(ckpt_a, map_location="cpu", weights_only=False)
    cb = torch.load(ckpt_b, map_location="cpu", weights_only=False)
    sda, sdb = ca["model"], cb["model"]
    out_sd = {}
    w_a = 1.0 - float(alpha_b)
    w_b = float(alpha_b)
    for k, va in sda.items():
        if k in sdb and va.shape == sdb[k].shape and va.is_floating_point():
            merged = (w_a * va.float() + w_b * sdb[k].float()).to(va.dtype)
            out_sd[k] = merged
        else:
            out_sd[k] = va
    out_obj = {
        "soup_sources": [str(ckpt_a.name), str(ckpt_b.name)],
        "alpha_b": alpha_b,
        "model": out_sd,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_obj, out_path)
    print(f"Saved Model Soup ({w_a:.2f}*{ckpt_a.name} + {w_b:.2f}*{ckpt_b.name}) -> {out_path} ({out_path.stat().st_size/1e6:.1f} MB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", default="checkpoints/v2_final/best_jamendo.pt")
    parser.add_argument("--b", default="checkpoints/v2_final/best.pt")
    parser.add_argument("--out", default="checkpoints/v2_final/soup_v21.pt")
    parser.add_argument("--alpha", type=float, default=0.5)
    args = parser.parse_args()
    make_soup(pathlib.Path(args.a), pathlib.Path(args.b), pathlib.Path(args.out), alpha_b=args.alpha)


if __name__ == "__main__":
    main()
