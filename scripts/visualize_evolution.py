from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from brats_nca.config import load_config
from brats_nca.data import build_infer_transforms
from brats_nca.model import BraTSNCA3D
from brats_nca.utils import configure_runtime, ensure_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--t1", type=str, required=True)
    p.add_argument("--t1ce", type=str, required=True)
    p.add_argument("--t2", type=str, required=True)
    p.add_argument("--flair", type=str, required=True)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--axial-slice", type=int, default=None)
    p.add_argument("--output-dir", type=str, default="outputs")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    device = configure_runtime(cfg)
    out_dir = ensure_dir(args.output_dir)

    ckpt = torch.load(args.checkpoint, map_location=device)
    saved_cfg = ckpt.get("config", cfg)
    model = BraTSNCA3D(
        in_channels=len(saved_cfg["data"]["modalities"]),
        num_classes=int(saved_cfg["data"]["num_classes"]),
        hidden_channels=int(saved_cfg["model"]["hidden_channels"]),
        hidden_dim=int(saved_cfg["model"]["hidden_dim"]),
        fire_rate=float(saved_cfg["model"]["fire_rate"]),
        use_checkpoint=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    transform = build_infer_transforms(cfg["data"]["modalities"])
    sample = {
        "t1": args.t1,
        "t1ce": args.t1ce,
        "t2": args.t2,
        "flair": args.flair,
    }
    data = transform(sample)
    image = data["image"].unsqueeze(0).to(device)

    with torch.no_grad():
        state = model.encoder(image)
        depth = state.shape[2]
        axial = args.axial_slice if args.axial_slice is not None else depth // 2
        cols = min(args.steps, 4)
        rows = (args.steps + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
        axes = axes.flatten() if hasattr(axes, "flatten") else [axes]
        for step in range(args.steps):
            logits = model.decoder(state)
            pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()
            axes[step].imshow(pred[axial], cmap="tab10", vmin=0, vmax=3)
            axes[step].set_title(f"Step {step}")
            axes[step].axis("off")
            state = model.nca_step(state, training=False)
        for idx in range(args.steps, len(axes)):
            axes[idx].axis("off")
        fig.tight_layout()
        out_path = out_dir / "nca_evolution.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"Saved evolution plot to {out_path}")


if __name__ == "__main__":
    main()
