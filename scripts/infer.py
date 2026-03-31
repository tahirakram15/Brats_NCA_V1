from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai.inferers import sliding_window_inference

from brats_nca.config import load_config
from brats_nca.data import build_infer_transforms
from brats_nca.model import BraTSNCA3D
from brats_nca.utils import configure_runtime


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--t1", type=str, required=True)
    p.add_argument("--t1ce", type=str, required=True)
    p.add_argument("--t2", type=str, required=True)
    p.add_argument("--flair", type=str, required=True)
    p.add_argument("--output", type=str, required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    device = configure_runtime(cfg)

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
        logits = sliding_window_inference(
            inputs=image,
            roi_size=tuple(cfg["data"]["patch_size"]),
            sw_batch_size=int(cfg["inference"].get("sw_batch_size", 1)),
            predictor=lambda x: model(x, steps=int(cfg["model"]["nca_steps_eval"]), training=False),
            overlap=float(cfg["inference"].get("overlap", 0.25)),
        )
        pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

    ref = nib.load(args.t1)
    out_img = nib.Nifti1Image(pred, affine=ref.affine, header=ref.header)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    nib.save(out_img, args.output)
    print(f"Saved prediction to {args.output}")


if __name__ == "__main__":
    main()
