from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai.inferers import sliding_window_inference
from tqdm import tqdm

from brats_nca.config import load_config
from brats_nca.data import build_infer_transforms, get_brats_datalists
from brats_nca.model import BraTSNCA3D
from brats_nca.utils import configure_runtime


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True, help="Path to config file")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    p.add_argument("--data_dir", type=str, required=True, help="Path to BraTS dataset root directory containing subject folders")
    p.add_argument("--output_dir", type=str, default=r"C:\Users\sakra\Documents\Repositories\outputs\NCA_v1", help="Directory to save output masks")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    device = configure_runtime(cfg)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all subjects using the existing dataset logic
    print(f"Scanning {args.data_dir} for BraTS subjects...")
    try:
        subjects, _ = get_brats_datalists(args.data_dir, val_split=0.0)
    except Exception as e:
        print(f"Error reading dataset: {e}")
        return

    if not subjects:
        print("No valid subjects found!")
        return
        
    print(f"Found {len(subjects)} subjects. Loading model...")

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

    for subj in tqdm(subjects, desc="Inferencing"):
        sid = subj.get("subject_id", "unknown_subject")
        
        # Prepare data dictionary matching infer transforms
        sample = {
            "t1": subj["t1"],
            "t1ce": subj["t1ce"],
            "t2": subj["t2"],
            "flair": subj["flair"],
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
            # Logits shape: [1, num_classes, D, H, W]
            pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

        # Use T1 image to get affine/header mapping for output spacing
        ref = nib.load(subj["t1"])
        out_img = nib.Nifti1Image(pred, affine=ref.affine, header=ref.header)
        
        out_path = output_dir / f"{sid}_pred.nii.gz"
        nib.save(out_img, out_path)

    print(f"\nFinished! All masks saved to {output_dir}")


if __name__ == "__main__":
    main()
