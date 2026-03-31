from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from monai.utils import set_determinism

from brats_nca.config import dump_config, load_config
from brats_nca.data import create_dataloaders
from brats_nca.engine import Trainer
from brats_nca.model import BraTSNCA3D
from brats_nca.utils import configure_runtime, count_trainable_parameters, ensure_dir, seed_everything


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--resume", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    output_dir = ensure_dir(cfg["project"]["output_dir"])
    dump_config(cfg, output_dir / "resolved_config.yaml")

    seed = int(cfg["project"].get("seed", 42))
    seed_everything(seed)
    set_determinism(seed=seed)
    device = configure_runtime(cfg)

    train_loader, val_loader, train_list, val_list = create_dataloaders(cfg)
    print(f"Device: {device}")
    print(f"Train subjects: {len(train_list)} | Val subjects: {len(val_list)}")

    model = BraTSNCA3D(
        in_channels=len(cfg["data"]["modalities"]),
        num_classes=int(cfg["data"]["num_classes"]),
        hidden_channels=int(cfg["model"]["hidden_channels"]),
        hidden_dim=int(cfg["model"]["hidden_dim"]),
        fire_rate=float(cfg["model"]["fire_rate"]),
        use_checkpoint=bool(cfg["model"].get("use_checkpoint", False)),
    ).to(device)
    print(f"Trainable parameters: {count_trainable_parameters(model):,}")

    trainer = Trainer(model=model, cfg=cfg, device=device, output_dir=output_dir)
    start_epoch = 1
    if args.resume:
        start_epoch = trainer.load_checkpoint(args.resume) + 1
        print(f"Resumed from {args.resume}; starting at epoch {start_epoch}")

    trainer.fit(train_loader, val_loader, start_epoch=start_epoch)

    if trainer.history["train_loss"]:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(trainer.history["train_loss"], linewidth=2)
        axes[0].set_title("Training Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].grid(alpha=0.3)

        axes[1].plot(trainer.history["val_mean_region_dice"], linewidth=2)
        axes[1].set_title("Validation Mean Region Dice")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Dice")
        axes[1].set_ylim(0, 1)
        axes[1].grid(alpha=0.3)

        fig.tight_layout()
        fig.savefig(output_dir / "training_curves.png", dpi=150)
        print(f"Saved curves to {output_dir / 'training_curves.png'}")


if __name__ == "__main__":
    main()
