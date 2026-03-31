from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from tqdm import tqdm

from .metrics import brats_region_dice, class_dice


class Trainer:
    def __init__(self, model: torch.nn.Module, cfg: dict, device: torch.device, output_dir: str | Path):
        self.model = model
        self.cfg = cfg
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.criterion = DiceCELoss(
            to_onehot_y=True,
            softmax=True,
            include_background=False,
            batch=True,
        )
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(cfg["train"]["lr"]),
            weight_decay=float(cfg["train"]["weight_decay"]),
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=int(cfg["train"]["epochs"]),
            eta_min=1e-6,
        )

        amp_dtype_name = str(cfg["train"].get("amp_dtype", "float16")).lower()
        self.amp_enabled = bool(cfg["train"].get("amp", False)) and self.device.type == "cuda"
        self.amp_dtype = torch.bfloat16 if amp_dtype_name == "bfloat16" else torch.float16
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.amp_enabled and self.amp_dtype == torch.float16)
        self.grad_accum_steps = int(cfg["train"].get("grad_accum_steps", 1))
        self.best_score = -1.0
        self.history = {"train_loss": [], "val_mean_region_dice": []}

    def rand_steps(self) -> int:
        lo = int(self.cfg["model"]["nca_steps_train_min"])
        hi = int(self.cfg["model"]["nca_steps_train_max"])
        return int(torch.randint(lo, hi + 1, (1,)).item())

    def save_checkpoint(self, path: str | Path, epoch: int) -> None:
        ckpt = {
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "scaler_state": self.scaler.state_dict(),
            "best_score": self.best_score,
            "history": self.history,
            "config": self.cfg,
        }
        torch.save(ckpt, path)

    def load_checkpoint(self, path: str | Path) -> int:
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.scheduler.load_state_dict(ckpt["scheduler_state"])
        if "scaler_state" in ckpt:
            self.scaler.load_state_dict(ckpt["scaler_state"])
        self.best_score = float(ckpt.get("best_score", -1.0))
        self.history = ckpt.get("history", self.history)
        return int(ckpt.get("epoch", 0))

    def train_epoch(self, loader, epoch: int) -> float:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        running = 0.0
        pbar = tqdm(enumerate(loader, start=1), total=len(loader), desc=f"Train {epoch:03d}", leave=False)
        for step_idx, batch in pbar:
            images = batch["image"].to(self.device, non_blocking=True)
            labels = batch["label"].long().squeeze(1).to(self.device, non_blocking=True)
            steps = self.rand_steps()
            with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
                logits = self.model(images, steps=steps, training=True)
                loss = self.criterion(logits, labels.unsqueeze(1)) / self.grad_accum_steps

            self.scaler.scale(loss).backward()

            if step_idx % self.grad_accum_steps == 0 or step_idx == len(loader):
                if self.cfg["train"].get("grad_clip") is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.cfg["train"]["grad_clip"]))
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

            running += float(loss.item() * self.grad_accum_steps)
            pbar.set_postfix(loss=f"{running / step_idx:.4f}", steps=steps)
        return running / max(len(loader), 1)

    @torch.no_grad()
    def validate(self, loader) -> tuple[float, dict]:
        self.model.eval()
        class_scores = []
        region_scores = []
        for batch in tqdm(loader, desc="Validate", leave=False):
            images = batch["image"].to(self.device, non_blocking=True)
            labels = batch["label"].long().squeeze(1).cpu().numpy()[0]
            logits = sliding_window_inference(
                inputs=images,
                roi_size=tuple(self.cfg["data"]["patch_size"]),
                sw_batch_size=int(self.cfg["inference"].get("sw_batch_size", 1)),
                predictor=lambda x: self.model(x, steps=int(self.cfg["model"]["nca_steps_eval"]), training=False),
                overlap=float(self.cfg["inference"].get("overlap", 0.25)),
            )
            pred = torch.argmax(logits, dim=1).cpu().numpy()[0]
            class_scores.append(class_dice(pred, labels))
            region_scores.append(brats_region_dice(pred, labels))

        mean_class = {k: float(np.mean([d[k] for d in class_scores])) for k in class_scores[0].keys()} if class_scores else {}
        mean_region = {k: float(np.mean([d[k] for d in region_scores])) for k in region_scores[0].keys()} if region_scores else {}
        mean_region_dice = float(np.mean(list(mean_region.values()))) if mean_region else 0.0
        return mean_region_dice, {"class": mean_class, "region": mean_region}

    def fit(self, train_loader, val_loader, start_epoch: int = 1) -> None:
        max_epochs = int(self.cfg["train"]["epochs"])
        for epoch in range(start_epoch, max_epochs + 1):
            train_loss = self.train_epoch(train_loader, epoch)
            val_score, metrics = self.validate(val_loader)
            self.scheduler.step()

            self.history["train_loss"].append(train_loss)
            self.history["val_mean_region_dice"].append(val_score)

            cls = metrics["class"]
            reg = metrics["region"]
            print(
                f"Epoch {epoch:03d}/{max_epochs} | "
                f"loss={train_loss:.4f} | "
                f"mean_region_dice={val_score:.4f} | "
                f"class[NCR={cls.get('NCR', 0.0):.3f}, ED={cls.get('ED', 0.0):.3f}, ET={cls.get('ET', 0.0):.3f}] | "
                f"region[WT={reg.get('WT', 0.0):.3f}, TC={reg.get('TC', 0.0):.3f}, ET={reg.get('ET', 0.0):.3f}]"
            )

            self.save_checkpoint(self.output_dir / "last_checkpoint.pth", epoch)
            if val_score > self.best_score:
                self.best_score = val_score
                self.save_checkpoint(self.output_dir / "best_model.pth", epoch)
                print(f"  saved new best checkpoint: {self.output_dir / 'best_model.pth'}")
