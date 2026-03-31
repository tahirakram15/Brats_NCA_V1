from __future__ import annotations

from pathlib import Path
import random
from typing import Sequence

from monai.data import CacheDataset, DataLoader
from monai.transforms import (
    CenterSpatialCropd,
    Compose,
    ConcatItemsd,
    CropForegroundd,
    DeleteItemsd,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    MapTransform,
    NormalizeIntensityd,
    RandFlipd,
    RandSpatialCropd,
    SpatialPadd,
)


class ConvertBraTSLabelsd(MapTransform):
    """
    Convert BraTS labels from {0,1,2,4} to {0,1,2,3}.
    """
    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            lbl = d[key]
            lbl[lbl == 4] = 3
            d[key] = lbl
        return d


def _find_existing_file(subj: Path, sid: str, names: list[str]) -> str | None:
    """
    Support both old BraTS naming and BraTS 2023 naming.

    Old style:
      <sid>_t1.nii.gz
      <sid>_t1ce.nii.gz
      <sid>_t2.nii.gz
      <sid>_flair.nii.gz
      <sid>_seg.nii.gz

    BraTS 2023 style:
      <sid>-t1n.nii.gz
      <sid>-t1c.nii.gz
      <sid>-t2w.nii.gz
      <sid>-t2f.nii.gz
      <sid>-seg.nii.gz
    """
    patterns = []
    for n in names:
        patterns.append(f"{sid}_{n}.nii.gz")
        patterns.append(f"{sid}-{n}.nii.gz")

    for p in patterns:
        candidate = subj / p
        if candidate.exists():
            return str(candidate)
    return None


def get_brats_datalists(data_dir: str | Path, val_split: float = 0.15, seed: int = 42):
    """
    Build datalist using internal canonical keys:
      t1, t1ce, t2, flair, label

    This keeps the rest of the pipeline unchanged even if files on disk
    follow BraTS 2023 naming.
    """
    data_dir = Path(data_dir)

    if not data_dir.exists():
        raise FileNotFoundError(f"data_dir does not exist: {data_dir}")

    subjects = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    datalist = []

    for subj in subjects:
        sid = subj.name

        t1_file = _find_existing_file(subj, sid, ["t1", "t1n"])
        t1ce_file = _find_existing_file(subj, sid, ["t1ce", "t1c"])
        t2_file = _find_existing_file(subj, sid, ["t2", "t2w"])
        flair_file = _find_existing_file(subj, sid, ["flair", "t2f"])
        seg_file = _find_existing_file(subj, sid, ["seg"])

        if all([t1_file, t1ce_file, t2_file, flair_file, seg_file]):
            datalist.append(
                {
                    "t1": t1_file,
                    "t1ce": t1ce_file,
                    "t2": t2_file,
                    "flair": flair_file,
                    "label": seg_file,
                    "subject_id": sid,
                }
            )

    if len(datalist) == 0:
        raise RuntimeError(
            f"No valid BraTS subjects found in {data_dir}. "
            "Expected either old names (_t1, _t1ce, _t2, _flair, _seg) "
            "or BraTS 2023 names (-t1n, -t1c, -t2w, -t2f, -seg)."
        )

    rng = random.Random(seed)
    rng.shuffle(datalist)

    if len(datalist) == 1:
        return datalist, []

    if val_split <= 0:
        n_val = 0
    else:
        n_val = max(1, int(len(datalist) * val_split))
        n_val = min(n_val, len(datalist) - 1)

    return datalist[n_val:], datalist[:n_val]


def build_train_transforms(modalities: Sequence[str], patch_size: Sequence[int]):
    keys_all = list(modalities) + ["label"]

    return Compose(
        [
            LoadImaged(keys=keys_all),
            EnsureChannelFirstd(keys=keys_all),
            ConvertBraTSLabelsd(keys=["label"]),
            NormalizeIntensityd(keys=list(modalities), nonzero=True, channel_wise=True),
            CropForegroundd(keys=keys_all, source_key=modalities[0]),
            ConcatItemsd(keys=list(modalities), name="image", dim=0),
            DeleteItemsd(keys=list(modalities)),
            SpatialPadd(keys=["image", "label"], spatial_size=patch_size),
            RandSpatialCropd(keys=["image", "label"], roi_size=patch_size, random_size=False),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
            EnsureTyped(keys=["image", "label"]),
        ]
    )


def build_val_transforms(modalities: Sequence[str], patch_size: Sequence[int]):
    keys_all = list(modalities) + ["label"]

    return Compose(
        [
            LoadImaged(keys=keys_all),
            EnsureChannelFirstd(keys=keys_all),
            ConvertBraTSLabelsd(keys=["label"]),
            NormalizeIntensityd(keys=list(modalities), nonzero=True, channel_wise=True),
            CropForegroundd(keys=keys_all, source_key=modalities[0]),
            ConcatItemsd(keys=list(modalities), name="image", dim=0),
            DeleteItemsd(keys=list(modalities)),
            SpatialPadd(keys=["image", "label"], spatial_size=patch_size),
            CenterSpatialCropd(keys=["image", "label"], roi_size=patch_size),
            EnsureTyped(keys=["image", "label"]),
        ]
    )


def build_infer_transforms(modalities: Sequence[str]):
    return Compose(
        [
            LoadImaged(keys=list(modalities)),
            EnsureChannelFirstd(keys=list(modalities)),
            NormalizeIntensityd(keys=list(modalities), nonzero=True, channel_wise=True),
            CropForegroundd(keys=list(modalities), source_key=modalities[0]),
            ConcatItemsd(keys=list(modalities), name="image", dim=0),
            DeleteItemsd(keys=list(modalities)),
            EnsureTyped(keys=["image"]),
        ]
    )


def create_dataloaders(cfg):
    data_cfg = cfg["data"]
    train_cfg = cfg["train"]

    modalities = data_cfg.get("modalities", ["t1", "t1ce", "t2", "flair"])
    patch_size = data_cfg.get("patch_size", [64, 64, 64])
    val_split = float(data_cfg.get("val_split", 0.15))
    seed = int(cfg.get("seed", 42))

    train_list, val_list = get_brats_datalists(
        data_dir=data_cfg["data_dir"],
        val_split=val_split,
        seed=seed,
    )

    if len(train_list) == 0:
        raise RuntimeError(
            "Training set is empty. Check data_dir, file naming, or validation split."
        )

    train_ds = CacheDataset(
        data=train_list,
        transform=build_train_transforms(modalities, patch_size),
        cache_rate=float(data_cfg.get("cache_rate_train", 0.1)),
        num_workers=int(data_cfg.get("num_workers_train", 0)),
    )

    val_ds = CacheDataset(
        data=val_list,
        transform=build_val_transforms(modalities, patch_size),
        cache_rate=float(data_cfg.get("cache_rate_val", 0.1)),
        num_workers=int(data_cfg.get("num_workers_val", 0)),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=int(train_cfg.get("batch_size", 1)),
        shuffle=True,
        num_workers=int(data_cfg.get("num_workers_train", 0)),
        pin_memory=bool(data_cfg.get("pin_memory", True)),
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=int(data_cfg.get("val_batch_size", 1)),
        shuffle=False,
        num_workers=int(data_cfg.get("num_workers_val", 0)),
        pin_memory=bool(data_cfg.get("pin_memory", True)),
    )

    return train_loader, val_loader, train_list, val_list