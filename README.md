# BraTS NCA Segmentation (VS Code / GitHub-ready Project)

This project refactors the notebook into a modular Python package and adds the practical improvements needed to train more reliably on smaller GPUs such as a T4.

## What was improved

- moved notebook logic into a clean `src/` package and `scripts/`
- added YAML config files for reproducible experiments
- removed the placeholder-label inference hack with a dedicated inference transform
- replaced resize-to-patch training with true patch-based training using foreground crop + pad + random crop
- added AMP mixed precision training
- added gradient accumulation so `batch_size=1` can approximate a larger effective batch size
- added optional gradient checkpointing for the unrolled NCA steps to reduce VRAM
- added official BraTS-style region Dice metrics (WT / TC / ET) in validation
- added checkpoint save/resume support
- added VS Code debug launch settings
- added a GitHub Actions smoke test workflow

## Recommended starting point for a T4

Use `configs/brats_nca_t4.yaml`.

It defaults to:

- batch size: `1`
- grad accumulation: `2`
- AMP: `true`
- activation checkpointing: `true`
- sliding-window validation / inference batch size: `1`

## Expected dataset structure

```text
<data_dir>/
  BraTS2021_00000/
    BraTS2021_00000_t1.nii.gz
    BraTS2021_00000_t1ce.nii.gz
    BraTS2021_00000_t2.nii.gz
    BraTS2021_00000_flair.nii.gz
    BraTS2021_00000_seg.nii.gz
```

## Setup

Install PyTorch separately for your CUDA version, then:

```bash
python -m venv .venv
source .venv/bin/activate   # Linux / macOS
# .venv\Scripts\activate    # Windows PowerShell
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## Train

```bash
python scripts/train.py --config configs/brats_nca_t4.yaml
```

## Resume training

```bash
python scripts/train.py --config configs/brats_nca_t4.yaml --resume outputs/last_checkpoint.pth
```

## Inference

```bash
python scripts/infer.py \
  --config configs/brats_nca_t4.yaml \
  --checkpoint outputs/best_model.pth \
  --t1 /path/to/BraTS2021_00000_t1.nii.gz \
  --t1ce /path/to/BraTS2021_00000_t1ce.nii.gz \
  --t2 /path/to/BraTS2021_00000_t2.nii.gz \
  --flair /path/to/BraTS2021_00000_flair.nii.gz \
  --output outputs/BraTS2021_00000_pred.nii.gz
```

## Visualise NCA evolution on a single case

```bash
python scripts/visualize_evolution.py \
  --config configs/brats_nca_t4.yaml \
  --checkpoint outputs/best_model.pth \
  --t1 /path/to/BraTS2021_00000_t1.nii.gz \
  --t1ce /path/to/BraTS2021_00000_t1ce.nii.gz \
  --t2 /path/to/BraTS2021_00000_t2.nii.gz \
  --flair /path/to/BraTS2021_00000_flair.nii.gz
```

## Project layout

```text
brats_nca_vscode_project/
  configs/
  notebooks/
  scripts/
  src/brats_nca/
  .vscode/
  .github/workflows/
```

## Notes

- validation and inference use sliding-window inference to avoid full-volume OOM
- metrics include both class Dice and BraTS regions:
  - WT = labels 1|2|3
  - TC = labels 1|3
  - ET = label 3
- this is still a lightweight research baseline, not a BraTS challenge-winning system
