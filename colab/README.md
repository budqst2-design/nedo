<!-- Copyright 2026 budqst | SPDX-License-Identifier: Apache-2.0 -->
# NeDO Google Colab & Model Export Workflow

This branch (`colab-workflow`) keeps project-independent Google Colab testing, training, and portable checkpoint export scripts separate from `main`, so `main` can stay cleanly synced with upstream `zhojyu/nedo`.

## Files
- `colab/nedo_colab_workflow.ipynb` — End-to-end Google Colab notebook for CUDA inference tests, unsupervised physical-energy training (`train.py`), and portable weight export.
- `tools/export_weights.py` — Inspects a `.pt` NeDO checkpoint or exports its tensors into a 64-byte aligned little-endian `<name>.weights.bin` plus `<name>.manifest.json`.

## Quick Weight Inspection & Export
```bash
python tools/export_weights.py checkpoints/2026-12-08.pt --inspect-only
python tools/export_weights.py checkpoints/2026-12-08.pt --output-dir outputs/exported_weights
```

## Keeping `main` Synced With Upstream
```bash
git fetch upstream
git checkout main
git merge --ff-only upstream/main
git push origin main
git checkout colab-workflow
git rebase main
```
