#!/usr/bin/env python
"""Run PCC video predictions, the same as `./pcc run ...`.

Usage:
    venv/bin/python run_pcc_video_predictions.py -i data/Alameda2025-11-02 --gpus 0,1 --save-labels
    venv/bin/python run_pcc_video_predictions.py --help
| Process **one video** | ` -i data/Alameda2025-11-02/GX010225_cropped.mp4` |
| Process **every video in a folder** (and its subfolders) | `-i data/Alameda2025-11-02 --gpus 0,1` |
| Process only the **cropped** videos in a folder | `-i data/Alameda2025-11-02 --pattern '*_cropped.mp4'` |
| See what would run, **without running** | add `-n` (`--dry-run`) |
| Also export **images + labels** for review/retraining | add `--save-labels` |
| Name the output folder myself | add `-p MyProject` |
| Redo videos that are already finished | add `--force` |
"""
import sys

from pcc_core.cli import main

if __name__ == '__main__':
    sys.exit(main(['run', *sys.argv[1:]]))
