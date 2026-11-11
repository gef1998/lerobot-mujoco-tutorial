#!/usr/bin/env python
"""Delegate training to the installed, current LeRobot trainer.

Example: python train_model.py --config_path smolvla_omy.yaml
Includes v3 dataset loading, processor saving, checkpoints and optimizer resume.
"""
from lerobot.scripts.lerobot_train import main

if __name__ == '__main__':
    main()
