"""Collect teleop demonstrations.  Run from the tutorial repository root.

    python3 collect_data.py                      # Piper X (this machine's arm)
    python3 collect_data.py --robot omy          # the tutorial's OMY arm
    python3 collect_data.py --episodes 3

Datasets are written to demo_data_<robot> (a NEW directory each run; existing
data is never overwritten -- pass --root to choose another name).
"""
import argparse
from pathlib import Path

assert Path("tutorial_v3.py").exists(), "Start Jupyter in the tutorial repository root"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--robot", default="piper_x", choices=("omy", "piper_x"),
                    help="robot arm to teleop (default: piper_x)")
parser.add_argument("--episodes", type=int, default=1)
parser.add_argument("--root", default=None,
                    help="dataset directory (default: demo_data_<robot>)")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--side-view", action="store_true", help="show the optional side camera")
parser.add_argument("--translation-step", type=float, default=None,
                    help="keyboard translation step in metres (PiperX default: 0.0035)")
parser.add_argument("--sync-preview", action="store_true", help="use synchronous preview for troubleshooting")
args = parser.parse_args()

print("Importing torch + lerobot (takes ~30 s, no output until it's done)...", flush=True)
from tutorial_v3 import collect
collect(root=args.root or f"demo_data_{args.robot}", episodes=args.episodes,
        seed=args.seed, robot=args.robot, translation_step=args.translation_step, side_view=args.side_view, sync_preview=args.sync_preview)
