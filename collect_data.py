from pathlib import Path
assert Path("tutorial_v3.py").exists(), "Start Jupyter in the tutorial repository root"

print("Importing torch + lerobot (takes ~30 s, no output until it's done)...", flush=True)
from tutorial_v3 import collect
collect(root="demo_data", episodes=1)
