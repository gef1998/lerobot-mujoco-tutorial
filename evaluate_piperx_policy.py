"""Compare PiperX checkpoints on fixed layouts using the shared MuJoCo rollout."""
import argparse
import json
from pathlib import Path
import statistics

import torch

from openpi_rollout import DEFAULT_EXECUTE_STEPS, piperx_openpi_policy

from tutorial_v3 import (
    _lerobot_rollout_policy,
    _run_rollout,
    dataset_robot,
    integration_contract,
    validate_checkpoint,
)

DEFAULT_SEEDS = [42, 1001, 1002, 1003, 1004, 1005]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-type", choices=("pi0", "openpi"), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--openpi-port", type=int, default=8000)
    parser.add_argument("--openpi-execute-steps", type=int,
                        help="OpenPI actions to execute per request (default: 10).")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if args.steps < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive steps and unique scene seeds.")
    if args.openpi_execute_steps is not None and args.policy_type != "openpi":
        parser.error("--openpi-execute-steps requires --policy-type openpi")
    execute_steps = DEFAULT_EXECUTE_STEPS if args.openpi_execute_steps is None else args.openpi_execute_steps
    root = Path(__file__).resolve().parent / "demo_data_piper_x_100ep"
    robot = dataset_robot(root, "piper_x")
    fps = json.loads((root / "meta/info.json").read_text())["fps"]
    results = []
    if args.policy_type == "pi0":
        validate_checkpoint(args.checkpoint, robot)
        select_action, reset = _lerobot_rollout_policy(args.checkpoint, "pi0", "cuda", robot)
    else:
        contract = integration_contract(robot)

    for seed in args.seeds:
        if args.policy_type == "pi0":
            torch.manual_seed(seed)
            reset()
            result = _run_rollout(select_action, "pi0", robot, False, fps, args.steps, seed)
        else:
            with piperx_openpi_policy(args.checkpoint, contract, args.openpi_port, execute_steps) as select_action:
                result = _run_rollout(select_action, "openpi", robot, False, fps, args.steps, seed)
        if result["steps_executed"] != args.steps:
            raise RuntimeError(f"Scene {seed} did not complete the requested rollout.")
        print(json.dumps(result), flush=True)
        results.append(result)
    lifts = sum(result["max_apple_lift_m"] >= 0.03 for result in results)
    placements = sum(result["placed_during_rollout"] for result in results)
    report = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "policy_type": args.policy_type,
        "steps_per_seed": args.steps,
        "lift_threshold_m": 0.03,
        "lift_count": lifts,
        "place_count": placements,
        "layout_count": len(results),
        "median_layout_p95_action_selection_ms": statistics.median(
            result["action_selection_p95_ms"] for result in results
        ),
        "results": results,
    }
    if args.policy_type == "openpi":
        report["openpi_execute_steps"] = execute_steps
    with args.output.open("x") as out:
        json.dump(report, out, indent=2)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
