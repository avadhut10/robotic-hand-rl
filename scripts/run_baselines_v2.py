"""
P0.5 Re-measure all baselines (open_hand, constant_close, open_loop_ramp,
reactive_demonstrator) on train and all graded OOD splits with effective
object friction (priority=1) and feasibility-aware break_force.
Saves to results/baselines_v2.json.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from controllers.reactive_grasp import ReactiveGraspController
from envs.robotic_hand_env_v2 import RoboticHandEnvV2

SPLITS = ("train", "ood_size", "ood_mass", "ood_shape", "ood_friction", "ood_fragile")
POLICIES = ("open_hand", "constant_close", "open_loop_ramp", "reactive_demonstrator")


def _ramp_action(s: int) -> np.ndarray:
    return np.array(
        [
            min(1.0, -1.0 + 2.0 * (s / 30.0)),
            min(1.0, -1.0 + 2.0 * (s / 30.0)),
            min(1.0, -1.0 + 2.0 * (max(0, s - 10) / 40.0)),
            min(1.0, -1.0 + 2.0 * (max(0, s - 10) / 40.0)),
            min(1.0, -1.0 + 2.0 * (max(0, s - 10) / 40.0)),
            min(1.0, -1.0 + 2.0 * (max(0, s - 10) / 40.0)),
        ],
        dtype=np.float32,
    )


def _eval_job(job: tuple) -> dict:
    policy, split, n_episodes, max_tilt_deg, pulse_max = job
    use_delta = policy == "reactive_demonstrator"
    env = RoboticHandEnvV2(
        object_type="random",
        grasp_mode="power",
        split=split,
        procedural=True,
        domain_rand=True,
        force_sensor=True,
        history_len=4,
        use_delta_actions=use_delta,
        max_tilt_deg=max_tilt_deg,
        pulse_range=(0.5, pulse_max) if pulse_max > 0 else (0.0, 0.0),
    )
    ctrl = ReactiveGraspController(env._ctrl_low, env._ctrl_high, use_teacher=True) if use_delta else None

    succ, broken, dropped, hold_f, margin = [], [], [], [], []
    for i in range(n_episodes):
        _, info = env.reset(seed=50000 + i)
        if ctrl is not None:
            ctrl.reset()
        ep_s, ep_b, ep_d = False, False, False
        last_info = info
        for s in range(env.max_episode_steps):
            if policy == "open_hand":
                act = np.full(6, -1.0, dtype=np.float32)
            elif policy == "constant_close":
                act = np.array([-1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
            elif policy == "open_loop_ramp":
                act = _ramp_action(s)
            else:
                act = ctrl.act(info["obs_teacher"], grasp_mode=info["grasp_mode"])

            _, _, term, trunc, info = env.step(act)
            ep_s = ep_s or bool(info["is_success"])
            ep_b = ep_b or bool(info["broken"])
            ep_d = ep_d or bool(info["dropped"])
            last_info = info
            if term or trunc:
                break
        succ.append(float(ep_s))
        broken.append(float(ep_b))
        dropped.append(float(ep_d))
        hold_f.append(float(last_info.get("mean_hold_force", 0.0)))
        margin.append(float(last_info.get("force_margin", 0.0)))

    resamp_frac = env._break_resampled_count / max(1, env._sample_count)
    env.close()
    return {
        "policy": policy,
        "split": split,
        "episodes": n_episodes,
        "success": round(float(np.mean(succ)), 4),
        "broken": round(float(np.mean(broken)), 4),
        "dropped": round(float(np.mean(dropped)), 4),
        "mean_hold_force_N": round(float(np.mean(hold_f)), 3),
        "force_margin_N": round(float(np.mean(margin)), 3),
        "break_resampled_frac": round(float(resamp_frac), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-tilt-deg", type=float, default=135.0)
    parser.add_argument("--pulse-max", type=float, default=2.0)
    parser.add_argument("--out", type=str, default=str(PROJECT_DIR / "results" / "baselines_v2.json"))
    args = parser.parse_args()

    jobs = [(p, sp, args.episodes, args.max_tilt_deg, args.pulse_max) for p in POLICIES for sp in SPLITS]
    if args.workers > 1:
        with mp.Pool(processes=args.workers) as pool:
            rows = pool.map(_eval_job, jobs, chunksize=1)
    else:
        rows = [_eval_job(j) for j in jobs]

    for r in rows:
        print(
            f"{r['policy']:21s} | {r['split']:12s} | succ={r['success']*100:5.1f}% "
            f"| brk={r['broken']*100:5.1f}% | drp={r['dropped']*100:5.1f}% "
            f"| holdF={r['mean_hold_force_N']:5.2f}N | margin={r['force_margin_N']:6.2f}N "
            f"| resamp={r['break_resampled_frac']*100:4.1f}%"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"max_tilt_deg": args.max_tilt_deg, "pulse_max": args.pulse_max, "rows": rows}, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
