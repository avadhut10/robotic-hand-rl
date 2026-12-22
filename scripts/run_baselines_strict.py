"""
Item 1 & 7: Strict-success baselines (scripts/run_baselines_strict.py).

Evaluates open_hand, constant_close, best_single_constant, open_loop_ramp, and
reactive_demonstrator on train and graded OOD splits under info["success_strict"]
with mutually exclusive outcomes (success + broken + dropped + unheld = 100%).
Supports --act-force-limit (default 0.40, or 0.226 for SCS0009 sensitivity).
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
POLICIES = ("open_hand", "constant_close", "best_single_constant", "open_loop_ramp", "reactive_demonstrator")


def _ramp_to_cfg(s: int, cfg: np.ndarray, ramp_steps: int = 25) -> np.ndarray:
    alpha = min(1.0, (s + 1) / float(ramp_steps))
    return (-1.0 + alpha * (cfg + 1.0)).astype(np.float32)


def _eval_job(job: tuple) -> dict:
    policy, split, n_episodes, max_tilt_deg, pulse_max, act_force_limit, best_cfg = job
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
        act_force_limit=act_force_limit,
    )
    ctrl = ReactiveGraspController(env._ctrl_low, env._ctrl_high, use_teacher=True) if use_delta else None

    n_succ, n_brk, n_drp, n_unh = 0, 0, 0, 0
    stable_f, margin = [], []
    for i in range(n_episodes):
        _, info = env.reset(seed=50000 + i)
        if ctrl is not None:
            ctrl.reset()
        last_info = info
        for s in range(env.max_episode_steps):
            if policy == "open_hand":
                act = np.full(6, -1.0, dtype=np.float32)
            elif policy == "constant_close":
                act = np.array([-1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
            elif policy == "best_single_constant":
                act = _ramp_to_cfg(s, best_cfg, ramp_steps=25)
            elif policy == "open_loop_ramp":
                act = _ramp_to_cfg(s, np.ones(6, dtype=np.float32), ramp_steps=40)
            else:
                act = ctrl.act(info["obs_teacher"], grasp_mode=info["grasp_mode"])

            _, _, term, trunc, info = env.step(act)
            last_info = info
            if term or trunc:
                break

        # Mutually exclusive outcomes summing to 100%
        if last_info.get("broken", False):
            n_brk += 1
        elif last_info.get("ever_dropped", False) or last_info.get("dropped", False):
            n_drp += 1
        elif last_info.get("success_strict", False):
            n_succ += 1
        else:
            n_unh += 1

        stable_f.append(float(last_info.get("mean_stable_force", 0.0)))
        margin.append(float(last_info.get("force_margin", 0.0)))

    env.close()
    return {
        "policy": policy,
        "split": split,
        "episodes": n_episodes,
        "act_force_limit": act_force_limit,
        "success_strict": round(n_succ / n_episodes, 4),
        "broken": round(n_brk / n_episodes, 4),
        "dropped": round(n_drp / n_episodes, 4),
        "unheld": round(n_unh / n_episodes, 4),
        "mean_stable_force_N": round(float(np.mean(stable_f)), 3),
        "force_margin_N": round(float(np.mean(margin)), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-tilt-deg", type=float, default=135.0)
    parser.add_argument("--pulse-max", type=float, default=2.0)
    parser.add_argument("--act-force-limit", type=float, default=0.40)
    parser.add_argument("--oracle-json", type=str, default=str(PROJECT_DIR / "results" / "oracle_search.json"))
    parser.add_argument("--out", type=str, default=str(PROJECT_DIR / "results" / "baselines_strict.json"))
    args = parser.parse_args()

    best_cfg = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    if Path(args.oracle_json).exists():
        od = json.loads(Path(args.oracle_json).read_text(encoding="utf-8"))
        if "best_single_cfg" in od:
            best_cfg = np.asarray(od["best_single_cfg"], dtype=np.float32)

    jobs = [(p, sp, args.episodes, args.max_tilt_deg, args.pulse_max, args.act_force_limit, best_cfg) for p in POLICIES for sp in SPLITS]
    if args.workers > 1:
        with mp.Pool(processes=args.workers) as pool:
            rows = pool.map(_eval_job, jobs, chunksize=1)
    else:
        rows = [_eval_job(j) for j in jobs]

    for r in rows:
        tot = round((r["success_strict"] + r["broken"] + r["dropped"] + r["unheld"]) * 100, 1)
        print(
            f"{r['policy']:21s} | {r['split']:12s} | succ={r['success_strict']*100:5.1f}% "
            f"| brk={r['broken']*100:5.1f}% | drp={r['dropped']*100:5.1f}% | unh={r['unheld']*100:5.1f}% (sum={tot:.0f}%) "
            f"| stableF={r['mean_stable_force_N']:5.2f}N"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"act_force_limit": args.act_force_limit, "rows": rows}, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
