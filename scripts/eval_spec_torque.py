"""
Item 2: Hardware-matched spec (--spec hw) & torque sweep (scripts/eval_spec_torque.py).

Evaluates strict oracle (K=64), best_single_constant, and reactive_demonstrator
at act_force_limit in {0.226, 0.30, 0.40, 0.60} on both spec="full" and spec="hw".
Outputs min torque for >= 80% oracle per spec and SCS0009 gear/pulley ratio.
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
from scripts.oracle_search import build_candidate_configs, rollout_config


def _worker_sweep(job: tuple) -> dict:
    spec, flim, n_episodes, k_configs, best_cfg = job
    configs = build_candidate_configs(k_configs, seed=0)

    env_abs = RoboticHandEnvV2(
        object_type="random", grasp_mode="power", split="train",
        procedural=True, domain_rand=True, force_sensor=True,
        use_delta_actions=False, max_tilt_deg=135.0, pulse_range=(0.5, 2.0),
        act_force_limit=flim, spec=spec,
    )
    env_delta = RoboticHandEnvV2(
        object_type="random", grasp_mode="power", split="train",
        procedural=True, domain_rand=True, force_sensor=True,
        use_delta_actions=True, max_tilt_deg=135.0, pulse_range=(0.5, 2.0),
        act_force_limit=flim, spec=spec,
    )
    ctrl = ReactiveGraspController(env_delta._ctrl_low, env_delta._ctrl_high, use_teacher=True)

    oracle_ok, best_ok, react_ok = 0, 0, 0
    for i in range(n_episodes):
        ep_seed = 60000 + i
        _, init_info = env_abs.reset(seed=ep_seed)
        ep_tilt = float(init_info["tilt_deg"])

        # Oracle across K configs
        ep_any = False
        for cfg in configs:
            ok, _, _, _, _, _ = rollout_config(env_abs, cfg, ep_seed, ep_tilt, ramp_steps=25)
            if ok:
                ep_any = True
                break
        oracle_ok += int(ep_any)

        # Best single constant
        ok_b, _, _, _, _, _ = rollout_config(env_abs, best_cfg, ep_seed, ep_tilt, ramp_steps=25)
        best_ok += int(ok_b)

        # Reactive demonstrator
        _, info = env_delta.reset(seed=ep_seed, options={"tilt_deg": ep_tilt})
        ctrl.reset()
        last_info = info
        for _ in range(env_delta.max_episode_steps):
            act = ctrl.act(info["obs_teacher"], grasp_mode=info["grasp_mode"])
            _, _, t, tr, last_info = env_delta.step(act)
            if t or tr:
                break
        react_ok += int(bool(last_info.get("success_strict", False)))

    env_abs.close()
    env_delta.close()
    return {
        "spec": spec,
        "act_force_limit": flim,
        "episodes": n_episodes,
        "oracle_strict": round(oracle_ok / n_episodes, 4),
        "best_constant_strict": round(best_ok / n_episodes, 4),
        "reactive_strict": round(react_ok / n_episodes, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--k-configs", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--oracle-json", type=str, default=str(PROJECT_DIR / "results" / "oracle_search.json"))
    parser.add_argument("--out", type=str, default=str(PROJECT_DIR / "results" / "spec_torque_table.json"))
    args = parser.parse_args()

    best_cfg = np.array([0.6, -0.2, 0.8, -0.2, 0.8, 1.0], dtype=np.float32)
    if Path(args.oracle_json).exists():
        od = json.loads(Path(args.oracle_json).read_text(encoding="utf-8"))
        if "best_single_cfg" in od:
            best_cfg = np.asarray(od["best_single_cfg"], dtype=np.float32)

    torques = (0.226, 0.30, 0.40, 0.60)
    jobs = [(sp, flim, args.episodes, args.k_configs, best_cfg) for sp in ("full", "hw") for flim in torques]
    if args.workers > 1:
        with mp.Pool(processes=min(args.workers, len(jobs))) as pool:
            rows = pool.map(_worker_sweep, jobs, chunksize=1)
    else:
        rows = [_worker_sweep(j) for j in jobs]

    min_torque = {}
    for sp in ("full", "hw"):
        passing = [r["act_force_limit"] for r in rows if r["spec"] == sp and r["oracle_strict"] >= 0.80]
        mt = min(passing) if passing else None
        min_torque[sp] = {
            "min_torque_for_80pct_oracle_Nm": mt,
            "scs0009_stall_ratio": round(mt / 0.226, 2) if mt else None,
            "scs0009_cont_ratio": round(mt / 0.070, 2) if mt else None,
        }

    for r in rows:
        print(
            f"spec={r['spec']:4s} | tau={r['act_force_limit']:.3f} N*m | "
            f"oracle={r['oracle_strict']*100:5.1f}% | best_const={r['best_constant_strict']*100:5.1f}% | "
            f"reactive={r['reactive_strict']*100:5.1f}%"
        )
    print("\nMin torque for >=80% oracle & SCS0009 ratio:", json.dumps(min_torque, indent=2))

    Path(args.out).write_text(json.dumps({"rows": rows, "min_torque": min_torque}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
