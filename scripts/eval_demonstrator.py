"""
Phase B acceptance gate evaluation for ReactiveGraspController on TRAIN distribution
with domain_rand=True, max_tilt_deg=135.0, pulse_range=(0.5, 2.0).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from controllers.reactive_grasp import ReactiveGraspController
from envs.robotic_hand_env_v2 import MODE_OBJECT_COMPAT, RoboticHandEnvV2


def eval_pair(
    family: str,
    mode: str,
    n_episodes: int = 30,
    max_tilt_deg: float = 135.0,
    pulse_range: tuple[float, float] = (0.5, 2.0),
    split: str = "train",
) -> dict:
    env = RoboticHandEnvV2(
        object_type=family,
        grasp_mode=mode,
        split=split,
        procedural=True,
        domain_rand=True,
        force_sensor=True,
        max_tilt_deg=max_tilt_deg,
        pulse_range=pulse_range,
    )
    ctrl = ReactiveGraspController(ctrl_low=env._ctrl_low, ctrl_high=env._ctrl_high, use_teacher=True)

    succ, broken, dropped, peak_f, hold_f = [], [], [], [], []
    for i in range(n_episodes):
        _, info = env.reset(seed=2000 + i)
        ctrl.reset()
        ep_succ = False
        ep_broken = False
        ep_drop = False
        last_info = info
        for _ in range(200):
            act = ctrl.act(info["obs_teacher"], grasp_mode=mode)
            _, _, term, trunc, info = env.step(act)
            ep_succ = ep_succ or bool(info["is_success"])
            ep_broken = ep_broken or bool(info["broken"])
            ep_drop = ep_drop or bool(info["dropped"])
            last_info = info
            if term or trunc:
                break
        succ.append(float(ep_succ))
        broken.append(float(ep_broken))
        dropped.append(float(ep_drop))
        peak_f.append(float(last_info.get("peak_force", 0.0)))
        hold_f.append(float(last_info.get("mean_hold_force", 0.0)))

    env.close()
    return {
        "family": family,
        "mode": mode,
        "episodes": n_episodes,
        "success_rate": round(float(np.mean(succ)), 4),
        "broken_rate": round(float(np.mean(broken)), 4),
        "drop_rate": round(float(np.mean(dropped)), 4),
        "mean_peak_force_N": round(float(np.mean(peak_f)), 3),
        "mean_hold_force_N": round(float(np.mean(hold_f)), 3),
    }


def main() -> None:
    rows = []
    for mode, families in MODE_OBJECT_COMPAT.items():
        for fam in families:
            row = eval_pair(fam, mode, n_episodes=30)
            rows.append(row)
            print(
                f"{row['family']:10s} | {row['mode']:8s} | succ={row['success_rate']*100:5.1f}% "
                f"| broken={row['broken_rate']*100:4.1f}% | drop={row['drop_rate']*100:4.1f}% "
                f"| peak={row['mean_peak_force_N']:5.2f}N"
            )

    by_family: dict[str, list[float]] = {}
    for r in rows:
        by_family.setdefault(r["family"], []).append(r["success_rate"])
    print("\n=== Per-family mean ===")
    for fam, vals in by_family.items():
        print(f"  {fam:10s}: {np.mean(vals)*100:.1f}%")

    out = PROJECT_DIR / "results" / "demonstrator_table.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rows": rows, "by_family": {k: round(float(np.mean(v)), 4) for k, v in by_family.items()}}, indent=2), encoding="utf-8")
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
