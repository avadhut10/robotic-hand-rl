"""
Phase 3: Evaluate scripted baselines (open_hand, constant_close, ramp_close)
under the new honest contact-based RoboticHandEnvV2 metric.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from envs.robotic_hand_env_v2 import RoboticHandEnvV2


def eval_policy(name: str, policy_fn, n_episodes: int = 50, max_tilt_deg: float = 0.0) -> dict:
    env = RoboticHandEnvV2(grasp_mode="power", use_delta_actions=False, max_tilt_deg=max_tilt_deg)
    successes, max_holds, drops, n_digits, forces = [], [], [], [], []

    for i in range(n_episodes):
        obs, _ = env.reset(seed=1000 + i)
        ep_success = False
        ep_drop = False
        last_info = {}
        for step in range(200):
            act = policy_fn(step)
            obs, _, term, trunc, info = env.step(act)
            ep_success = ep_success or bool(info["is_success"])
            ep_drop = ep_drop or bool(info["dropped"])
            last_info = info
            if term or trunc:
                break
        successes.append(float(ep_success))
        max_holds.append(float(last_info.get("max_hold", 0)))
        drops.append(float(ep_drop))
        n_digits.append(float(last_info.get("n_digits", 0)))
        forces.append(float(last_info.get("total_normal_force", 0.0)))

    env.close()
    res = {
        "policy": name,
        "episodes": n_episodes,
        "success_rate": round(float(np.mean(successes)), 4),
        "mean_max_hold_steps": round(float(np.mean(max_holds)), 2),
        "drop_rate": round(float(np.mean(drops)), 4),
        "mean_n_digits": round(float(np.mean(n_digits)), 2),
        "mean_normal_force_N": round(float(np.mean(forces)), 3),
    }
    print(res)
    return res


def main() -> None:
    results = [
        eval_policy("open_hand", lambda s: np.full(6, -1.0, dtype=np.float32)),
        eval_policy("constant_close", lambda s: np.array([-1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)),
        eval_policy(
            "ramp_close_thumb_first",
            lambda s: np.array(
                [
                    min(1.0, -1.0 + 2.0 * (s / 30.0)),
                    min(1.0, -1.0 + 2.0 * (s / 30.0)),
                    min(1.0, -1.0 + 2.0 * (max(0, s - 10) / 40.0)),
                    min(1.0, -1.0 + 2.0 * (max(0, s - 10) / 40.0)),
                    min(1.0, -1.0 + 2.0 * (max(0, s - 10) / 40.0)),
                    min(1.0, -1.0 + 2.0 * (max(0, s - 10) / 40.0)),
                ],
                dtype=np.float32,
            ),
        ),
    ]
    out = PROJECT_DIR / "results" / "baselines.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved baselines -> {out}")


if __name__ == "__main__":
    main()
