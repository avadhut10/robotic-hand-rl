"""
Phase B feasibility & reachability check (scripts/check_reach.py).

Searches over static target ctrl configs per (family, mode) on the TRAIN
distribution to determine:
1. Which (family, mode) pairs are physically graspable by the 6-actuator hand.
2. What thumb_abd / finger flexion targets work best for each mode.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from controllers.reactive_grasp import MODE_ACTIVE_DIGITS
from envs.robotic_hand_env_v2 import DIGITS, MODE_OBJECT_COMPAT, RoboticHandEnvV2


def test_static_config(
    env: RoboticHandEnvV2,
    family: str,
    mode: str,
    abd: float,
    tflex: float,
    f_close: float,
    seed: int,
) -> tuple[bool, list[str], float]:
    env.reset(seed=seed, options={"object_type": family, "grasp_mode": mode, "tilt_deg": 0.0})
    active = MODE_ACTIVE_DIGITS[mode]
    target = np.zeros(6, dtype=np.float32)
    target[0] = abd
    target[1] = tflex
    for i, d in enumerate(DIGITS[1:], start=2):
        target[i] = f_close if d in active else 0.0

    # Convert to normalized [-1, 1] for use_delta_actions=False
    norm_act = 2.0 * (target - env._ctrl_low) / (env._ctrl_high - env._ctrl_low) - 1.0
    norm_act = np.clip(norm_act, -1.0, 1.0).astype(np.float32)

    ep_succ = False
    last_info = {}
    for s in range(160):
        # Ramp over first 40 steps
        alpha = min(1.0, (s + 1) / 40.0)
        act = -1.0 + alpha * (norm_act + 1.0)
        _, _, term, trunc, info = env.step(act)
        ep_succ = ep_succ or bool(info["is_success"])
        last_info = info
        if term or trunc or ep_succ:
            break
    return ep_succ, last_info.get("touching", []), float(last_info.get("total_normal_force", 0.0))


def main() -> None:
    abd_candidates = [0.2, 0.5, 0.8, 1.0, 1.2]
    tflex_candidates = [0.9, 1.2, 1.57]
    fclose_candidates = [1.1, 1.35, 1.57]

    summary = []
    for mode, families in MODE_OBJECT_COMPAT.items():
        for fam in families:
            env = RoboticHandEnvV2(
                object_type=fam,
                grasp_mode=mode,
                split="train",
                procedural=True,
                domain_rand=False,
                use_delta_actions=False,
                max_tilt_deg=0.0,
            )
            # Test 10 random seeds with best-found static config
            best_cfg = None
            best_hits = -1
            for abd in abd_candidates:
                for tflex in tflex_candidates:
                    for fc in fclose_candidates:
                        hits = 0
                        for ep in range(5):
                            ok, _, _ = test_static_config(env, fam, mode, abd, tflex, fc, seed=3000 + ep)
                            hits += int(ok)
                        if hits > best_hits:
                            best_hits = hits
                            best_cfg = (abd, tflex, fc)
            # Evaluate best_cfg over 20 seeds
            hits20 = 0
            for ep in range(20):
                ok, _, _ = test_static_config(env, fam, mode, *best_cfg, seed=4000 + ep)
                hits20 += int(ok)
            env.close()
            row = {
                "family": fam,
                "mode": mode,
                "best_cfg": {"abd": best_cfg[0], "tflex": best_cfg[1], "f_close": best_cfg[2]},
                "success_0deg_20ep": round(hits20 / 20.0, 3),
            }
            summary.append(row)
            print(f"{fam:10s} | {mode:8s} | best={row['best_cfg']} | 0-deg succ={hits20}/20 ({hits20*5}%)")

    out = PROJECT_DIR / "results" / "reach_feasibility.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
