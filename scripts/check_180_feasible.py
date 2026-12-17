"""
Static-config search at 180 deg tilt (post-grasp ramp) with strong ctrl
to check if ANY static control configuration physically holds the ball at 180 deg.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from envs.robotic_hand_env_v2 import RoboticHandEnvV2


def main() -> None:
    rng = np.random.default_rng(42)
    env = RoboticHandEnvV2(grasp_mode="power", use_delta_actions=False, act_force_limit=0.80)

    best_hold = 0
    best_cfg = None
    best_info = {}
    n_success = 0

    # Test structured + random strong curl configs at 180 deg tilt
    configs = [
        np.array([abd, tf, f, f, f, f], dtype=np.float32)
        for abd in (0.2, 0.5, 0.8, 1.0)
        for tf in (0.5, 0.8, 1.0)
        for f in (0.6, 0.8, 1.0)
    ]
    for _ in range(100):
        configs.append(rng.uniform(0.0, 1.0, size=6).astype(np.float32))

    for cfg in configs:
        env.reset(seed=1000, options={"tilt_deg": 180.0})
        ep_ok = False
        last_info = {}
        for s in range(200):
            # Smooth ramp over first 30 steps so we don't kick ball at t=0
            alpha = min(1.0, (s + 1) / 30.0)
            act = -1.0 + alpha * (cfg + 1.0)
            _, _, term, trunc, info = env.step(act)
            ep_ok = ep_ok or bool(info["is_success"])
            last_info = info
            if term or trunc:
                break
        if ep_ok and not last_info.get("dropped", False):
            n_success += 1
        mh = int(last_info.get("max_hold", 0))
        if mh > best_hold and not last_info.get("dropped", False):
            best_hold = mh
            best_cfg = cfg.round(3).tolist()
            best_info = {k: v for k, v in last_info.items() if k != "reward_components"}

    env.close()
    print(f"180-deg static search ({len(configs)} configs, force=0.80 N*m): successes={n_success}")
    print(f"Best non-dropped hold: {best_hold} steps | cfg={best_cfg} | info={best_info}")


if __name__ == "__main__":
    main()
