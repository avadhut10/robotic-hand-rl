"""
P0.1 unit test: verify object geom priority=1 makes contact.friction[0] equal object mu
(rather than MuJoCo's default max(hand_mu, obj_mu) = 1.0-1.5).
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from envs.robotic_hand_env_v2 import RoboticHandEnvV2


def test_effective_contact_friction() -> None:
    for mu in (0.5, 1.5):
        env = RoboticHandEnvV2(
            object_type="sphere",
            grasp_mode="power",
            use_delta_actions=False,
            procedural=False,
        )
        env.reset(seed=0, options={"friction": mu})
        obj_gid = env._obj_meta["sphere"]["geom_id"]
        checked_contacts = 0
        for s in range(100):
            act = np.array(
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
            env.step(act)
            for i in range(env.data.ncon):
                c = env.data.contact[i]
                if obj_gid in (c.geom1, c.geom2):
                    checked_contacts += 1
                    assert abs(float(c.friction[0]) - mu) <= 1e-6, (
                        f"Expected contact friction {mu}, got {c.friction[0]}"
                    )
        env.close()
        assert checked_contacts > 0, f"No contacts checked for mu={mu}"
