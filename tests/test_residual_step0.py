"""
Task D unit test: verify zero-initialized residual SAC equals the BC base at step 0.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from stable_baselines3 import SAC
import torch

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from bc_train import BCActor
from envs.robotic_hand_env_v2 import RoboticHandEnvV2
from scripts.train_residual_oracle import ResidualBCWrapper, zero_init_sac_actor


def test_residual_equals_base_at_step0(tmp_path: Path) -> None:
    env = RoboticHandEnvV2(
        object_type="random",
        grasp_mode="power",
        split="train",
        procedural=True,
        domain_rand=False,
        force_sensor=True,
        history_len=4,
    )
    obs_dim = env.observation_space.shape[0]
    bc = BCActor(obs_dim=obs_dim, act_dim=6, hidden=256)
    ckpt_path = tmp_path / "bc_dummy.pt"
    torch.save(
        {
            "state_dict": bc.state_dict(),
            "obs_mean": np.zeros(obs_dim, dtype=np.float32),
            "obs_std": np.ones(obs_dim, dtype=np.float32),
            "obs_dim": obs_dim,
        },
        ckpt_path,
    )

    wrapped = ResidualBCWrapper(env, ckpt_path, scale=0.1)
    model = SAC("MlpPolicy", wrapped, policy_kwargs=dict(net_arch=[256, 256]), seed=0, verbose=0)
    zero_init_sac_actor(model)

    obs, _ = wrapped.reset(seed=7)
    for _ in range(10):
        res_act, _ = model.predict(obs, deterministic=True)
        assert np.max(np.abs(res_act)) < 1e-6, f"Non-zero residual at step 0: {res_act}"
        obs, _, t, tr, _ = wrapped.step(res_act)
        if t or tr:
            obs, _ = wrapped.reset(seed=8)
    wrapped.close()
