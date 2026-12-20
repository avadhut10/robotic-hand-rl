"""
Task D: Residual SAC on top of BC student (scripts/train_residual_oracle.py).

a = clip(a_bc(obs) + 0.1 * pi_res(obs), -1, 1)
- Last layer of pi_res is zero-initialized so step 0 equals the BC base.
- Reward aligned to stable_grasp (align_stable_grasp=True).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
import torch

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from bc_train import BCActor
from envs.robotic_hand_env_v2 import RoboticHandEnvV2


class ResidualBCWrapper(gym.Wrapper):
    """Combines frozen BC student action with 0.1 * residual action."""

    def __init__(self, env: RoboticHandEnvV2, bc_ckpt_path: Path, scale: float = 0.1) -> None:
        super().__init__(env)
        ckpt = torch.load(bc_ckpt_path, map_location="cpu", weights_only=False)
        self.bc_actor = BCActor(obs_dim=int(ckpt["obs_dim"]), act_dim=6, hidden=256)
        self.bc_actor.load_state_dict(ckpt["state_dict"])
        self.bc_actor.eval()
        self.obs_mean = ckpt["obs_mean"].astype(np.float32)
        self.obs_std = ckpt["obs_std"].astype(np.float32)
        self.scale = float(scale)
        self._last_obs: np.ndarray | None = None

    @torch.no_grad()
    def base_action(self, obs: np.ndarray) -> np.ndarray:
        x = ((obs - self.obs_mean) / self.obs_std).astype(np.float32)
        return self.bc_actor(torch.from_numpy(x).unsqueeze(0)).squeeze(0).numpy()

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_obs = obs
        return obs, info

    def step(self, residual_action: np.ndarray):
        assert self._last_obs is not None
        a_bc = self.base_action(self._last_obs)
        a_exec = np.clip(a_bc + self.scale * np.asarray(residual_action, dtype=np.float32), -1.0, 1.0)
        obs, rew, term, trunc, info = self.env.step(a_exec)
        self._last_obs = obs
        return obs, rew, term, trunc, info


def zero_init_sac_actor(model: SAC) -> None:
    """Zero-initialize SAC actor output layer (mu) so deterministic output is 0 at step 0."""
    with torch.no_grad():
        model.actor.mu.weight.zero_()
        model.actor.mu.bias.zero_()


def make_res_env(bc_ckpt: str, seed: int, rank: int):
    def _init():
        env = RoboticHandEnvV2(
            object_type="random",
            grasp_mode="power",
            split="train",
            procedural=True,
            domain_rand=True,
            force_sensor=True,
            history_len=4,
            max_tilt_deg=135.0,
            pulse_range=(0.5, 2.0),
            excess_force_weight=0.05,
            break_penalty=15.0,
            align_stable_grasp=True,
        )
        wrapped = ResidualBCWrapper(env, Path(bc_ckpt), scale=0.1)
        wrapped.reset(seed=seed + rank)
        return wrapped
    return _init


def eval_residual(model: SAC, bc_ckpt: Path, n_episodes: int = 100) -> dict:
    env = ResidualBCWrapper(
        RoboticHandEnvV2(
            object_type="random",
            grasp_mode="power",
            split="train",
            procedural=True,
            domain_rand=True,
            force_sensor=True,
            history_len=4,
            max_tilt_deg=135.0,
            pulse_range=(0.5, 2.0),
            excess_force_weight=0.05,
            break_penalty=15.0,
            align_stable_grasp=True,
        ),
        bc_ckpt,
        scale=0.1,
    )
    st, brk, drp, hf = [], [], [], []
    for i in range(n_episodes):
        obs, info = env.reset(seed=50000 + i)
        ep_st, ep_b, ep_d = False, False, False
        last_info = info
        for _ in range(env.unwrapped.max_episode_steps):
            res_act, _ = model.predict(obs, deterministic=True)
            obs, _, t, tr, info = env.step(res_act)
            ep_st = ep_st or bool(info["stable_grasp"])
            ep_b = ep_b or bool(info["broken"])
            ep_d = ep_d or bool(info["dropped"])
            last_info = info
            if t or tr:
                break
        st.append(float(ep_st))
        brk.append(float(ep_b))
        drp.append(float(ep_d))
        hf.append(float(last_info.get("mean_hold_force", 0.0)))
    env.close()
    return {
        "episodes": n_episodes,
        "stable_grasp": round(float(np.mean(st)), 4),
        "broken": round(float(np.mean(brk)), 4),
        "dropped": round(float(np.mean(drp)), 4),
        "mean_hold_force_N": round(float(np.mean(hf)), 3),
    }


class ResidualEvalCb(BaseCallback):
    def __init__(self, eval_freq: int, bc_ckpt: Path, out_dir: Path) -> None:
        super().__init__()
        self.eval_freq = eval_freq
        self.bc_ckpt = bc_ckpt
        self.out_dir = out_dir
        self.next_eval = eval_freq
        self.history = []

    def _on_step(self) -> bool:
        if self.num_timesteps < self.next_eval:
            return True
        self.next_eval += self.eval_freq
        res = eval_residual(self.model, self.bc_ckpt, n_episodes=100)
        res["step"] = int(self.num_timesteps)
        self.history.append(res)
        (self.out_dir / "eval_history.json").write_text(json.dumps(self.history, indent=2), encoding="utf-8")
        print(f"[Residual SAC step={self.num_timesteps:6d}] stable_grasp={res['stable_grasp']*100:5.1f}% broken={res['broken']*100:4.1f}% holdF={res['mean_hold_force_N']:.2f}N", flush=True)
        return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bc-ckpt", type=str, default=str(PROJECT_DIR / "models" / "bc_oracle" / "bc_student.pt"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--total-steps", type=int, default=200_000)
    parser.add_argument("--eval-freq", type=int, default=25_000)
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_DIR / "runs" / "p1_residual_sac"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env_fns = [make_res_env(args.bc_ckpt, args.seed, i) for i in range(args.n_envs)]
    vec = SubprocVecEnv(env_fns) if args.n_envs > 1 else DummyVecEnv(env_fns)

    model = SAC(
        "MlpPolicy",
        vec,
        learning_rate=1e-4,
        buffer_size=200_000,
        learning_starts=2000,
        batch_size=256,
        gradient_steps=max(1, args.n_envs // 2),
        policy_kwargs=dict(net_arch=[256, 256]),
        seed=args.seed,
        verbose=0,
    )
    zero_init_sac_actor(model)

    t0 = time.perf_counter()
    cb = ResidualEvalCb(args.eval_freq, Path(args.bc_ckpt), out_dir)
    model.learn(total_timesteps=args.total_steps, callback=cb)
    model.save(str(out_dir / "final_model.zip"))
    print(f"Completed in {time.perf_counter() - t0:.1f}s -> {out_dir}")
    vec.close()


if __name__ == "__main__":
    main()
